from types import SimpleNamespace

import pandas as pd
import pytest

from snsql import from_df
from snsql._ast.ast import AggFunction, ArithmeticExpression, Column
from snsql.sql.privacy import Privacy

privacy = Privacy(epsilon=30.0)

class TestGroupingClamp:
    def test_clamp_on(self, test_databases):
        readers = test_databases.get_private_readers(database='PUMS_pid', privacy=privacy)
        assert(len(readers) > 0)
        for reader in readers:
            meta = reader.metadata
            first_key = list(meta.m_tables.keys())[0]
            meta[first_key]["income"].upper = 100
            query = "SELECT AVG(income) AS income FROM PUMS.PUMS"
            res = test_databases.to_tuples(reader.execute(query))
            assert(res[1][0] < 150.0)

    def test_clamp_off(self, test_databases):
        readers = test_databases.get_private_readers(database='PUMS_pid', privacy=privacy)
        assert(len(readers) > 0)
        for reader in readers:
            meta = reader.metadata
            first_key = list(meta.m_tables.keys())[0]
            meta[first_key]["income"].upper = 100
            query = "SELECT income, COUNT(pid) AS n FROM PUMS.PUMS GROUP BY income"
            res = test_databases.to_tuples(reader.execute(query))
            assert(len(res) > 40)


    def test_grouped_sum_on_configured_engines(self, test_databases):
        readers = test_databases.get_private_readers(database="PUMS_pid", privacy=privacy)
        assert readers
        for reader in readers:
            table = next(iter(reader.metadata.m_tables.values()))
            income = table["income"]
            income.upper = 100
            exact, _ = reader._rewrite(
                "SELECT income, SUM(income), COUNT(income) FROM PUMS.PUMS "
                "WHERE income IS NOT NULL GROUP BY income"
            )
            rows = test_databases.to_tuples(reader.reader._execute_ast(exact))[1:]
            assert any(label > income.upper for _, label, total, count in rows)
            for _, label, total, count in rows:
                assert total == count * min(income.upper, max(income.lower, label))


@pytest.mark.parametrize("row_privacy", [True, False], ids=["row", "user"])
@pytest.mark.parametrize("clamp_columns", [True, False], ids=["bounded", "raw"])
def test_grouped_numeric_aggregate_uses_bounded_values(monkeypatch, row_privacy, clamp_columns):
    data = pd.DataFrame({
        "pid": [1, 1, 2, 3, 4],
        "row_num": [-11, -11, -8, 6, 9],
        "alias_1": [10] * 5,
        "keycount": [20] * 5,
        "sum_row_num": [30] * 5,
    })
    table = {
        "row_privacy": row_privacy,
        "clamp_columns": clamp_columns,
        "pid": {"type": "int", "private_id": not row_privacy},
        **{
            name: {"type": "int", "lower": -8, "upper": 6}
            for name in ("row_num", "alias_1", "keycount", "sum_row_num")
        },
    }
    reader = from_df(
        data, metadata={"": {"demo": {"readings": table}}},
        privacy=Privacy(epsilon=1.0, delta=1e-5),
    )
    query = (
        "SELECT row_num, keycount, alias_1, sum_row_num, SUM(row_num) AS total, "
        "AVG(row_num) AS mean, VARIANCE(row_num) AS dispersion, STDDEV(row_num) AS deviation "
        "FROM demo.readings GROUP BY row_num, keycount, alias_1, sum_row_num ORDER BY row_num"
    )
    exact_query, _ = reader._rewrite(query)
    fields = [field.expression for field in exact_query.select.namedExpressions]
    group_indexes = [i for i, field in enumerate(fields) if isinstance(field, Column)]
    (sum_index,) = (
        i for i, field in enumerate(fields)
        if isinstance(field, AggFunction) and field.name == "SUM"
        and isinstance(field.expression, Column)
    )
    (square_index,) = (
        i for i, field in enumerate(fields)
        if isinstance(field, AggFunction) and field.name == "SUM"
        and isinstance(field.expression, ArithmeticExpression)
    )
    (count_index,) = (
        i for i, field in enumerate(fields)
        if isinstance(field, AggFunction) and field.name == "COUNT"
        and isinstance(field.expression, Column) and field.quantifier is None
    )
    groups = [(label, 20, 10, 30) for label in (-11, -8, 6, 9)]
    values = [-8, -8, 6, 6] if clamp_columns else [-11, -8, 6, 9]
    counts = [2 if row_privacy else 1, 1, 1, 1]
    exact_rows = reader.reader._execute_ast(exact_query)[1:]
    assert {
        tuple(row[i] for i in group_indexes): (row[sum_index], row[square_index], row[count_index])
        for row in exact_rows
    } == {
        group: (value * count, value ** 2 * count, count)
        for group, value, count in zip(groups, values, counts)
    }

    get_mechanisms = reader._get_mechanisms

    def identity_mechanisms(ast):
        mechanisms = get_mechanisms(ast)
        assert mechanisms[sum_index].sensitivity == 8
        assert mechanisms[square_index].sensitivity == 64
        return [
            SimpleNamespace(
                sensitivity=mech.sensitivity, epsilon=mech.epsilon, delta=mech.delta,
                threshold=0, release=lambda data: data,
            )
            if mech else None
            for mech in mechanisms
        ]

    monkeypatch.setattr(reader, "_get_mechanisms", identity_mechanisms)
    for select_query, labels in [
        (query, ["keycount", "alias_1"]),
        (query.replace("keycount, alias_1", "keycount AS k, alias_1 AS a", 1), ["k", "a"]),
    ]:
        header, *rows = reader.execute(select_query)
        assert header == ["row_num", *labels, "sum_row_num", "total", "mean", "dispersion", "deviation"]
        assert [tuple(row) for row in rows] == [
            (*group, value * count, value, 0, 0)
            for group, value, count in zip(groups, values, counts)
        ]
