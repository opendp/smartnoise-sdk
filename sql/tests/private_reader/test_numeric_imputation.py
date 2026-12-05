import numpy as np
import pandas as pd
import pytest

from snsql import Privacy, from_df
from snsql.sql._mechanisms import Laplace


def imputation_reader(values, column, *, clamp=True, row_privacy=False):
    table = {
        "row_privacy": row_privacy,
        "censor_dims": False,
        "clamp_columns": clamp,
        "pid": {"type": "int", "private_id": not row_privacy},
        "category": {"type": "string"},
        "x": column,
    }
    data = pd.DataFrame({"pid": range(len(values)), "category": "a", "x": values})
    return from_df(data, metadata={"": {"demo": {"items": table}}}, privacy=Privacy(epsilon=1))


@pytest.mark.parametrize("row_privacy", [True, False])
@pytest.mark.parametrize("grouped", [True, False])
@pytest.mark.parametrize("has_null", [True, False])
def test_imputed_moments_get_noise(monkeypatch, row_privacy, grouped, has_null):
    values = [None if has_null else 0.5, -2.0, 1.0]
    column = {"type": "float", "lower": -3.0, "upper": 2.0, "missing_value": 0.5}
    reader = imputation_reader(values, column, row_privacy=row_privacy)
    stats = "SUM(x) AS s, AVG(x) AS a, VARIANCE(x) AS v, STDDEV(x) AS d"
    query = (f"SELECT category, {stats} FROM demo.items GROUP BY category" if grouped
             else f"SELECT {stats} FROM demo.items")

    calls = []
    release = Laplace.release

    def record_release(mechanism, vals):
        calls.append((mechanism.sensitivity, vals[0]))
        return release(mechanism, vals)

    monkeypatch.setattr(Laplace, "release", record_release)
    cost = reader.get_privacy_cost(query)
    # Independent noise on the moments can make the postprocessed variance negative.
    with np.errstate(invalid="ignore"):
        reader.execute(query)
    # All four results reuse the same noised sum, count, and sum of squares.
    assert sorted(calls) == [(1, 3), (3, -0.5), (9, 5.25)]
    assert cost[0] == 3
    assert reader.odometer.spent == cost


@pytest.mark.parametrize("clamp,expected_sum", [(False, -9), (True, -3)])
@pytest.mark.parametrize("source_bound,expected_bound", [(4, 10), (12, 12)])
def test_fixed_replacement_bound(clamp, expected_sum, source_bound, expected_bound):
    # A replacement can exceed even an explicitly declared source sensitivity.
    column = {"type": "int", "lower": -4, "upper": 4, "missing_value": -10}
    if source_bound != 4:
        column["sensitivity"] = source_bound
    reader = imputation_reader(pd.array([1, None], dtype="Int64"), column, clamp=clamp)
    exact, _ = reader._rewrite("SELECT SUM(x) AS s FROM demo.items")
    (stat,) = exact._select_symbols
    assert stat.expression.type() == "int"
    assert stat.mechanism.sensitivity == expected_bound
    assert reader.reader._execute_ast(exact)[1] == (expected_sum,)


def test_private_sum_without_mechanism_fails_before_execution(monkeypatch):
    column = {"type": "int", "lower": 0, "upper": 5, "missing_value": "invalid"}
    reader = imputation_reader([1, 2], column)
    monkeypatch.setattr(reader.reader, "_execute_ast", lambda *_: pytest.fail("SQL executed"))
    with pytest.raises(ValueError, match="without a noise mechanism"):
        reader.execute("SELECT SUM(x) AS s FROM demo.items")
