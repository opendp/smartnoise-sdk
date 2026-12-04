from copy import deepcopy

from snsql._ast.expressions.string import CoalesceFunction

from snsql.metadata import Metadata

from .parse import QueryParser

from snsql._ast.validate import Validate
from snsql._ast.ast import (
    Select,
    From,
    Query,
    Where,
    Order,
    Literal,
    Column,
    AllColumns,
    NamedExpression,
    NestedExpression,
    AggFunction,
    MathFunction,
    ArithmeticExpression,
    BooleanCompare,
    FuncName,
    Op,
    Identifier,
    Token,
    CaseExpression,
    RankingFunction,
    OverClause,
    BareFunction,
    AliasedSubquery,
    Relation,
    SortItem,
    WhenExpression,
    Sql,
)


class Rewriter:
    """
        Modifies parsed ASTs to augment with information needed
        to support differential privacy.  Uses a matching
        object which contains metadata necessary for differential
        privacy, such as min/max, cardinality, and key columns.

        This routine is intended to be used prior to post-processing
        with random noise generation.

    """

    def __init__(self, metadata, privacy=None):
        self.options = RewriterOptions()
        self.metadata = Metadata.from_(metadata)
        self.privacy = privacy

    def calculate_avg(self, exp, scope):
        """
            Takes an expression for a noisy mean and rewrites
            to a noisy sum and a noisy count
        """
        expr = exp.expression
        quant = exp.quantifier

        sum_expr = self.push_sum_or_count(AggFunction(FuncName("SUM"), quant, expr), scope)
        count_expr = self.push_sum_or_count(AggFunction(FuncName("COUNT"), quant, expr), scope)

        new_exp = NestedExpression(ArithmeticExpression(sum_expr, Op("/"), count_expr))
        return new_exp

    def calculate_variance(self, exp, scope):
        """
            Calculate the variance from avg of squares and square of averages
        """
        expr = exp.expression
        quant = exp.quantifier

        sum_expr = self.push_sum_or_count(AggFunction(FuncName("SUM"), quant, ArithmeticExpression(expr, Op("*"), expr)), scope)
        count_expr = self.push_sum_or_count(AggFunction(FuncName("COUNT"), quant, expr), scope)

        avg_of_square = NestedExpression(ArithmeticExpression(sum_expr, Op("/"), count_expr))


        avg = self.calculate_avg(AggFunction(FuncName("AVG"), quant, expr), scope)
        avg_squared = ArithmeticExpression(avg, Op("*"), avg)

        new_exp = ArithmeticExpression(avg_of_square, Op("-"), avg_squared)
        return new_exp

    def calculate_stddev(self, exp, scope):
        """
            Calculate the standard deviation from the variance
        """
        expr = AggFunction(FuncName("STD"), exp.quantifier, exp.expression)
        var_expr = self.calculate_variance(expr, scope)

        new_exp = MathFunction(FuncName("SQRT"), var_expr)
        return new_exp

    def push_sum_or_count(self, exp, scope):
        """
            Push a sum or count expression to child scope
            and convert to a sum
        """
        new_name = scope.push_name(AggFunction(exp.name, exp.quantifier, exp.expression))

        new_exp = Column(new_name)
        return new_exp

    def rewrite_agg_expression(self, agg_exp, scope):
        """
            rewrite AVG, VAR, etc. and push all sum or count
            to child scope
        """
        child_agg_exps = agg_exp.find_nodes(AggFunction)
        if len(child_agg_exps) > 0:
            raise ValueError("Cannot have nested aggregate functions: " + str(agg_exp))

        agg_func = agg_exp.name
        if agg_func in ["SUM", "COUNT"]:
            new_exp = self.push_sum_or_count(agg_exp, scope)
        elif agg_func == "AVG":
            new_exp = self.calculate_avg(agg_exp, scope)
        elif agg_func in ["VAR", "VARIANCE"]:
            new_exp = self.calculate_variance(agg_exp, scope)
        elif agg_func in ["STD", "STDDEV"]:
            new_exp =  self.calculate_stddev(agg_exp, scope)
        else:
            raise ValueError("We don't know how to rewrite aggregate function: " + str(agg_exp))
        return NestedExpression(new_exp)

    def rewrite_outer_named_expression(self, ne, scope):
        """
            look for all the agg functions and rewrite them,
            preserving all other portions of expression
        """
        name = ne.name
        exp = ne.expression

        if type(exp) is Column:
            new_name = scope.push_name(Column(exp.name))
            exp.name = new_name

        elif type(exp) is AggFunction:
            exp = self.rewrite_agg_expression(exp, scope)

        else:
            def replace_agg_exprs(expr):
                for child_name, child_expr in expr.__dict__.items():
                    if isinstance(child_expr, Sql):
                        replace_agg_exprs(child_expr)
                    if isinstance(child_expr, AggFunction):
                        expr.__dict__[child_name] = self.rewrite_agg_expression(child_expr, scope)

            replace_agg_exprs(exp)

        return NamedExpression(name, exp)

    # Main entry point.  Takes a query and recursively builds rewritten wuery
    def query(self, query):
        query = QueryParser(self.metadata).query(str(query))
        Validate().validateQuery(query, self.metadata)

        child_scope = Scope()

        if self.options.row_privacy:
            keycount_expr = AggFunction(FuncName("COUNT"), None, AllColumns())
        else:
            key_col = query.key_column
            keycount_expr = AggFunction(FuncName("COUNT"), Token("DISTINCT"), Column(key_col.colname))

        if self.options.censor_dims:
            child_scope.push_name(keycount_expr, "keycount")

        # we make sure aggregates are in select scope for subqueries
        if query.agg is not None:
            for ge in query.agg.groupingExpressions:
                child_scope.push_name(ge.expression)

        select = []
        for ne in query.select.namedExpressions:
            expr = ne.expression
            name = ne.name
            is_grouping = False
            if query.agg is not None:
                for ge in query.agg.groupingExpressions:
                    if expr == ge.expression:
                        is_grouping = True
                        binding = child_scope.push_name(ge.expression)
                        if name is None and isinstance(expr, Column) and binding != expr.name:
                            name = Identifier(ne.column_name())
                        expr = Column(binding)
                        break
            if is_grouping:
                select.append(NamedExpression(name, expr))
            else:
                select.append(self.rewrite_outer_named_expression(ne, child_scope))

        select = Select(query.select.quantifier, select)

        subquery = Query(
            child_scope.select(), query.source, query.where, query.agg, None, None, None
        )
        subquery = self.exact_aggregates(subquery)
        subquery = [Relation(AliasedSubquery(subquery, Identifier("exact_aggregates")), None)]
        return Query(select, From(subquery), None, None, query.having, query.order, query.limit, metadata=self.metadata, privacy=self.privacy)

    def exact_aggregates(self, query):
        # Bind the exact statistics to a single item-level projection. A group
        # label and a numeric operand can refer to the same source column.
        inputs = InputScope(query, self.options.clamp_columns)
        sample = self.options.reservoir_sample and not self.options.row_privacy
        if sample:
            key = query.key_column.colname
            inputs.push_name(Column(key), key)

        group_by = deepcopy(query.agg)
        if group_by:
            for group in group_by.groupingExpressions:
                inputs.bind(group.expression)

        exact = []
        for ne in query.select.namedExpressions:
            # AVG and VAR share operand nodes between their primitive aggregates.
            # Give each projection its own tree before replacing column names.
            expr = deepcopy(ne.expression)
            inputs.bind(expr)
            exact.append(NamedExpression(ne.name, expr))

        if not inputs.expressions:
            # COUNT(*) still needs one input row per source row.
            inputs.push_name(AllColumns(), "*")
        items = Query(inputs.select(), query.source, query.where, None, None, None, None)
        filtered = None
        if sample:
            ordinal = inputs.available_name("row_num")
            items = self.per_key_random(items, key, ordinal)
            alias = "per_key_random"
            limit = Literal(str(self.options.max_contrib), self.options.max_contrib)
            filtered = Where(BooleanCompare(Column(f"{alias}.{ordinal}"), Op("<="), limit))
        else:
            alias = "per_key_all"
        if group_by:
            # GROUP BY must resolve input columns even on engines that prefer
            # SELECT aliases (for example, a dimension named "keycount").
            for col in group_by.find_nodes(Column):
                col.name = f"{alias}.{col.name}"
        source = From([Relation(AliasedSubquery(items, Identifier(alias)), None)])
        return Query(Select(None, exact), source, filtered, group_by, None, None, None)

    def per_key_random(self, items, key, ordinal):
        row_number = RankingFunction(
            FuncName("ROW_NUMBER"),
            OverClause(Column(key), Order([SortItem(BareFunction(FuncName("RANDOM")), None)])),
        )
        ranked = Select(None, [
            NamedExpression(None, AllColumns()),
            NamedExpression(Identifier(ordinal), row_number),
        ])
        alias = "clamped" if self.options.clamp_columns else "not_clamped"
        source = From([Relation(AliasedSubquery(items, Identifier(alias)), None)])
        return Query(ranked, source, None, None, None, None, None)


class Scope:
    """
        A name scope for a select query
    """

    def __init__(self):
        self.expressions = {}

    def select(self, quantifier=None):
        return Select(
            quantifier,
            [
                NamedExpression(
                    Identifier(str(name)) if not str(name).startswith('*') else None, 
                    self.expressions[name]
                ) 
                for name in self.expressions.keys()
            ],
        )

    def available_name(self, proposed):
        # SQL backends and post-processing can fold case and strip quoting.
        used = {str(name).strip('"[]`').casefold() for name in self.expressions}
        candidate = proposed
        suffix = 0
        # A source-qualified expression name cannot be used as a derived alias.
        while "." in candidate or str(candidate).strip('"[]`').casefold() in used:
            suffix += 1
            candidate = f"alias_{suffix}"
        return candidate

    def push_name(self, expression, proposed=None):
        for name, existing in self.expressions.items():
            if existing == expression:
                return name
        name = self.available_name(proposed if proposed is not None else expression.symbol_name())
        self.expressions[name] = expression
        return name


class InputScope(Scope):
    """Item-level projections used by grouping, sampling and aggregation."""

    def __init__(self, query, clamp_columns):
        super().__init__()
        self.relations = query.source.relations
        self.clamp_columns = clamp_columns
        self.grouped_columns = {
            col.symbol(self.relations) for col in query.agg.groupedColumns()
        } if query.agg else set()
        self.bindings = {}

    def bind(self, expr):
        is_sum = isinstance(expr, AggFunction) and expr.name == "SUM"
        columns = [expr] if isinstance(expr, Column) else expr.find_nodes(Column)
        # Resolve all source names before mutating either side of a shared x*x.
        names = [self.input_name(col, is_sum) for col in columns]
        for col, name in zip(columns, names):
            col.name = name

    def input_name(self, col, is_sum):
        sym = col.symbol(self.relations)
        needs_bounds = is_sum if sym in self.grouped_columns else not sym.is_key
        bounded = (self.clamp_columns and needs_bounds
                   and sym.valtype in ("float", "int") and not sym.unbounded)
        binding = (sym, bounded)
        if binding not in self.bindings:
            operand = Column(col.name)
            if sym.missing_value is not None:
                operand = CoalesceFunction([operand, Literal(sym.missing_value)])
            if bounded:
                lower, upper = Literal(sym.lower), Literal(sym.upper)
                operand = CaseExpression(None, [
                    WhenExpression(BooleanCompare(operand, Op("<"), lower), lower),
                    WhenExpression(BooleanCompare(operand, Op(">"), upper), upper),
                ], operand)
            _, name = self.relations[0].split_alias(col.name)
            self.bindings[binding] = self.push_name(operand, name)
        return self.bindings[binding]


class RewriterOptions:
    """Options that modify rewriter behavior"""

    def __init__(self, row_privacy=False, reservoir_sample=True, clamp_columns=True, max_contrib=1, censor_dims=True):
        """Initialize options before running the rewriter

        :param row_privacy: boolean, True if each row is a separate individual
        :param reservoir_sample: boolean, set to False if the data collection will never have more than max_contrib record per individual
        :param clamp_columns: boolean, set to False to allow values that exceed lower and higher limit specified in metadata.  May impact privacy
        :param max_contrib: int, set to maximum number of individuals that can appear in any query result.  Affects sensitivity
        :param censor_dims: boolean, tells whether or not to censor infrequent dimensions
        """
        self.row_privacy = row_privacy
        self.reservoir_sample = reservoir_sample
        self.clamp_columns = clamp_columns
        self.max_contrib = max_contrib
        self.censor_dims = censor_dims