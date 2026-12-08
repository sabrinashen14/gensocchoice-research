"""Exact additive-utility participatory-budgeting EJR/FJR (small finite instances)."""
from dataclasses import dataclass
from itertools import combinations


@dataclass(frozen=True)
class BudgetInstance:
    utilities: tuple[tuple[int, ...], ...]
    costs: tuple[int, ...]
    budget: int

    def __post_init__(self):
        u = tuple(tuple(row) for row in self.utilities)
        costs = tuple(self.costs)
        if not u or not costs or type(self.budget) is not int or self.budget < 1:
            raise ValueError('Require voters, projects and positive integer budget')
        if any(type(c) is not int or c < 1 for c in costs):
            raise ValueError('Costs must be positive integers')
        if any(len(row) != len(costs) or any(type(x) is not int or x < 0 for x in row) for row in u):
            raise ValueError('Utilities must form a nonnegative integer n-by-m matrix')
        object.__setattr__(self, 'utilities', u)
        object.__setattr__(self, 'costs', costs)

    def validate(self, projects):
        w = tuple(projects)
        if len(set(w)) != len(w) or any(type(c) is not int or not 0 <= c < len(self.costs) for c in w):
            raise ValueError('Invalid project IDs')
        if sum(self.costs[c] for c in w) > self.budget:
            raise ValueError('Allocation exceeds budget')
        return w


def feasible_allocations(instance):
    if len(instance.costs) > 12:
        raise ValueError('Exhaustive budgeting is limited to 12 projects')
    for size in range(len(instance.costs) + 1):
        for w in combinations(range(len(instance.costs)), size):
            if sum(instance.costs[c] for c in w) <= instance.budget:
                yield w


def check_budget_axioms(instance, allocation):
    w = instance.validate(allocation)
    n = len(instance.utilities)
    if n > 12:
        raise ValueError('Exhaustive budgeting is limited to 12 voters')
    feasible = list(feasible_allocations(instance))
    if (2 ** n - 1) * len(feasible) > 2_000_000:
        raise ValueError('Budgeting coalition search limit exceeded')
    obtained = [sum(row[c] for c in w) for row in instance.utilities]
    result = {a: {'satisfied': True, 'witness': None} for a in ('pb_ejr', 'pb_fjr')}
    for size in range(1, n + 1):
        for group in combinations(range(n), size):
            maximum = max(obtained[i] for i in group)
            for T in feasible:
                cost = sum(instance.costs[c] for c in T)
                if size * instance.budget < cost * n:
                    continue
                # EJR uses common per-project lower bounds. FJR instead uses
                # a common lower bound on the value of the entire alternative.
                ejr_beta = sum(min(instance.utilities[i][c] for i in group) for c in T)
                fjr_beta = min(sum(instance.utilities[i][c] for c in T) for i in group)
                for name, beta in [('pb_ejr', ejr_beta), ('pb_fjr', fjr_beta)]:
                    if maximum < beta and result[name]['satisfied']:
                        result[name] = {'satisfied': False, 'witness': {
                            'voter_ids': list(group), 'alternative': list(T), 'cost': cost,
                            'beta': beta, 'obtained': [obtained[i] for i in group]}}
    return result
