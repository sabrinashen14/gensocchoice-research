"""Finite-universe BJR/cBJR, literal 2026 conditions, and diversity algorithms.

No LLM needed. A pass certifies only the supplied candidate universe.
The original Fish et al. set variant excludes selected statements as deviations.
CostBJR follows the 2025 definition and tests the entire supplied universe.
The 2026 literal assignment-to-q condition is kept separate; see AXIOMS.md.
"""
from fractions import Fraction
from itertools import combinations
from .budgeting import BudgetInstance


class SearchLimit(ValueError):
    """Search was incomplete; this must never be interpreted as axiom failure."""


def ceil_fraction(value):
    return -(-value.numerator // value.denominator)


def approval_utilities(profile):
    return tuple(tuple(int(c in a) for c in range(profile.candidates)) for a in profile.ballots)


def _solve(u, w, lows, highs, constraints, max_states):
    """Backtrack balanced assignments; monotone violation counts prune branches.

    A constraint is (candidate, threshold, required_count, literal, b).
    For literal=True count approvers who are NOT assigned to that candidate.
    Otherwise count supporters reaching threshold whose assigned utility is too low.
    """
    n, k = len(u), len(w)
    if sum(lows) > n or sum(highs) < n:
        return {'satisfied': False, 'assignment': None, 'states': 0,
                'reason': 'No balanced assignment has sufficient capacity'}
    bad = []
    for i in range(n):
        options = []
        for c in w:
            options.append([j for j, (q, theta, required, literal, b) in enumerate(constraints)
                            if ((u[i][q] > 0 and c != q) if literal else
                                (u[i][q] >= theta and u[i][c] < theta - b))])
        bad.append(options)
    counts, loads, assignment = [0] * len(constraints), [0] * k, [-1] * n
    states = 0
    def visit(i):
        nonlocal states
        states += 1
        if states > max_states:
            raise SearchLimit(f'Balanced assignment search exceeded {max_states} states')
        if i == n:
            return all(lo <= v <= hi for lo, v, hi in zip(lows, loads, highs))
        if sum(max(0, lo - v) for lo, v in zip(lows, loads)) > n - i:
            return False
        for j, c in enumerate(w):
            if loads[j] >= highs[j]:
                continue
            loads[j] += 1
            for q in bad[i][j]:
                counts[q] += 1
            valid = all(counts[q] < constraints[q][2] for q in bad[i][j])
            assignment[i] = c
            if valid and visit(i + 1):
                return True
            for q in bad[i][j]:
                counts[q] -= 1
            loads[j] -= 1
        return False
    success = visit(0)
    return {'satisfied': success, 'assignment': assignment[:] if success else None,
            'states': states, 'reason': None if success else 'Exhausted balanced assignments'}


def check_bjr(utilities, committee, *, costs=None, budget=None, b=0, d=1,
              set_variant=True, literal_2026=False, max_states=300_000):
    """Existence check, not just a check of a particular assignment.

    Integer utilities allow exact thresholds. Cost-free means original BJR;
    with costs returns (b,d)-costBJR, with integer b >= 0 and rational d >= 1.
    Literal 2026 is binary only and uses its different no-assignment-to-q test.
    """
    u = tuple(tuple(row) for row in utilities)
    if not u or not u[0] or len(u) > 12:
        raise ValueError('Require 1 to 12 voters and a nonempty universe')
    m = len(u[0])
    w = tuple(sorted(committee))
    if (not w or len(w) != len(set(w)) or
            any(type(c) is not int or not 0 <= c < m for c in w)):
        raise ValueError('Require distinct valid committee candidates')
    if any(len(row) != m or any(type(v) is not int or v < 0 for v in row) for row in u):
        raise ValueError('Require a rectangular nonnegative integer utility matrix')
    if type(b) is not int or b < 0:
        raise ValueError('b must be a nonnegative integer')
    d = Fraction(str(d))
    if d < 1:
        raise ValueError('d must be >= 1')
    n, k = len(u), len(w)
    if costs is None:
        if budget is not None:
            raise ValueError('Budget requires costs')
        cost = (1,) * m
        B = k
    else:
        if literal_2026:
            raise ValueError('Literal 2026 supports unit costs only')
        instance = BudgetInstance(u, tuple(costs), budget)
        instance.validate(w)
        cost, B = instance.costs, instance.budget
    lows = [cost[c] * n // B for c in w]
    highs = [(cost[c] * n + B - 1) // B for c in w]
    constraints = []
    if literal_2026 and any(v not in (0, 1) for row in u for v in row):
        raise ValueError('Literal 2026 requires binary utilities')
    for q in range(m):
        # 2024 set-version excludes W; costBJR and literal 2026 do not.
        if costs is None and not literal_2026 and set_variant and q in w:
            continue
        required = ceil_fraction(d * ((cost[q] * n + B - 1) // B))
        if required > n:
            continue
        thresholds = [1] if literal_2026 else sorted({row[q] for row in u if row[q] > 0})
        for theta in thresholds:
            constraints.append((q, theta, required, literal_2026, b))
    result = _solve(u, w, lows, highs, constraints, max_states)
    result['scope'] = 'exact over supplied finite universe'
    result['definition'] = ('literal_2026' if literal_2026 else
                            'cost_bjr' if costs is not None else
                            'bjr_set' if set_variant else 'bjr_all_deviations')
    if result['satisfied']:
        assignment = result['assignment']
        result['assigned_mean_utility'] = sum(u[i][assignment[i]] for i in range(n)) / n
    return result


def approval_distances(profile):
    n, m = len(profile.ballots), profile.candidates
    return [[Fraction(sum((a in ballot) != (b in ballot) for ballot in profile.ballots), n)
             for b in range(m)] for a in range(m)]


def diverse_greedy(profile, epsilon=.3, diversity=True):
    """2026 Algorithms 1/2, deterministic IDs for remaining unspecified ties.

    Greedy feasibility uses one deterministic trial. It is a sufficient schedule
    test, NOT an exact BJR checker. Stage-1 support ignores ineligibility, as in
    Algorithm 1. No formal DiverseBJR guarantee is claimed for this heuristic.
    """
    eps = Fraction(str(epsilon))
    if not 0 <= eps <= 1:
        raise ValueError('epsilon must be in [0,1]')
    n, k, m = len(profile.ballots), profile.seats, profile.candidates
    distances = approval_distances(profile)
    neighbors = [{j for j in range(m) if j != c and distances[c][j] <= eps} for c in range(m)]
    budgets = [n // k + int(t < n % k) for t in range(k)]
    def support(c, voters):
        return [i for i in sorted(voters) if c in profile.ballots[i]]
    def key(c, voters):
        unique = sum(c in profile.ballots[i] and not (profile.ballots[i] & neighbors[c]) for i in voters)
        return (-len(support(c, voters)), len(neighbors[c]) if diversity else 0,
                -unique if diversity else 0, c)
    def feasible(voters, candidates, demands):
        voters, candidates = set(voters), set(candidates)
        for demand in sorted(demands, reverse=True):
            options = [c for c in candidates if len(support(c, voters)) >= demand]
            if not options:
                return False
            c = min(options, key=lambda c: key(c, voters))
            voters.difference_update(support(c, voters)[:demand])
            candidates.remove(c)
        return True
    voters, chosen, excluded, trace = set(range(n)), set(), set(), []
    for t, demand in enumerate(budgets):
        remaining = set(range(m)) - chosen
        strong = [c for c in remaining if len(support(c, voters)) >= demand]
        if strong:
            c = min(strong, key=lambda c: key(c, voters))
            stage = 1
        else:
            options = remaining - excluded if diversity else remaining
            if not options:
                options = remaining
            c = min(options, key=lambda c: (-sum(c in a for a in profile.ballots), c))
            stage = 2
        chosen.add(c)
        removed = support(c, voters)[:demand]
        voters.difference_update(removed)
        flagged = False
        if diversity:
            proposal = excluded | neighbors[c]
            if feasible(voters, set(range(m)) - chosen - proposal, budgets[t + 1:]):
                excluded = proposal
                flagged = True
        trace.append({'candidate': c, 'stage': stage, 'demand': demand,
                      'removed_voters': removed, 'neighbors_flagged': flagged})
    return {'committee': tuple(sorted(chosen)), 'trace': trace,
            'definition': '2026 Algorithms 1/2 deterministic one-trial heuristic'}


def check_diverse_literal(profile, committee, epsilon=.3, max_states=300_000):
    """Literal Definition 3.4: no feasible isolated one-candidate replacement.

    This is deliberately NOT replaced with a more intuitive diversity objective.
    Its literal no-swap condition can make it unsatisfiable (even k=1).
    """
    w = profile.validate_committee(committee)
    eps = Fraction(str(epsilon))
    if not 0 <= eps <= 1:
        raise ValueError('epsilon must be in [0,1]')
    u = approval_utilities(profile)
    base = check_bjr(u, sorted(w), literal_2026=True, max_states=max_states)
    if not base['satisfied']:
        return {'satisfied': False, 'reason': 'Literal 2026 BJR condition fails', 'base': base}
    distances = approval_distances(profile)
    for p in sorted(w):
        for q in sorted(set(range(profile.candidates)) - w):
            if all(distances[q][c] > eps for c in w - {p}):
                replacement = check_bjr(u, sorted((w - {p}) | {q}), literal_2026=True,
                                        max_states=max_states)
                if replacement['satisfied']:
                    return {'satisfied': False, 'reason': 'Isolated feasible replacement exists',
                            'swap': {'remove': p, 'add': q, 'assignment': replacement['assignment']}}
    return {'satisfied': True, 'assignment': base['assignment']}


def diversity_metrics(profile, committee):
    w = profile.validate_committee(committee)
    d = approval_distances(profile)
    pairs = [d[a][b] for a, b in combinations(sorted(w), 2)]
    return {'mean_pairwise_hamming': float(sum(pairs) / len(pairs)) if pairs else 0.0,
            'opinion_space_distance': float(sum(min(d[c][q] for q in w)
                                                   for c in range(profile.candidates)) / profile.candidates)}


def audit_assignment(utilities, committee, assignment, *, costs=None, budget=None,
                     b=0, d=1, set_variant=True):
    """Check one supplied assignment, including large voter populations.

    A found deviation disproves this assignment. A pass is NOT a global axiom
    certificate unless the supplied candidate universe is exhaustive.
    """
    u=tuple(tuple(row) for row in utilities)
    if not u or not u[0]:raise ValueError('Require a utility matrix')
    w=tuple(committee);n=len(u);m=len(u[0])
    cost=(1,)*m if costs is None else tuple(costs)
    B=len(w) if costs is None else budget
    instance=BudgetInstance(u,cost,B);instance.validate(w)
    if not w:raise ValueError('Require a nonempty slate')
    ass=tuple(assignment)
    if len(ass)!=n or any(c not in w for c in ass):raise ValueError('Assign every voter to a selected candidate')
    if type(b) is not int or b<0:raise ValueError('b must be a nonnegative integer')
    d=Fraction(str(d))
    if d<1:raise ValueError('d must be >= 1')
    for c in w:
        if not cost[c]*n//B<=ass.count(c)<=(cost[c]*n+B-1)//B:
            return {'assignment_valid':False,'reason':'Unbalanced load','candidate':c}
    for q in range(m):
        if costs is None and set_variant and q in w:continue
        required=ceil_fraction(d*((cost[q]*n+B-1)//B))
        for theta in sorted({row[q] for row in u if row[q]>0}):
            voters=[i for i,row in enumerate(u) if row[q]>=theta and row[ass[i]]<theta-b]
            if len(voters)>=required:
                return {'assignment_valid':False,'reason':'Blocking coalition',
                        'witness':{'candidate':q,'threshold':theta,'required':required,'voter_ids':voters}}
    return {'assignment_valid':True,'reason':None,'universe_candidates':m,
            'assigned_mean_utility':sum(u[i][ass[i]] for i in range(n))/n,
            'scope':'Supplied assignment and supplied candidate universe only'}
