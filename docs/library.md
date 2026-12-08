# Library reference

This page collects the reference material for the library in [`method/`](../method/): what the objectives, checkers, rules and optimizers do, the limits of the exact searches, and the steps for extending the platform. The generated registry tables are the [rule registry](rules.md) and the [axiom and objective registry](axioms.md), and the [rule-by-axiom matrix](guarantees.md) reports how often each rule satisfied each axiom. The contract that the code follows, with the exact definitions, is in [AGENTS.md](../AGENTS.md).

## Objectives

For voter $i$ with approval set $A_i$, utility is $u_i(W) = \lvert A_i \cap W \rvert$. Welfare sums these utilities. Coverage counts the positive ones. A Thiele score assigns a marginal weight to each successive approved winner. Constant weights give welfare, harmonic weights give the PAV score, and weights $(1, 0, \ldots, 0)$ give coverage. Distributional statistics and attribute-group utilities are in `method.objectives.metrics`. [Objective implementations](../method/objectives/)

## Axioms and verification

At strength one, a group is entitled to $\ell$ seats when it has at least $\ell n/k$ voters. It is $\ell$-cohesive if its members also share $\ell$ or more approved candidates. A group is weakly $\ell$-cohesive if it can claim $\lvert T \rvert$ seats for some nonempty candidate set $T$ from which every member approves at least $\ell$ candidates.

| Checker | Condition on the committee | Verification |
| --- | --- | --- |
| JR | Each 1-cohesive group has a voter approving a winner | Polynomial |
| PJR | Each $\ell$-cohesive group collectively approves at least $\ell$ winners | coNP-complete |
| EJR | Each $\ell$-cohesive group contains a voter approving at least $\ell$ winners | coNP-complete |
| PJR+ | Each group entitled to $\ell$ seats that shares an unelected candidate collectively approves at least $\ell$ winners | Polynomial in theory. The implementation searches subsets of winners. |
| EJR+ | Each such group contains a voter approving at least $\ell$ winners | Polynomial |
| FPJR | Each weakly $\ell$-cohesive group collectively approves at least $\ell$ winners | Exponential candidate-witness search |
| FJR | Each weakly $\ell$-cohesive group contains a voter approving at least $\ell$ winners | Exponential candidate-witness search |
| EXO | Each named voter group receives at least its within-group approval score from its best floor-proportional allotment of seats | Polynomial for a given committee |
| DIV | Each listed candidate class meets its lower and upper seat bounds | Polynomial for a given committee |

`get_axiom(name)` returns a checker. Its `CheckResult` contains a verdict, a witness when available, an axiom-specific degree when defined, and the verification method. `method.axioms.endogenous.check_all` shares work across the seven endogenous axioms using their implications. [Axiom implementations](../method/axioms/)

## Rules

Full rules return exactly $k$ winners. A partial rule returns a first stage that can be extended with `method.rules.completion.complete` or composed with `two_stage`. The [rule registry](rules.md) is generated from `rule_table()` and lists every rule with its goal, size, guarantees, complexity and reference. [Rule implementations](../method/rules/)

The [rule-by-axiom matrix](guarantees.md) comes from the paper run of experiment e12, which compares 15 rules with 30 voters and four seats. One matrix pools 1,000 nine-candidate elections across impartial culture, 2D Euclidean, noisy party lists and resampling. The other covers 250 elections with 12 candidates in three equal-sized lists, voter party probabilities of 0.5, 0.3 and 0.2, and 2% approval-entry noise. AV satisfied JR in 99.2% of the pooled elections and 35.6% of the cohesive ones. Each matrix gives seven axiom satisfaction rates, rounded to the nearest 0.1 percentage point. Check marks denote registry guarantees, including those inherited by GCR + AV. The mean shares of optimal welfare and coverage are in the [summary table](../synthetic_exp/results/e12/paper/summary.csv).

## Optimizers

`method.optimize.brute.best_committee` returns the committee, objective value, feasibility, solution method and count evaluated. With `method="auto"`, unconstrained welfare uses the top approval scores. Other requests enumerate size-$k$ committees up to `limit` (3,000,000 by default), then use a supported integer program. SciPy's HiGHS backend accepts welfare, coverage or rational Thiele weights with JR, EJR, EJR+, EXO and DIV, including supported conjunctions. Exact optimizers use lexicographic tie-breaking by default. [Enumeration](../method/optimize/brute.py) · [Integer programming](../method/optimize/ilp.py)

A `limit` bounds the size of an enumeration. A search `budget` bounds the work a rule or checker performs. An exact rule or automatic optimizer that cannot complete within its supported search raises `TooLargeError`. An exhausted checker can return `satisfied=None`, and `Constraint.holds` raises `UndecidedError` when a definite answer is required. A proved infeasible search has `OptResult.feasible=False`. `solve(mode="exact")` raises `InfeasibleError` for that case.

`price_exact` returns finite prices as fractions. `rule_ratio` divides an unrestricted optimum by a given committee's score. `pareto_frontier` returns nondominated welfare–coverage pairs with witness committees. To request a committee directly, use `solve(mode="rule")` for a rule with the requested guarantees or `solve(mode="exact")` to optimize subject to the constraints. [Prices](../method/optimize/price.py) · [Frontiers](../method/optimize/frontier.py) · [Solver](../method/api.py)

## Conventions

Candidate indices start at zero. Committees are sorted tuples. Group thresholds use exact integer or fraction arithmetic with the election's $k$, including for partial committees. Budget, load and price comparisons that select winners use exact rational values. Generators and randomized rules take explicit seeds. Equal scores favor the smaller candidate index unless the rule specifies a secondary criterion. The registry gives experiments stable names for objectives, axioms and rules.

## Adding a rule

1. Implement `fn(instance, **params) -> Committee` in `method/rules/`. Use distinct ballot types and multiplicities where possible and return the winners in candidate order.
2. Decorate the function with `register_rule`, supplying its name, goal, guarantees, complexity, reference and partial/full flag. `load_all()` discovers modules in the rules package.
3. Test against an independent small reference and check each claimed guarantee on seeded elections. Run `python scripts/make_tables.py` to refresh the registry tables.

## Adding an axiom

1. Implement `fn(instance, committee, **params) -> CheckResult` in `method/axioms/`. Use the shared thresholds, return a witness for a violation and record an exhausted search as undecided.
2. Decorate the checker with `register_axiom`, supplying its name, goal, verification complexity and reference. A client can then use `constraint(name, **params)` in an optimization request.
3. Test the definition against an independent small search, including boundary cases and partial committees. Run `python scripts/make_tables.py` to refresh the registry tables.

## Adding an experiment

1. Add a module `synthetic_exp/experiments/eNN_<name>.py` or `dataset/experiments/rN_<name>.py` with the `run` and `plot` functions and the `quick` and `paper` presets described in section 6 of [AGENTS.md](../AGENTS.md), and a test that runs the `quick` preset.
2. Add a row to the experiment index in the [README](../README.md) with the ID, a link to the module, the question, the findings that use it, and `—` in the last cell.
3. Run the `paper` preset and then `python scripts/make_tables.py --readme`, which fills in the links to the figures.
