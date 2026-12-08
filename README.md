# Approval-based multiwinner voting

This simulation platform accompanies *Excellence, Proportionality, and Diversity in Approval-Based Multiwinner Voting: A Survey of Interactions and Tradeoffs*. It computes committees, checks their representation guarantees, and measures the welfare or coverage lost when a constraint is imposed. The draft itself (`paper/main.tex`) is kept locally and is not tracked in this repository.

| Goal | Formalization | Kind |
| --- | --- | --- |
| Excellence | Social welfare (`sw`), the total number of approvals of committee members | Objective |
| Diversity of voters' opinions | Coverage (`cov`), the number of voters approving at least one winner | Objective |
| Diversity of candidates' attributes | Lower and upper seat quotas for one attribute (`DIV_t`) or several (`DIV_T`) | Constraint |
| Proportionality for endogenous groups | JR, PJR, EJR, PJR+, EJR+, FPJR and FJR | Constraint |
| Proportionality for exogenous groups | A utility threshold for every group of one voter attribute (`EXO_t`) or several (`EXO_T`) | Constraint |

For a fixed election and committee size $k$, the **price of $X$** measures how much imposing $X$ costs on objective $G$.

$$
P_G(I,X)=
\frac{\max_{|W|=k}G(W)}
     {\max_{|W|=k,\,W\models X}G(W)}.
$$

A price of one means some feasible committee attains the unrestricted optimum. The price is infinite when no feasible committee exists or only the constrained optimum is zero. When a feasible committee exists and both optima are zero, the price is one.

## Layout

| Directory | Contents |
| --- | --- |
| [method/](method/) | Election data model, objective functions, axiom checkers, voting rules, optimizers and the `solve` interface |
| [dataset/](dataset/) | Pabulib loader, ten selected Warsaw elections and real-data experiments |
| [synthetic_exp/](synthetic_exp/) | Election generators, experiment runners, plotting, results and figures |
| [tests/](tests/) | Standard-library unit and integration tests |
| [archive/](archive/) | Frozen Generative Social Choice repository and earlier simulations |
| `paper/` | Survey draft and bibliography (local only, not tracked in git) |
| [docs/](docs/) | Generated registry tables and the paper-run empirical guarantee matrix |

## Setup and tests

Run from the repository root with Python 3.11. The numerical dependencies are listed in [requirements.txt](requirements.txt).

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export MPLBACKEND=Agg MPLCONFIGDIR=.cache/mpl
python -m unittest discover -s tests -t .
```

## Quick start

Four voters approve the same three candidates. Two others approve only candidate 3. There are three seats, so the latter two voters form a group entitled to one seat under JR.

```python
from method.api import solve
from method.core import Instance, constraint, get_axiom, get_rule, load_all
from method.optimize.price import price

load_all()
ballots = [(0, 1, 2)] * 4 + [(3,)] * 2
election = Instance(ballots, num_candidates=4, k=3)
winners = get_rule("av")(election)
verdict = get_axiom("jr")(election, winners)
cost = price(election, "sw", (constraint("jr"),))
represented = solve(election, satisfy=("jr",), maximize="sw")
print(winners, verdict.satisfied, cost, represented)
```

AV selects `(0, 1, 2)`, earning 12 approvals and leaving the two voters unrepresented. The solver returns `(0, 1, 3)`, which attains the JR optimum of 10 approvals. The printed price is `1.2`.

## Method library

### Objectives

For voter $i$ with approval set $A_i$, utility is $u_i(W)=|A_i\cap W|$. Welfare sums these utilities. Coverage counts the positive ones. A Thiele score assigns a marginal weight to each successive approved winner. Constant weights give welfare, harmonic weights give the PAV score, and weights $(1,0,\ldots,0)$ give coverage. Distributional statistics and attribute-group utilities are in `method.objectives.metrics`. [Objective implementations](method/objectives/)

### Axioms and verification

At strength one, a group is entitled to $\ell$ seats when it has at least $\ell n/k$ voters. It is $\ell$-cohesive if its members also share $\ell$ or more approved candidates. A group is weakly $\ell$-cohesive if it can claim $|T|$ seats for some nonempty candidate set $T$ from which every member approves at least $\ell$ candidates.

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

`get_axiom(name)` returns a checker. Its `CheckResult` contains a verdict, a witness when available, an axiom-specific degree when defined, and the verification method. `method.axioms.endogenous.check_all` shares work across the seven endogenous axioms using their implications. [Axiom and objective references](docs/axioms.md)

### Rules

Full rules return exactly $k$ winners. A partial rule returns a first stage that can be extended with `method.rules.completion.complete` or composed with `two_stage`. A dash denotes an empty registry field. The guarantees and references below come from `rule_table()`. [Registry table](docs/rules.md)

| Rule | Goal | Size | Guarantees | Complexity | Reference |
| --- | --- | --- | --- | --- | --- |
| `av` | Excellence | Full | — | polynomial | Aziz et al. (2017), Justified Representation in Approval-Based Committee Voting |
| `cc` | Voter diversity | Full | JR | NP-hard | Chamberlin and Courant (1983) |
| `seq_cc` | Voter diversity | Full | JR | polynomial | Greedy maximum coverage, Nemhauser, Wolsey and Fisher (1978) |
| `div_av` | Candidate diversity | Full | DIV | polynomial for one attribute, exact optimization for several | — |
| `div_seq_cc` | Candidate diversity | Full | DIV | polynomial for one attribute, exponential in general | — |
| `gcr` | Endogenous proportionality | Partial | FJR, EJR, FPJR, PJR, JR | exponential | Peters, Pierczyński and Skowron (2021) |
| `gjcr` | Endogenous proportionality | Partial | EJR+, EJR, PJR+, PJR, JR | polynomial | Brill and Peters (2023) |
| `greedy_cc` | Endogenous proportionality | Partial | JR | polynomial | Elkind et al., The Price of Justified Representation |
| `mes` | Endogenous proportionality | Partial | EJR+, EJR, FPJR, PJR+, PJR, JR | polynomial | Peters and Skowron (2020), Brill and Peters (2023), Kalayci, Liu and Kempe (2025) |
| `mes+phragmen` | Endogenous proportionality | Full | EJR+, EJR, FPJR, PJR+, PJR, JR | polynomial | Peters and Skowron (2020), Brill and Peters (2023), Kalayci, Liu and Kempe (2025) |
| `pav` | Endogenous proportionality | Full | EJR+, EJR, PJR+, PJR, JR | NP-hard | Thiele (1895), Brill and Peters (2023) |
| `seq_pav` | Endogenous proportionality | Full | — | polynomial | Sequential Thiele method, Thiele (1895) |
| `seq_phragmen` | Endogenous proportionality | Full | PJR, JR | polynomial | Phragmén (1894), Brill et al. (2017) |
| `exo_first_stage` | Exogenous proportionality | Partial | EXO | polynomial | — |
| `exo_greedy` | Exogenous proportionality | Full | EXO | polynomial with AV completion | — |
| `gjcr+av` | Tradeoff | Full | EJR+, EJR, PJR+, PJR, JR | polynomial | Brill and Peters (2024) |
| `gjcr+cc` | Tradeoff | Full | EJR+, EJR, PJR+, PJR, JR | NP-hard | Brill and Peters (2024) |
| `greedy_cc+av` | Tradeoff | Full | JR | polynomial | Elkind et al. (2024) |
| `greedy_cc+cc` | Tradeoff | Full | JR | NP-hard | Elkind et al. (2024) |
| `mes+av` | Tradeoff | Full | EJR+, EJR, FPJR, PJR+, PJR, JR | polynomial | Brill and Peters (2024), Kalayci et al. (2025) |
| `mes+cc` | Tradeoff | Full | EJR+, EJR, FPJR, PJR+, PJR, JR | NP-hard | Brill and Peters (2024), Kalayci et al. (2025) |
| `seq_thiele` | Tradeoff | Full | — | polynomial | Sequential Thiele method, Thiele (1895) |
| `thiele` | Tradeoff | Full | — | NP-hard | Thiele (1895) |
| `random` | Baseline | Full | — | polynomial | Python standard library, random.Random.sample |

### Optimizers

`method.optimize.brute.best_committee` returns the committee, objective value, feasibility, solution method and count evaluated. With `method="auto"`, unconstrained welfare uses the top approval scores. Other requests enumerate size-$k$ committees up to `limit` (3,000,000 by default), then use a supported integer program. SciPy's HiGHS backend accepts welfare, coverage or rational Thiele weights with JR, EJR, EJR+, EXO and DIV, including supported conjunctions. Exact optimizers use lexicographic tie-breaking by default. [Enumeration](method/optimize/brute.py) · [Integer programming](method/optimize/ilp.py)

A `limit` bounds the size of an enumeration. A search `budget` bounds the work a rule or checker performs. An exact rule or automatic optimizer that cannot complete within its supported search raises `TooLargeError`. An exhausted checker can return `satisfied=None`, and `Constraint.holds` raises `UndecidedError` when a definite answer is required. A proved infeasible search has `OptResult.feasible=False`. `solve(mode="exact")` raises `InfeasibleError` for that case.

`price_exact` returns finite prices as fractions. `rule_ratio` divides an unrestricted optimum by a given committee's score. `pareto_frontier` returns nondominated welfare–coverage pairs with witness committees. To request a committee directly, use `solve(mode="rule")` for a rule with the requested guarantees or `solve(mode="exact")` to optimize subject to the constraints. [Prices](method/optimize/price.py) · [Frontiers](method/optimize/frontier.py) · [Solver](method/api.py)

## Experiments

Synthetic modules live in `synthetic_exp.experiments` and Warsaw modules in `dataset.experiments`. For example, run the worst-case constructions from the repository root.

```sh
python -m synthetic_exp.experiments.e01_worst_case --preset quick
```

Choose `--preset paper` for the paper design, `--workers N` to set the process count, or `--out DIR` for a separate run. A completed run requires `--force` to overwrite. The CSVs and provenance manifest live under `results/<id>/<preset>/` in the corresponding package. Default paper figures live in the package's `figures/` directory. Quick runs and explicit output directories put figures alongside the CSVs in a `figures/` subdirectory. The links below open paper figures as PDFs. Per-trial tables larger than 5 MB (the `trials.csv` of e02, e07, e08 and e12) are not tracked in git; the summaries, manifests and figures are. Rerun the paper preset to regenerate them: runs are seeded and reproduce the same tables. Refresh them from the repository root with `python scripts/make_tables.py --readme`.

<!-- BEGIN EXPERIMENT TABLE -->

| ID | Module | Question | Survey section | Figures |
| --- | --- | --- | --- | --- |
| e01 | [e01_worst_case](synthetic_exp/experiments/e01_worst_case.py) | Which rules attain the prices on three worst-case elections? | 4.1.1, 4.1.2, 4.3.1 | [Coverage under PJR](synthetic_exp/figures/e01_cov_pjr.pdf) · [Welfare under EXO](synthetic_exp/figures/e01_sw_exo.pdf) · [Welfare under JR](synthetic_exp/figures/e01_sw_jr.pdf) |
| e02 | [e02_average_price](synthetic_exp/experiments/e02_average_price.py) | How much welfare or coverage does endogenous proportionality cost on average? | 4.1.1, 4.3.1 | [Large elections](synthetic_exp/figures/e02_large.pdf) · [Loss by model](synthetic_exp/figures/e02_loss_by_model.pdf) · [Loss by seat count](synthetic_exp/figures/e02_loss_vs_k.pdf) · [Welfare loss by ballot noise](synthetic_exp/figures/e02_loss_vs_noise.pdf) |
| e03 | [e03_frontier](synthetic_exp/experiments/e03_frontier.py) | Which welfare–coverage tradeoffs remain attainable under JR or EJR+? | 4.2.1, 4.3.1 | [One election](synthetic_exp/figures/e03_frontier_example.pdf) · [Rules on the frontier](synthetic_exp/figures/e03_rules.pdf) · [Tradeoff curves](synthetic_exp/figures/e03_tradeoff_curves.pdf) |
| e04 | [e04_thiele_interpolation](synthetic_exp/experiments/e04_thiele_interpolation.py) | How do welfare, coverage and representation change from AV through PAV to CC? | 4.2.1 | [Exact and sequential](synthetic_exp/figures/e04_exact_vs_sequential.pdf) · [Thiele weights](synthetic_exp/figures/e04_thiele_interpolation.pdf) |
| e05 | [e05_completion](synthetic_exp/experiments/e05_completion.py) | Which completion preserves welfare or coverage, and where does the loss arise? | 4.1.1, 4.3.1, 5 | [Rule outcomes](synthetic_exp/figures/e05_completions.pdf) · [Coverage by first-stage size](synthetic_exp/figures/e05_coverage_vs_first_stage.pdf) · [Sources of loss](synthetic_exp/figures/e05_loss_decomposition.pdf) |
| e06 | [e06_relaxation](synthetic_exp/experiments/e06_relaxation.py) | How much does tightening an endogenous representation requirement cost? | 4, Conclusion | [Attained strength](synthetic_exp/figures/e06_accidental_strength.pdf) · [Price and strength](synthetic_exp/figures/e06_price_vs_strength.pdf) · [Rules and strength](synthetic_exp/figures/e06_rules_vs_strength.pdf) · [Worst-case steps](synthetic_exp/figures/e06_worst_case_steps.pdf) |
| e07 | [e07_exo_vs_endo](synthetic_exp/experiments/e07_exo_vs_endo.py) | When do predefined voter groups receive their share, and at what cost? | 4.1.2, 4.3.3 | [EXO by rule](synthetic_exp/figures/e07_exo_by_rule.pdf) · [Welfare losses](synthetic_exp/figures/e07_prices.pdf) · [Joint EXO](synthetic_exp/figures/e07_two_attributes.pdf) |
| e08 | [e08_quota_tightness](synthetic_exp/experiments/e08_quota_tightness.py) | How do quota tightness and the choice of quota basis affect outcomes? | 4.2.2, 4.3.2 | [Price of combined constraints](synthetic_exp/figures/e08_joint_price.pdf) · [Price and tightness](synthetic_exp/figures/e08_price_vs_tightness.pdf) · [Missed quotas](synthetic_exp/figures/e08_quota_miss.pdf) |
| e09 | [e09_noise](synthetic_exp/experiments/e09_noise.py) | How robust are rule outcomes to errors and truncation in approval ballots? | Conclusion | [Violation degree](synthetic_exp/figures/e09_noise_degree.pdf) · [EJR+ satisfaction](synthetic_exp/figures/e09_noise_ejr_plus.pdf) · [Objective shares](synthetic_exp/figures/e09_noise_objectives.pdf) · [Ballot truncation](synthetic_exp/figures/e09_truncation.pdf) |
| e10 | [e10_runtime](synthetic_exp/experiments/e10_runtime.py) | How do runtimes of rules and representation checkers scale? | 5 (algorithms) | [Candidate sweep](synthetic_exp/figures/e10_checkers_vs_m.pdf) · [Voter sweep](synthetic_exp/figures/e10_rules_vs_n.pdf) |
| e11 | [e11_extremal_search](synthetic_exp/experiments/e11_extremal_search.py) | How high can prices rise, and which constraints become jointly infeasible? | 4.1, 4.3 | [Largest price found](synthetic_exp/figures/e11_max_price_found.pdf) |
| e12 | [e12_guarantee_matrix](synthetic_exp/experiments/e12_guarantee_matrix.py) | How often does each rule satisfy each endogenous axiom and how much of each optimum does it attain? | 5 (algorithms) | [Four models pooled](synthetic_exp/figures/e12_guarantee_matrix.pdf) · [Cohesive party lists](synthetic_exp/figures/e12_guarantee_matrix_cohesive.pdf) |
| r1 | [r1_axiom_likelihood](dataset/experiments/r1_axiom_likelihood.py) | How often does a uniform committee satisfy JR or EJR+ in Warsaw? | 3.3.1, 5 (data) | [Satisfaction by seat count](dataset/figures/r1_share_vs_k.pdf) |
| r2 | [r2_prevalence](dataset/experiments/r2_prevalence.py) | Which projects appear in uniformly sampled committees satisfying JR or EJR+? | 3.3.1, 5 (data) | [Prevalence and approvals](dataset/figures/r2_prevalence_vs_approval.pdf) |
| r3 | [r3_rules](dataset/experiments/r3_rules.py) | How do nine rules trade welfare, coverage and representation in Warsaw? | 4.1.1, 4.3.1, 5 | [Axiom verdicts](dataset/figures/r3_axioms.pdf) · [AV overlap](dataset/figures/r3_overlap_with_av.pdf) · [Welfare and coverage](dataset/figures/r3_welfare_coverage.pdf) |
| r4 | [r4_real_prices](dataset/experiments/r4_real_prices.py) | How much welfare or coverage does endogenous proportionality cost in Warsaw? | 4.1.1, 4.3.1 | [AV violation degrees by seat count](dataset/figures/r4_av_degree_vs_k.pdf) · [Half-size committees](dataset/figures/r4_price_at_half.pdf) |
| r5 | [r5_real_attributes](dataset/experiments/r5_real_attributes.py) | Do Warsaw voter groups and project categories receive their proportional shares? | 4.1.2, 4.2.2, 4.3.4 | [Category shares](dataset/figures/r5_category_shares.pdf) · [Price of quotas](dataset/figures/r5_div_price.pdf) · [Group utility ratios](dataset/figures/r5_exo_ratio_by_group.pdf) |

<!-- END EXPERIMENT TABLE -->

The e12 paper run compares 15 rules with 30 voters and four seats. One matrix pools 1,000 nine-candidate elections across impartial culture, 2D Euclidean, noisy party lists and resampling. The other covers 250 elections with 12 candidates in three equal-sized lists, voter party probabilities of 0.5, 0.3 and 0.2, and 2% approval-entry noise. AV satisfied JR in 99.2% of the pooled elections and 35.6% of the cohesive ones. Each matrix gives seven axiom satisfaction rates and mean shares of optimal welfare and coverage, rounded to the nearest 0.1 percentage point. Check marks denote registry guarantees, including those inherited by GCR + AV. [Guarantee tables](docs/guarantees.md) · [Summary CSV](synthetic_exp/results/e12/paper/summary.csv)

## Data

Pabulib records participatory budgeting ballots, costs and official project selections. The loader treats projects as unit-cost candidates and retains their original costs and budget as metadata. `load_selected(key, k="half")` sets the number of seats to the floor of half the project count. Use `k="selected"` for the official number of winners or pass an integer.

| Year | Bundled Warsaw selection keys |
| --- | --- |
| 2017 | `wysokie_okecie_2017`, `praga_polnoc_2017` |
| 2018 | `ursynow_wp_2018`, `wola_2018`, `wilanow_2018` |
| 2019 | `obszar_3_2019`, `srodmiescie_2019`, `bemowo_2019`, `ochota_2019` |
| 2022 | `praga_polnoc_2022` |

The dataset guide gives the source of each election, voter and project counts, attribute coverage and conversion conventions. [Dataset guide](dataset/README.md)

## Archive

The frozen previous repository contains the Generative Social Choice code, recorded results and earlier multiwinner experiments. Its offline checks run from `archive/` using its own environment. [Archived setup and run guide](archive/RUN_GUIDE.md)

```sh
cd archive
python -m unittest discover -s tests -p 'test_*.py' -v
python -m unittest discover -s codex/polarized_ds -p 'test_*.py' -v
python -m unittest discover -s codex/polarized_ds/analysis -p 'test_*.py' -v
python -m unittest multiwinner_sim.test_core multiwinner_sim.test_extended -v
```

## Conventions and extensions

Candidate indices start at zero. Committees are sorted tuples. Group thresholds use exact integer or fraction arithmetic with the election's $k$, including for partial committees. Budget, load and price comparisons that select winners use exact rational values. Generators and randomized rules take explicit seeds. Equal scores favor the smaller candidate index unless the rule specifies a secondary criterion. The registry gives experiments stable names for objectives, axioms and rules. [Repository contract](AGENTS.md)

**Add a rule**

1. Implement `fn(instance, **params) -> Committee` in `method/rules/`. Use distinct ballot types and multiplicities where possible and return the winners in candidate order.
2. Decorate the function with `register_rule`, supplying its name, goal, guarantees, complexity, reference and partial/full flag. `load_all()` discovers modules in the rules package.
3. Test against an independent small reference and check each claimed guarantee on seeded elections. Run `python scripts/make_tables.py` and refresh the rule table in this README.

**Add an axiom**

1. Implement `fn(instance, committee, **params) -> CheckResult` in `method/axioms/`. Use the shared thresholds, return a witness for a violation and record an exhausted search as undecided.
2. Decorate the checker with `register_axiom`, supplying its name, goal, verification complexity and reference. A client can then use `constraint(name, **params)` in an optimization request.
3. Test the definition against an independent small search, including boundary cases and partial committees. Run `python scripts/make_tables.py` to refresh the reference tables.
