# AGENTS.md

Conventions and interface contract for every agent working in this repository.
Read this file completely before writing code.

## 1. What this repository is

A simulation platform for the survey paper *"Excellence, Proportionality, and
Diversity in Approval-Based Multiwinner Voting: A Survey of Interactions and
Tradeoffs"* (`paper/main.tex`). The paper studies three goals and their pairwise
tradeoffs, quantified by the *price of X*:

| Goal | Formalization | Kind |
| --- | --- | --- |
| Excellence | social welfare `sw` | objective |
| Diversity of voters' opinions | coverage `cov` | objective |
| Diversity of candidates' attributes | quotas `DIV_t`, `DIV_T` | constraint |
| Proportionality, endogenous groups | JR, PJR, EJR, PJR+, EJR+, FPJR, FJR | constraint |
| Proportionality, exogenous groups | `EXO_t`, `EXO_T` | constraint |

Layout:

```
method/          the library: core (contract), objectives, axioms (checkers), rules (algorithms), optimize
dataset/         Pabulib loader, selected real instances, real-data experiments
synthetic_exp/   generators, shared experiment infrastructure, experiments, results, figures
tests/           unittest suites
archive/         the frozen previous repository (read-only reference)
paper/           the LaTeX draft (read-only)
```

## 2. Hard rules

1. **English only** in everything written to the repository: code, comments,
   docstrings, READMEs, figure text, CSV headers, commit-ready notes.
2. **Ownership.** Your task brief lists the paths you own. Create and modify files
   only there. Never touch `method/core/`, `AGENTS.md`, `archive/`, `paper/`,
   `dataset/pabulib/raw/`, or these shared files: `method/__init__.py`,
   `method/axioms/__init__.py`, `method/rules/__init__.py`,
   `method/optimize/__init__.py`, `tests/__init__.py`,
   `synthetic_exp/experiments/__init__.py`, `dataset/experiments/__init__.py`.
   You may create `__init__.py` files inside directories you own entirely.
3. **Other agents edit this working tree concurrently.** If a module you depend
   on (per section 5) is missing or raises on import, it is still being written:
   keep working on what you can, then wait and retry (`sleep 60`, up to 20
   times). Never create, stub, copy, or "fix" a file outside your ownership. If
   something outside your ownership is wrong, describe it precisely in your final
   report.
4. **No git write commands, no network, no package installation.**
5. **Interpreter and tests.** Use the Python interpreter named in your brief
   (Python 3.11 with numpy, scipy, matplotlib, pandas). Tests use the standard
   library: `python -m unittest tests.<module> -v`. Run only your own test
   modules. Set `MPLBACKEND=Agg` and `MPLCONFIGDIR=.cache/mpl` when plotting.
6. **Exactness.** Every size threshold goes through `method.core.thresholds`
   (integer/Fraction arithmetic). Budgets, loads and prices that decide a
   committee are computed with `fractions.Fraction`. Never decide an axiom by
   comparing floats.
7. **Determinism.** No global random state. Randomness comes from an explicit
   `seed` through `random.Random(seed)` or `numpy.random.default_rng(seed)`.
   Ties are broken toward the smaller candidate index unless stated otherwise;
   exact optimizers return the lexicographically smallest optimal committee.
8. **Scale.** Work on `instance.ballot_types` (distinct ballots with
   multiplicities) rather than on voters wherever the mathematics allows it.
   Polynomial procedures must handle n = 100,000 voters and m = 150 candidates.
9. **Independent tests.** Your tests check your code against small self-contained
   reference implementations written inside the test file (for example brute
   force over voter coalitions), not against another agent's module.
10. **Theory is a hypothesis.** A guarantee from the literature (for example
    "MES satisfies EJR") is recorded as registry metadata and tested on random
    small instances. If a test of such a guarantee fails, first suspect your
    code; if you are convinced the claim itself fails, keep the failing example
    and report it. Never weaken a test or silently change a definition.
11. **Final report** (your last message): files created; public API; exact test
    command and result; deviations from this contract; known limitations; any
    theoretical claim that failed empirically.

## 3. Notation and exact definitions

`C` candidates `0..m-1`; `N` voters `0..n-1`; `A_i` approval set of voter `i`;
`N(c)` supporters of `c`; `k` committee size; `W` a committee (at most `k`
candidates; first stages of two-stage rules return partial committees, and every
definition below uses the instance's `k`, never `|W|`).

- `u_i(W) = |A_i ∩ W|`; `sw(W) = Σ_i u_i(W)`; `cov(W) = |{i : u_i(W) ≥ 1}|`.
- A group `S` is **entitled to ℓ seats** iff `meets_quota(|S|, ℓ, n, k, strength)`,
  i.e. `|S| ≥ ℓ·n/(k·strength)`. `strength = 1` gives the textbook axioms.
- `S` is **ℓ-cohesive** iff it is entitled to ℓ seats and `|∩_{i∈S} A_i| ≥ ℓ`.
- `S` is **weakly ℓ-cohesive** iff there is a nonempty `T ⊆ C` such that `S` is
  entitled to `|T|` seats and `|A_i ∩ T| ≥ ℓ` for every `i ∈ S`.
- **JR**: every 1-cohesive `S` has a voter with `u_i(W) ≥ 1`.
- **PJR**: every ℓ-cohesive `S` has `|W ∩ ∪_{i∈S} A_i| ≥ ℓ`.
- **EJR**: every ℓ-cohesive `S` has a voter with `u_i(W) ≥ ℓ`.
- **PJR+**: there are no `c ∉ W`, `ℓ`, `S ⊆ N(c)` entitled to ℓ seats with
  `|W ∩ ∪_{i∈S} A_i| < ℓ`.
- **EJR+**: there are no `c ∉ W`, `ℓ`, `S ⊆ N(c)` entitled to ℓ seats with
  `u_i(W) < ℓ` for all `i ∈ S`.
- **FPJR**: every weakly ℓ-cohesive `S` has `|W ∩ ∪_{i∈S} A_i| ≥ ℓ`.
- **FJR**: every weakly ℓ-cohesive `S` has a voter with `u_i(W) ≥ ℓ`.
- Implications (stronger ⇒ weaker): EJR+ ⇒ EJR ⇒ PJR ⇒ JR; EJR+ ⇒ PJR+ ⇒ PJR;
  FJR ⇒ EJR; FJR ⇒ FPJR ⇒ PJR.
- **EXO_t** (voter attribute `t`): for every group `S = N_{t,d}`, with
  `q_S = floor(k·|S|/n)` and `τ_S = max_{|B| ≤ q_S} Σ_{c∈B} |N(c) ∩ S|` (the sum of
  the `q_S` largest in-group approval counts), require
  `u_S(W) = Σ_{c∈W} |N(c) ∩ S| ≥ strength·τ_S`. **EXO_T**: for all listed attributes.
- **DIV_t** (candidate attribute `t`): `L_{t,d} ≤ |W ∩ C_{t,d}| ≤ U_{t,d}` for every
  value `d` listed in the quotas. **DIV_T**: for all listed attributes.
- **Price of X** for objective `G`: `max_{|W|=k} G(W) / max_{|W|=k, W ⊨ X} G(W)`;
  `math.inf` if no committee satisfies `X` or the constrained optimum is 0 while
  the unconstrained one is positive; `1.0` if both optima are 0.
- `CheckResult.degree`: JR → `max_c |{i ∈ N(c) : u_i(W) = 0}|·k/n`; EJR+ →
  `max_{c∉W, ℓ} |{i ∈ N(c) : u_i(W) < ℓ}|·k/(ℓ·n)` (both: violated iff
  `degree ≥ 1/strength`); EXO → `min_S u_S(W)/τ_S` with ratio 1 when `τ_S = 0`
  (satisfied iff `≥ strength`); DIV → total number of seats by which quotas are
  missed (satisfied iff 0); other axioms → `None`.

## 4. The core contract (already implemented; read `method/core/`)

`Instance`, `Committee`, `CheckResult`, `Constraint`, `constraint()`, `Quotas`,
`UndecidedError`, `TooLargeError`, `InfeasibleError`; thresholds `as_fraction`,
`meets_quota`, `min_group_size`, `max_justified_seats`, `proportional_seats`;
registry `register_objective`, `register_axiom`, `register_rule`, `get_objective`,
`get_axiom`, `get_rule`, `rule_info`, `rule_table`, `load_all`, `canonical`.

Signatures: objectives `fn(instance, committee) -> number`; axioms
`fn(instance, committee, **params) -> CheckResult`; rules
`fn(instance, **params) -> Committee` (sorted tuple). Every public function in
section 5 is registered under the name shown in quotes.

## 5. Module interfaces

```
method.objectives.basic      sw(instance, committee) -> int                      "sw"
                             cov(instance, committee) -> int                     "cov"
method.objectives.thiele     av_weights(k) cc_weights(k) pav_weights(k) power_weights(alpha, k)
                             geometric_weights(p, k)            -> tuple[Fraction, ...]  (w_1..w_k, w_1 = 1)
                             thiele_score(instance, committee, weights) -> Fraction
method.objectives.metrics    utility_profile(instance, committee) -> dict  (min, mean, bottom10_mean, zero_share, gini)
                             group_utilities(instance, committee, attribute) -> dict[value, dict]  (size, total, mean)

method.axioms.endogenous     check_jr check_pjr check_ejr check_pjr_plus check_ejr_plus check_fpjr check_fjr
                               (instance, committee, *, strength=1, budget=2_000_000) -> CheckResult
                               registered "jr" "pjr" "ejr" "pjr+" "ejr+" "fpjr" "fjr"
                             check_all(instance, committee, *, axioms=ALL_AXIOMS, strength=1, budget=2_000_000)
                               -> dict[str, CheckResult]      (uses implications to avoid searches)
                             ALL_AXIOMS, IMPLICATIONS
method.axioms.exogenous      exo_seats(instance, attribute) -> dict[value, int]         (q_S)
                             exo_thresholds(instance, attribute) -> dict[value, int]    (tau_S)
                             check_exo(instance, committee, *, attributes=None, strength=1) -> CheckResult   "exo"
method.axioms.diversity      check_div(instance, committee, *, quotas) -> CheckResult                        "div"
                             div_feasible(instance, quotas, *, budget=2_000_000) -> bool | None
                             proportional_quotas(instance, attributes, *, tightness=1.0, basis="pool") -> Quotas

method.rules.av              av(instance) -> Committee                                    "av"
method.rules.cc              cc(instance, *, limit=2_000_000) -> Committee  (exact)        "cc"
                             seq_cc(instance) -> Committee                                "seq_cc"
method.rules.thiele          thiele(instance, *, weights, limit=2_000_000) -> Committee    "thiele"
                             seq_thiele(instance, *, weights) -> Committee                "seq_thiele"
                             pav(instance, *, limit=2_000_000)   seq_pav(instance)        "pav" "seq_pav"
method.rules.random          random_committee(instance, *, seed=0) -> Committee           "random"
method.rules.completion      complete(instance, partial, *, method="av", seed=0, limit=2_000_000) -> Committee
                               methods: "av" "seq_cc" "cc" "seq_pav" "seq_phragmen" "random"
                             two_stage(base, completion="av", **base_params) -> callable(instance) -> Committee
                               registered "greedy_cc+av" "greedy_cc+cc" "gjcr+av" "gjcr+cc" "mes+av" "mes+cc"
method.rules.greedy_cc       greedy_cc(instance, *, strength=1) -> Committee  (partial)   "greedy_cc"
method.rules.gjcr            gjcr(instance, *, strength=1) -> Committee       (partial)   "gjcr"
method.rules.mes             mes(instance, *, return_budgets=False) -> Committee | (Committee, tuple[Fraction, ...])
                               (partial; budgets are per voter)                           "mes"
method.rules.phragmen        seq_phragmen(instance, *, start=(), initial_budgets=None) -> Committee   "seq_phragmen"
                             mes_phragmen(instance) -> Committee                          "mes+phragmen"
method.rules.gcr             gcr(instance, *, budget=2_000_000) -> Committee  (partial)   "gcr"
method.rules.exo             exo_first_stage(instance, *, attribute) -> Committee (partial)   "exo_first_stage"
                             exo_greedy(instance, *, attribute, completion="av") -> Committee "exo_greedy"
method.rules.div             div_av(instance, *, quotas) -> Committee  (raises InfeasibleError)   "div_av"
                             div_seq_cc(instance, *, quotas) -> Committee                         "div_seq_cc"

method.optimize.brute        committee_count(m, k) -> int
                             best_committee(instance, objective="sw", constraints=(), *, method="auto",
                                            limit=3_000_000) -> OptResult
                             OptResult(committee, value, feasible, method, evaluated)
                             feasible_fraction(instance, constraints, *, samples=None, seed=0, limit=3_000_000) -> float
                             candidate_prevalence(instance, constraints, *, samples=None, seed=0,
                                                  limit=3_000_000) -> tuple[float, ...]
method.optimize.price        price(instance, objective, constraints, *, method="auto") -> float
                             rule_ratio(instance, committee, objective, *, method="auto") -> float   (optimum / G(W))
method.optimize.frontier     pareto_frontier(instance, constraints=(), *, limit=3_000_000)
                               -> list[tuple[int, int, Committee]]      (sw, cov, committee), nondominated
                             tradeoff_curve(instance, constraints=(), *, alphas, maximize="sw")
                               -> list[tuple[float, float]]
method.optimize.explain      explain_loss(instance, objective, constraints, *, method="auto") -> dict
method.optimize.ilp          best_committee_ilp(instance, objective, constraints, *, time_limit=None) -> OptResult
                             SUPPORTED_CONSTRAINTS            (written last; optional dependency of "auto")
method.api                   solve(instance, *, satisfy=(), maximize="sw", mode="rule", **params) -> Committee

dataset.pabulib              read_pb(path) -> PabulibFile(meta, projects, votes, path)
                             to_instance(pb, *, k="half") -> Instance     (k: "half" | "selected" | int)
dataset.selection            SELECTED, selected_path(name), load_selected(name, *, k="half") -> Instance,
                             scan_metadata(raw_dir) -> list[dict]

synthetic_exp.generators.worst_case     lackner_skowron(s)  elkind_coverage(k)  exo_single_attribute(k, r)
                                        exo_two_attributes_infeasible()  fpjr_pav_example()  fjr_not_ejr_plus_example()
                                        div_two_attributes_infeasible() -> (Instance, Quotas)
                                        div_infinite_price() -> (Instance, Quotas)
synthetic_exp.generators.random_models  impartial_culture(n, m, k, *, p, seed)
                                        euclidean(n, m, k, *, dim, radius, seed)
                                        resampling(n, m, k, *, p, phi, seed)
                                        party_list(n, m, k, *, parties=3, weights=None, noise=0.0, seed)
                                        MODELS: dict[str, callable]
synthetic_exp.generators.attributes     grouped_electorate(n, m, k, *, groups, homophily, seed, group_sizes=None)
                                        add_voter_attribute(instance, name, *, groups, seed, source=None, correlation=0.0)
                                        add_candidate_classes(instance, name, *, classes, skew, seed)
synthetic_exp.generators.perturb        flip_noise(instance, *, eps, seed)   truncate_ballots(instance, *, max_length, seed)
synthetic_exp.common                    experiment_cli, run_trials, write_table, write_manifest, fresh_output_dir
synthetic_exp.plotting                  apply_style, color_for, marker_for, display_name, save_figure
```

Search limits: exact procedures raise `TooLargeError` (rules, optimizers) or return
`satisfied=None` (axiom checkers) instead of running for a long time.
`method="auto"` in the optimizers uses enumeration when `C(m, k) ≤ limit` and
otherwise `method.optimize.ilp` if it can be imported and supports the request.

## 6. Experiments

- One module per experiment: `synthetic_exp/experiments/eNN_<name>.py` or
  `dataset/experiments/rN_<name>.py`, runnable as
  `python -m <module> --preset quick|paper [--out DIR] [--workers N] [--force]`.
- Each exposes `run(preset, out_dir, workers) -> Path` (writes tidy CSV files and
  `manifest.json` with parameters, seeds, versions and source hashes; refuses to
  overwrite an existing run unless `--force`) and `plot(out_dir) -> list[Path]`
  (reads only the CSV files; saves PDF and PNG).
- `quick` finishes in under 30 seconds and is run by the experiment's test;
  `paper` finishes in under 5 minutes on a 12-core laptop.
- Default outputs: `synthetic_exp/results/eNN/<preset>/`, `synthetic_exp/figures/`,
  `dataset/results/rN/<preset>/`, `dataset/figures/`.
- Figures: use `synthetic_exp.plotting` only (no ad-hoc colors). One y-axis per
  panel, labeled axes with units, a legend whenever there are two or more
  series, theoretical bounds drawn as thin dashed neutral lines and named in the
  legend, no in-figure titles (captions live in the paper).
