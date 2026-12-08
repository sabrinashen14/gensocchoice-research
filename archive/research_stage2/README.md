# Stage 2: axioms and experiments

This is the research/code increment for the nine-paper reading list. It contains
an implementation comparison, tests, and reproducible synthetic experiments for
the partner's final report. It is not a final report or a reproduction of every
experiment in the papers.

## Start here

- [AXIOMS.md](AXIOMS.md): definitions, relationships, settings, and interpretation issues.
- [PAPERS.md](PAPERS.md): all nine readings, source links, and code coverage.
- [FINDINGS.md](FINDINGS.md): measured results and their limits.
- `results/`: CSV summaries plus ballots, coalitions, assignments, and manifests.
- `verification/`: fresh test logs and consistency checks.

## Run from the project root

The added simulator needs Python 3.10+ and only the standard library:

```bash
python3 -m unittest multiwinner_sim.test_core multiwinner_sim.test_extended -v
python3 -m multiwinner_sim.run_extended --repetitions 20 --output research_stage2/my_new_results
```

Use a new output directory. The runner refuses to overwrite an existing run.
The original `python3 -m multiwinner_sim.run` continues to work unchanged.

For all existing PROSE tests, install the environment in `environment.yml`, plus
`tqdm`, then use the commands in `RUN_GUIDE.md`. The fresh logs here record 61
passing tests across four suites. No model download, GPU, API key, or new inference
was used for this increment. The original saved results are historical evidence.

## Added files

| Module | Purpose |
| --- | --- |
| `multiwinner_sim/advanced.py` | Seven approval axioms, witnesses, GJCR, strict rank-PJR+ |
| `multiwinner_sim/budgeting.py` | Exact additive-utility PB EJR/FJR on small instances |
| `multiwinner_sim/opinions.py` | Finite BJR/cBJR assignment searches; literal 2026 checks; approximate DiverseBJR algorithm |
| `multiwinner_sim/audit_opinions.py` | JSON entry point for a supplied statement utility matrix/assignment |
| `multiwinner_sim/run_extended.py` | Paired voting-rule experiments and exact fairness-constrained optimization |
| `multiwinner_sim/test_extended.py` | Independent oracles, literature examples, validation, and regression tests |

Seven voting-rule options are evaluated: random, approval voting, sequential PAV,
exact PAV, GJCR with approval-score completion, greedy balanced coverage, and the
2026 diversity-aware approximation. The last two names describe algorithms;
their outputs are checked independently rather than assumed to satisfy BJR.

## Applying this update to your existing VS Code project

If using the small update ZIP, extract it and copy `multiwinner_sim/` and
`research_stage2/` into your existing project root. Merge the folders. Existing
source files are not replaced: all six implementation/test files are additions.
Keep your existing `.git` directory. Then:

```bash
git add multiwinner_sim research_stage2
git commit -m "Add extended representation axioms and reproducible comparisons"
git push origin main
```

The full ZIP is an alternative fresh copy including the supplied PROSE code,
datasets and old results. It has no `.git` folder and does not replace your
repository history. Keep original `LICENSE` and author attribution.

## Audit your own statements

`examples/opinion_input.json` demonstrates the export format. Utilities are an
integer matrix with one row per voter and one column per candidate. All values
must use a common scale; costs are positive integers. `committee` lists selected
column IDs. An optional `assignment` lists the selected column assigned to each
voter. Optional `costs`, `budget`, `b`, and `d` activate cost-aware checks.

```bash
python3 -m multiwinner_sim.audit_opinions --input research_stage2/examples/opinion_input.json --output research_stage2/my_audit.json
```

For fractional scores, multiply every utility and additive error b by a common
factor to obtain integers; do not round scores silently. Without an assignment,
exact search is limited to 12 voters and a state budget. With a supplied balanced
assignment, the audit can handle larger populations. Failure of one assignment
is not proof that all assignments fail. A pass on observed/generated candidates
never proves there is no blocking statement elsewhere in the language universe.

## Interpretation boundaries

Voters are static agents reporting heterogeneous preferences. No communication,
learning, manipulation, or strategic voting is simulated. There is no single
welfare scale shared by approval counting, additive project utilities, and
assigned-statement utility. Compare like settings and explicitly name the metric.
Synthetic pass rates are neither universal guarantees nor confidence about real
voters. Secondary axioms and unfinished extensions are listed in PAPERS.md.
