# Synthetic approval elections

The generators build `method.core.Instance` elections with voters numbered from zero, candidate indices `0..m-1`, and committee size `k`. They are available from `synthetic_exp.generators` and from the individual modules listed below.

## Running an experiment

From the repository root, select the experiment module and run it with Python 3.11. To reproduce the small worst-case elections, run

```sh
MPLBACKEND=Agg MPLCONFIGDIR=.cache/mpl python -m synthetic_exp.experiments.e01_worst_case --preset quick
```

Use `--preset quick` for a run of under 30 seconds and `--preset paper` for the full experiment, designed for under five minutes on a 12-core laptop. `--workers N` controls the process count. The default reserves two CPUs and uses between one and eight workers. `--no-plot` writes the data only. `--out DIR` selects a run directory.

| Run | CSVs and manifest | Figures |
| --- | --- | --- |
| Default quick | `synthetic_exp/results/eNN/quick/` | `figures/` inside the run directory |
| Default paper | `synthetic_exp/results/eNN/paper/` | `synthetic_exp/figures/` |
| Explicit `--out DIR`, either preset | `DIR/` | `DIR/figures/` |

The same helpers serve real-data experiments with `root="dataset"` and experiment identifiers such as `r1`. Paper figure stems in a shared directory should include the experiment identifier.

## Writing an experiment

- Define `EXPERIMENT`, `run(preset="quick", out_dir=None, workers=1, *, force=False) -> Path`, and `plot(out_dir, fig_dir=None) -> list[Path]`. Pass these functions to `experiment_cli(run, plot, experiment=EXPERIMENT, description=__doc__)` inside the module's main guard.
- Begin `run` with a UTC start time from `datetime.now(timezone.utc)` or a Unix timestamp from `time.time()`. Use `results_dir(EXPERIMENT, preset)` for the default output path and `fresh_output_dir(out_dir, force=force)` to prepare it. A manifest marks a completed run. Replacing it requires `--force`, which removes the direct CSV files, the manifest, and the run's `figures/` directory.
- Pass a module-level, single-argument trial function and a sequence of tasks to `run_trials`. Put the seed in each task. The mapper preserves input order across worker counts and chunk sizes. It runs inline with one worker or when the spawn pool cannot start. Trial functions should return rows to the parent process for writing.
- Write one observation per row with `write_table(path, rows, columns=...)`. Explicit columns also give an empty table a header. The default order follows the first appearance of each key. The CSV preserves floating-point precision and represents missing values with empty cells. `read_table(path)` returns a pandas DataFrame.
- Write `write_manifest(out_dir, experiment=..., preset=..., params=..., seeds=..., sources=..., started=..., extra=...)` after the CSVs, then return the run directory. The manifest records `started_utc`, `ended_utc`, `wall_seconds`, Python and platform details, dependency `versions`, and `git_commit`. Its `sources` mapping gives the SHA-256 digest of each input file. A source directory contributes its Python files recursively. Repository files use repository-relative keys. Optional experiment-specific fields go under `extra`.
- Make `plot` read its inputs from the CSV files and return the paths from `save_figure`. When called with `fig_dir=None`, it writes to `Path(out_dir) / "figures"`. The CLI selects the figure destination and prints the paths of the tables, manifest, and figures.

## Constructions with known optima

The following functions are in `generators.worst_case`. Each price divides the unconstrained optimum by the constrained optimum for committees of exactly `k` members.

| Generator | Election and property | Unconstrained optimum | Constrained optimum | Price |
| --- | --- | ---: | ---: | ---: |
| `lackner_skowron(s)` | Welfare under JR, with `n = k = s²` and `m = 2k − s` | `sk` | `2k − s` | `k/(2s − 1)` |
| `elkind_coverage(k)` | Coverage under PJR, with even `k`, `n = 2k` and `m = 3k/2` | `2k − 1` | `3k/2` | `(4k − 2)/(3k)` |
| `exo_single_attribute(k, r)` | Welfare under EXO for `k` groups of `r` voters, with `m = k + (k − 1)r` | `kr` | `r + k − 1` | `kr/(r + k − 1)` |
| `exo_two_attributes_infeasible()` | Welfare under EXO for both voter attributes | 4 | Infeasible | ∞ |
| `div_two_attributes_infeasible()` | Welfare under DIV for both candidate attributes | 2 | Infeasible | ∞ |
| `div_infinite_price()` | Welfare under DIV, with two voters each approving candidates 4 and 5 | 4 | 0 | ∞ |

In the two-attribute EXO instance, `{1, 2}` represents partition `t` and `{0, 1}` represents partition `t2`. In the two-attribute DIV instance, `t` requires one candidate from each class and `t2` requires both seats from class 1. Each DIV generator returns `(instance, quotas)`. In `div_infinite_price()`, the only feasible committee is `{0, 1, 2, 3}`, giving coverage zero as well.

Two additional constructions store a witness in `instance.meta["committee"]`.

- `fpjr_pav_example()` is the six-voter example of Kalayci, Liu and Kempe. The PAV committee `{0, 1, 2, 6, …, 14}` satisfies EJR+. The first three voters are entitled to six seats and each approves four candidates in `{0, …, 5}`. Together they approve only three committee members, violating FPJR.
- `fjr_not_ejr_plus_example()` has ballots `{0, 1}` and `{0, 2}`. The committee `{1, 2}` satisfies FJR. Both voters approve the omitted candidate 0 and each has utility one, giving an EJR+ violation at two seats.

Metadata records the generator, dimensions, and input parameters. For a price construction, keys such as `optimal_sw`, `optimal_sw_jr`, and `price_sw_jr` identify the quantity by objective and axiom. An infeasible constrained optimum is `None`. Integer optima preserve the exact numerator and denominator of each finite price.

## Random profiles and transformations

All random draws use a local NumPy generator initialized with the supplied `seed`. The four keys of `random_models.MODELS` match the function names below.

| Model | Approval law |
| --- | --- |
| `impartial_culture(n, m, k, *, p, seed)` | Each voter-candidate entry is an independent Bernoulli draw with probability `p`. |
| `euclidean(n, m, k, *, dim, radius, seed)` | Voters and candidates occupy independent uniform points in the unit cube. Approvals include points at Euclidean distance at most `radius`. |
| `resampling(n, m, k, *, p, phi, seed)` | The central ballot contains exactly `floor(pm)` uniformly selected candidates. Each entry copies the center with probability `1 − phi` and otherwise draws a fresh Bernoulli approval at rate `p`. The center is in `meta["central_ballot"]`. |
| `party_list(n, m, k, *, parties=3, weights=None, noise=0, seed)` | Candidate parties occupy contiguous near-equal blocks. Voters choose a party in proportion to its weight, uniformly by default. Each starts with their party's whole block, then each entry flips independently at rate `noise`. Both sides have a `party` attribute. |

`generators.attributes` supplies three ways to control group structure.

- `grouped_electorate(n, m, k, *, groups, homophily, seed, group_sizes=None, approval_rate=0.2)` adds `group` to both sides. Candidate blocks are contiguous and near-equal. Voter groups have the specified counts or are likewise balanced. With rate `p`, homophily `h`, and `g` groups, the own-group approval probability is `min(1, p(1 + h(g − 1)))` and the other-group probability is `p(1 − h)`. The overall expected rate equals `p` when the share of same-group pairs is `1/g` and the cap is inactive. With clipping or uneven group shares, the mean is the pair-weighted average of the two probabilities.
- `add_voter_attribute(instance, name, *, groups, seed, source=None, correlation=0)` draws a uniform label in `0..groups-1` and copies the source index with the given probability. Integer source values supply their own indices. Other categories are indexed by first appearance. Copying takes the index modulo `groups`. Voters with a missing source value, or without a source attribute specified, get uniform labels.
- `add_candidate_classes(instance, name, *, classes, skew, seed)` ranks candidates by approval count, breaking ties by smaller candidate index. Near-equal blocks of ranks define the classes, starting at class 0. A candidate keeps the rank-based class with probability `skew` and otherwise draws a uniform class.

`generators.perturb.flip_noise(instance, *, eps, seed)` independently flips every entry with probability `eps`. `generators.perturb.truncate_ballots(instance, *, max_length, seed)` keeps a uniform subset of exactly `min(ballot length, max_length)` approvals for each voter. Both preserve the committee size, attributes and candidate names. A zero flip rate or an already-satisfied length limit returns the original instance. Transformations that produce a new instance store their parameters in its metadata and the original metadata under `source_meta`.

## Figure style

Call `synthetic_exp.plotting.apply_style()` before creating a figure. Use `SINGLE_COLUMN` (3.4 × 2.6 inches) or `DOUBLE_COLUMN` (7.0 × 2.8 inches). Label each axis with its quantity and units, use one y-axis per panel, and include a legend whenever two or more series appear. Put titles in paper captions. `save_figure(fig, stem)` writes both PDF and 200 dpi PNG with tight bounds.

Use `color_for`, `marker_for`, `linestyle_for`, and `display_name` with the series identifier. Each family keeps its color across panels and orderings.

| Color | Series |
| --- | --- |
| Blue `#257de0` | AV, EXO axiom, social welfare, impartial culture |
| Orange `#f47230` | CC and seq-CC, EXO rules, FPJR, coverage, 1D Euclidean |
| Aqua `#00b894` | PAV and Thiele rules, PJR+, 2D Euclidean |
| Yellow `#f2a600` | GreedyCC, JR, resampling |
| Magenta `#ee7fac` | GJCR, EJR+, party list |
| Green `#008a17` | MES, EJR, grouped electorate |
| Violet `#6a4ce2` | seq-Phragmén, DIV rules, PJR |
| Red `#ec4647` | GCR, FJR |
| Gray `#666666` | Random, optimum, unconstrained, DIV axiom, unknown series |

- Use `PALETTE` in order for categorical series outside the rule, axiom, objective, and model families. Assign each color once, for up to eight series.
- Use `NEUTRAL_DARK` (`#191919`) for a series representing a conjunction of constraints.
- Use `sequential_colors(n)` for the light-to-dark blue shades of `n` ordered numeric levels, such as committee sizes or noise levels.

Composite rules take the base rule's color. The uncompleted rule and AV completion use solid lines with circles, CC and seq-CC use dashed lines with squares, Phragmén uses dotted lines with triangles, seq-PAV uses dash-dotted lines with diamonds, and random completion uses loosely dotted lines with crosses. DIV has its own marker. Use `THEORY_STYLE` and a descriptive legend label for each theoretical bound. Text is near-black, tick labels are gray, and the light grid sits behind the data. The shared style uses a 9 pt sans-serif font, frameless legends, constrained layout, and embedded TrueType PDF fonts.
