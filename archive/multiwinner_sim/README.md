# Multiwinner voting simulation

Run from the extracted project root using Python 3.10 or later. The module uses
the Python standard library.

```bash
python -m unittest multiwinner_sim.test_core -v
python -m multiwinner_sim.run --repetitions 50 --output multiwinner_sim/new_results
```

Use a fresh output directory for each run. A pre-existing output directory raises
an error so results from different runs cannot be mixed. The completed run supplied
here is in `multiwinner_sim/results`. Its manifest records seeds, parameters,
source hashes and output hashes.

## Implemented behavior

- Each voter is represented by an approval set over integer candidate IDs.
- Approval voting (AV) selects the k candidates with the most approvals.
- Sequential PAV repeatedly selects the candidate with greatest marginal harmonic
  score. A voter with t approved winners contributes 1/(t+1) to the next approved
  candidate.
- Exact PAV enumerates all size-k committees and maximizes the sum of each voter's
  harmonic score H(t). Fraction arithmetic avoids floating-point tie errors.
- Ties favor the lower candidate ID. Exact PAV uses lexicographic committee order.
- Individual utility is the number of approved winners. Outputs include its mean,
  minimum and total, and the fraction of voters with at least one approved winner.
- JR, PJR and EJR checks return an explicit violating voter coalition when one
  exists. Voter IDs and candidate IDs start at zero.

For level ell, a cohesive group has at least ell*n/k voters and at least ell
common approved candidates. PJR requires at least ell elected candidates in the
group's approval union. EJR requires at least one group member with at least ell
approved winners. JR is the level-one requirement. The checker uses exact integer
quota comparisons via ceilings.

The checker enumerates common candidate subsets. EJR looks for enough supporters
who individually elect fewer than ell candidates. PJR additionally enumerates
possible approval unions of ell-1 committee members. Any smaller union can be
extended to such a subset, which makes this search complete. Regression tests
compare against an independent implementation that enumerates all voter coalitions.

## Experimental scope

Four preference families each have 50 seeds. Each generated profile is used at
k=3 and k=4, giving 200 distinct profiles and 400 election configurations. Each
election has 24 voters and eight candidates, and every rule receives the same
ballots within a configuration.

- Independent approvals use one probability per profile from 0.2, 0.35, 0.5, 0.65.
- Party-list profiles assign voters to three disjoint candidate blocs with
  probabilities 0.6, 0.3, 0.1. Candidate c belongs to bloc c modulo 3.
- Noisy blocs flip each approval independently with probability 0.08.
- Spatial profiles place candidates evenly on [0,1], place voters uniformly,
  and approve candidates within distance 0.22.

Empty ballots are permitted and retained. Candidate labels and deterministic ties
can influence the selected committee. These parameters are initial modeling
choices and define the scope of the reported results.

Exact PAV and axiom verification use exhaustive searches intended for small
elections. PAV stops above 100,000 possible committees. Axiom checking stops above
1,000,000 candidate-subset/committee-subset pairs. Growing the candidate set or
committee size requires more scalable algorithms.

Voters act as static agents with heterogeneous preferences. The voting rule
aggregates their ballots into a collective decision. Future simulations can add
changing preferences, communication or strategic behavior.

## Saved evidence

- `results/summary.csv` provides results per family, seat count and rule.
- `results/trials.csv` has one row per evaluated committee.
- `results/elections.json` contains all ballots, outcomes, individual utilities
  and axiom witnesses.
- `results/demonstration.json` contains the 12-voter majority/minority example.
- `verification/test_results.txt` records the seven passing tests.
- `verification/checks.json` records the fresh consistency checks.
- `TA_UPDATE.md` summarizes findings and the next increment.

The current sample has no sequential-PAV axiom failures. Its sample performance
does not establish a general guarantee. Exact PAV's EJR guarantee is established
in the cited literature. The simulator's empirical checks provide an implementation
cross-check on these finite instances. Fresh GPT-OSS-20B inference remains pending.

Sources used for axiom definitions and PAV scoring

- Aziz et al., Justified Representation in Approval-Based Committee Voting,
  https://arxiv.org/pdf/1407.8269
- Sanchez-Fernandez et al., Proportional Justified Representation,
  https://arxiv.org/pdf/1611.09928
