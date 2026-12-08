# Findings for the partner / TA

This increment reviews the main representation definitions across the nine-paper
list and adds code plus synthetic comparisons. It provides research inputs for
the final report, rather than claiming a complete replication of every paper.

## What was implemented

- JR/PJR/EJR retained; PJR+, EJR+, FJR and FPJR added with explicit violating coalitions.
- Exact PB EJR/FJR for additive integer utilities and unequal project costs.
- Finite-universe BJR, exact costBJR and relaxed (b,d)-costBJR assignment searches.
- The 2026 diversity-aware approximation and separate literal-definition checks.
- GJCR and random baselines, alongside AV, sequential PAV and exact PAV.
- A strict-ranking rank-PJR+ helper, tested separately from the approval experiment.
- An export/audit entry point for supplied statement utilities and assignments.
- Exact welfare/coverage optimization subject to each of seven approval axioms.

## Approval results

There are 160 elections: four preference families, two committee sizes, 20 seeds,
24 voters and eight candidates. Each rule receives identical ballots within an
election, giving 1,120 outcomes. The same seeds across seat counts reuse a profile;
this is a paired comparison, not 160 statistically independent populations.

| Rule | JR | PJR | EJR | PJR+ | EJR+ | FJR | FPJR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| random | 81.25% | 76.25% | 76.25% | 76.25% | 73.12% | 76.25% | 76.25% |
| av | 88.75% | 88.75% | 88.75% | 88.75% | 88.75% | 88.75% | 88.75% |
| seq_pav | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| pav | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| gjcr | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| greedy_bjr | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| diverse_bjr | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |

PAV and GJCR satisfy EJR+ by the cited theory. All other 100% entries describe
this sample only. In particular, the absence of sequential-PAV failures in this
sample does not establish a guarantee. These small random families do not
separate every pair of axioms, so targeted counterexamples are essential.

## A useful theoretical counterexample reproduced in code

FPJR paper Example 3.4 has six voters, 15 candidates and 12 seats. The first three
voters approve three common candidates and one distinct additional candidate
each. The other three voters each approve a separate three-candidate bloc.
Exact PAV selects the three common candidates and the nine other-bloc candidates.
It satisfies EJR+ but violates FPJR/FJR: the first coalition can afford the six
candidates in its union, obtaining four approvals per member, but collectively
receives only three winners. This is stored in `counterexamples.json` and tested.
A second regression shows an FJR committee violating EJR+.

## Exact price of fairness

The frontier experiment uses 80 elections (four families, 20 seeds, n=12, m=8,
k=3), enumerating all 56 committees per election. For every axiom it separately
finds the best fair welfare and the best fair coverage: 560 axiom/election
comparisons. This measures the cost of the axiom itself, rather than the behavior
of just one voting rule.

For this sample, every axiom has the same average welfare loss of **1.259%**.
JR imposes a positive welfare loss in **11/80** elections. The maximum observed fractional welfare loss across all axioms is **16.67%**.

JR's best fair coverage equals the unconstrained optimum in all 80 cases. The
other six axioms have mean coverage loss 0.9375% here. These are sample means,
not the literature's worst-case price bounds. Coverage and welfare frontiers
can use different winning committees.

## BJR and diversity results

A separate experiment uses n=6, m=5, k=2/3, the same four families and 20 seeds,
again giving 1,120 rule outcomes. Every nonrandom rule passes the original BJR
set variant in this small sample; random passes 69.375%. Diversity metrics are
approval-vector Hamming distance, not semantic sentence embeddings.

The 2026 literal BJR condition produces different rates: 43.125% for the
implemented diversity-aware algorithm and 33.125% for PAV. Literal DiverseBJR
passes for 30% and 20%, respectively. These low rates are not relabeled as
failures of the original Fish et al. BJR, which is a different definition.
The heuristic should not be described as a formally certified DiverseBJR rule.

### Interpretation issue requiring care

Definition 3.2 in arXiv:2602.15439v1 forbids a quota-sized group approving q when
none is assigned to q. Original BJR instead forbids groups whose assigned
**utilities** are below a common threshold. Consider four voters who all approve
three candidates, with two seats: original BJR passes, but the literal 2026
condition fails for every two-candidate slate, because the unselected candidate
has four approvers and nobody assigned to it. This is an explicit consequence
of the printed formula, not an inferred claim about the authors' intentions.

Definition 3.4's literal no-isolated-feasible-swap condition can also reject every
singleton slate: with two zero-approval candidates and one seat, swapping to the
other candidate is always feasible and is isolated from the empty remainder.
The paper itself does not claim existence for all instances. A partner or author
clarification would be useful before using that condition as the main benchmark.
The code preserves both readings and never silently substitutes one for the other.

## Budgeting experiment

Twenty small cardinal-utility instances (n=6, m=5, B=4), four allocation methods,
give 80 evaluated allocations. Costs are 1–3; integer utility scores are 0–5.
The welfare optimum and the best EJR/FJR allocations coincide in all 20 cases.
Density-greedy loses 4.40% welfare on average, despite passing PB EJR/FJR here.
This sample therefore does not show that stronger PB fairness always costs welfare.

The welfare optimum passes finite exact cBJR in 90% and relaxed cBJR in 95% of
cases. Additive project utility and assigned-statement representation answer
different questions. Some failures concern balanced assignment capacity when
budget is unspent. No experiment claims a global guarantee over unseen statements.

## Verification and limitations

**61 tests pass**: 22 simulator/extension tests, 19 existing pipeline/local-client
tests, 10 ingestion/selection/portable-validation tests, and 10 demographic tests.
Tests include independent coalition and assignment oracles, literature examples,
invalid inputs, output hashes, reproducibility, and overwrite protection.
All four logs are included in `verification/`; source/output hashes match.

The new code uses only the standard library. Existing PROSE tests were run using
its additional Python dependencies installed separately for verification. There
was no new GPT-OSS-20B inference, human preference collection, or experiment on
the full Polarized Issues population. Historical supplied results remain intact.
Exact search is deliberately limited to small instances; no scalability claim
is made. Timings are single runs on this environment, not controlled benchmarks.

## Recommended next increment

1. Confirm the 2026 definition interpretation before making cross-paper BJR claims.
2. Add MES/Phragmen selection and payment certificates; compare against GJCR/PAV.
3. Expand adversarial instances and the sample size to distinguish stronger axioms.
4. Export real PROSE statement utility matrices with explicit candidate-pool scope.
5. Extend weak rankings and query-error experiments if these belong in the agreed scope.
