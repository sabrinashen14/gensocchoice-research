# Definitions and relationships used in code

Sources and consulted versions are linked in [PAPERS.md](PAPERS.md). All voter and
candidate IDs in code start at zero. Threshold comparisons use integer arithmetic
or exact fractions. Search limits raise errors rather than treating unknown
results as satisfaction or violation.

## Approval committees

Let n be the voter count, C the candidate set, k the seat count, A_i voter i's
approval set, and W the size-k winning committee. Set t_i=|A_i intersect W|.
For a coalition S, let r(S)=|W intersect union_{i in S} A_i|.

An ell-cohesive S satisfies |S|*k >= ell*n and
|intersection_{i in S} A_i| >= ell. A weakly ell-cohesive S has a witness
T subset C satisfying |S|*k >= |T|*n and |A_i intersect T| >= ell for every
member. T can be larger than ell. Confusing |T| with ell incorrectly reduces
FJR/FPJR to ordinary EJR/PJR.

| Condition | Requirement for every eligible coalition |
| --- | --- |
| JR | For every 1-cohesive S, max_{i in S} t_i >= 1. |
| PJR | For every ell-cohesive S, r(S) >= ell. |
| EJR | For every ell-cohesive S, max_{i in S} t_i >= ell. |
| FPJR | For every weakly ell-cohesive S, r(S) >= ell. |
| FJR | For every weakly ell-cohesive S, max_{i in S} t_i >= ell. |
| PJR+ | No unselected c and S with c in every A_i, |S|*k >= ell*n, and r(S)<ell. |
| EJR+ | No unselected c and S with c in every A_i, |S|*k >= ell*n, and t_i<ell for every member. |

JR/PJR/EJR use the first two readings; FJR follows the approval specialization of
reading 3; the plus requirements follow reading 4; FPJR follows reading 6.

Guaranteed implications in this setting:

```mermaid
flowchart TD
    FJR --> EJR
    FJR --> FPJR
    FPJR --> PJR
    EJR --> PJR
    PJR --> JR
    EJRplus["EJR+"] --> EJR
    EJRplus --> PJRplus["PJR+"]
    PJRplus --> PJR
```

FPJR is incomparable with EJR and with PJR+; FJR and EJR+ are also incomparable.
The implications do not say one can rank every pair of axioms.

The implementation enumerates candidate witnesses and possible small winner
unions. For few voters and more candidates it can switch to coalition search.
This is exact within explicit work limits. PJR+ has a polynomial verification
algorithm in the literature, but the implementation here uses an exponential-in-k
search for transparency. EJR+ uses the direct candidate/level supporter test.

GJCR works down from ell=k, repeatedly adding an unselected candidate supported
by ell*n/k voters who each have fewer than ell approved winners. Any remaining
seats are filled by approval score. This completion preserves EJR+ at fixed k.
Exact PAV also satisfies EJR+; sequential PAV is not given that guarantee.

## Participatory budgeting: additive utilities

Let B be the budget, cost(T) the sum of project costs, and u_i(T) the sum of
project utilities. The implemented model uses nonnegative integer utilities and
positive integer costs. Integer scores can be divided by a common maximum to fit
the paper's unit interval without changing exact EJR/FJR comparisons.

For every coalition S and alternative T with cost(T)*n <= |S|*B:

- PB EJR requires max_{i in S} u_i(W) >= sum_{c in T} min_{j in S} u_j(c).
- PB FJR requires max_{i in S} u_i(W) >= min_{j in S} u_j(T).

These are the maximal common lower bounds in reading 3, Definitions 4 and 11.
FJR implies EJR. For binary utilities and unit costs they recover the approval
versions. Both are tested by exhaustive small-instance search. A welfare-optimal
fair allocation is computed by enumeration, not claimed as a scalable voting rule.

## BJR: representation by one assigned statement

The original BJR in reading 7 uses a balanced assignment omega from voters to
selected statements: each selected statement gets floor(n/k) or ceil(n/k) voters.
No quota-sized coalition may unanimously reach utility theta on an alternative
while all its members are assigned utility below theta.

We use the paper's **set variant** (Definition 1, Footnote 6): alternative
statements are outside W. This choice must be reported. The multiset version and
its all-universe deviations are not interchangeable with this variant. An
optional all-deviations switch is available for diagnostic comparisons, but it
does not implement a multiset-generation algorithm.

The checker searches for an assignment satisfying all constraints. A bad supplied
assignment alone does not establish nonexistence. In these experiments the
synthetic universe is finite and exhaustive. On generated real text, a pass can
only certify the supplied candidate pool. Assigned utility is not the additive
number of approved winners used in the committee experiments.

## CostBJR and approximation

Reading 8 weights a selected statement's balanced load by cost: floor(c*n/B) or
ceil(c*n/B). For every alternative q and integer threshold theta, fewer than
ceil(d*ceil(cost(q)*n/B)) voters may simultaneously have u_i(q)>=theta and
u_i(omega(i))<theta-b. Exact cBJR sets b=0,d=1; larger b/d relax blocking.

The cost implementation follows Definition 2.1, including selected alternatives.
An underfilled budget can make balanced assignment impossible. We report that
capacity failure explicitly. Positive utility thresholds suffice for our
nonnegative integer utilities; only observed utility values need testing.
No theorem about LLM query-error parameters is inferred from these finite checks.

## DiverseBJR: formal condition versus approximation

Reading 9 contains both a condition and a heuristic algorithm. Algorithms 1/2
use balanced per-round demands, support-maximizing selection, diversity tie breaks,
and tentative exclusion of nearby opinions only when a greedy continuation
succeeds. Our deterministic version uses lower voter/candidate IDs for unspecified
ties, one feasibility trial, normalized Hamming distances, and epsilon=0.3 in the
main comparison. Its paper example is also tested at epsilon=0.7.

The literal Definition 3.2 counts approvers of q who are not assigned **to q**.
This differs from the original BJR condition, which compares utilities of assigned
statements. Definition 3.4 additionally disallows any BJR-feasible isolated
single-opinion replacement, not merely swaps improving a diversity score.
We implement these literal conditions separately. They can be unsatisfiable;
passing a greedy continuation is not an exact certificate for either condition.
See FINDINGS.md for explicit diagnostic counterexamples. This is a reading of
v1's printed definitions, not an assertion about the authors' intended revision.

## Welfare and coverage prices

For each election and axiom X, enumerate every size-k committee. Let OPT be the
largest total approval count, and OPT_X the largest count among committees
satisfying X. Instance welfare price is OPT/OPT_X; fractional loss is
1-OPT_X/OPT. Coverage is optimized separately using the count of voters approving
at least one winner. The two optima need not be attained by the same committee.
An all-zero objective uses price 1 and loss 0.

These finite-instance calculations follow the question in reading 5. Comparing
AV's utility to a particular PAV outcome would not isolate the price of an axiom,
because that outcome need not maximize utility subject to the axiom. Sample
averages of instance prices are not theoretical worst-case prices.
