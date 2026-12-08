# A simulation platform for tradeoffs in approval-based multiwinner voting

This repository is accompanied with the survey *Excellence, Proportionality, and Diversity in Approval-Based Multiwinner Voting: A Survey of Interactions and Tradeoffs*. The survey collects worst case price on how much one goal of a committee election costs in terms of another. You can use this tool to compute these exact tradeoffs on concrete instances, including the worst-case constructions from the survey, randomly generated elections, and real participatory budgeting datasets.

<p align="center">
  <a href="#project-description">Project description</a> ·
  <a href="#interesting-findings">Interesting findings</a> ·
  <a href="#replicating-the-results">Replicating the results</a>
</p>

## Project description

### The question

In an approval-based committee election, each of $n$ voters approves a subset of the $m$ candidates, and a committee $W$ of $k$ candidates is elected. Following the survey, the platform considers three goals: excellence, diversity and proportionality. Some of them are formalized as objectives to be maximized, and the others as constraints that a committee either satisfies or violates.

| Goal | Formalization | Kind |
| --- | --- | --- |
| Excellence | Social welfare `sw`: the total number of approvals received by the committee members | Objective |
| Diversity of voters' opinions | Coverage `cov`: the number of voters who approve at least one committee member | Objective |
| Diversity of candidates' attributes | `DIV`: lower and upper quotas on the number of committee members from each class of candidates | Constraint |
| Proportionality for endogenous groups (voters with similar ballots) | The justified representation axioms JR, PJR, EJR, PJR+, EJR+, FPJR and FJR | Constraint |
| Proportionality for exogenous groups (voters who share an attribute, such as a district) | `EXO`: every group obtains at least the utility it could secure by filling its proportional share of the seats on its own | Constraint |

`DIV_t` and `EXO_t` refer to a single attribute $t$, and `DIV_T` and `EXO_T` to all attributes at once. JR and EJR were introduced by Aziz et al. [[1]](#ref-aziz2017), PJR by Sánchez-Fernández et al. [[13]](#ref-sanchez2017), EJR+ and PJR+ by Brill and Peters [[3]](#ref-brill2023), FPJR by Kalayci et al. [[9]](#ref-kalayci2025), and FJR by Peters et al. [[11]](#ref-peters2021). Quotas on candidate attributes follow Bredereck et al. [[2]](#ref-bredereck2018) and Celis et al. [[5]](#ref-celis2018), and the guarantee for exogenous groups builds on Hershkowitz et al. [[8]](#ref-hershkowitz2021) and Relia [[12]](#ref-relia2022).

Following the same definition from the survey, for an election $I$, an objective $G$ and a constraint $X$, price of $X$ is defined as: 

$$
P_G(I, X) = \frac{\max \lbrace G(W) : \lvert W \rvert = k \rbrace}{\max \lbrace G(W) : \lvert W \rvert = k \text{ and } W \text{ satisfies } X \rbrace}.
$$

A price of 1 means that $X$ costs nothing in this election, and the price is infinite when no committee satisfies $X$. For social welfare we usually report the **welfare loss** $1 - 1/P_{\mathit{sw}}(I, X)$, the fraction of the optimal social welfare that is given up when $X$ is imposed.

The bounds in the survey are worst-case statements. For example, the price of JR for social welfare is at most $k/(2\sqrt{k}-1)$ for every $k$ [[4]](#ref-brill2024), which corresponds to a welfare loss of 30.6% for $k = 5$ and of 46.8% for $k = 10$. In real-world elections, however, voters' preferences are often more cohesive, so the actual loss may be much smaller. To see how much difference that makes, the tool computes the exact price for any given election.

### What the platform contains

The library in [`method/`](method/) has four parts.

- **Objectives.** Social welfare, coverage, and the Thiele scores, of which both are special cases. [`method/objectives/`](method/objectives/)
- **Checkers.** Seven JR variant axioms, `EXO_t`, `EXO_T`, `DIV_t` and `DIV_T`. A checker returns a verdict and, when the constraint is violated, a witness, for example a group of voters whose claim is not met.  [`method/axioms/`](method/axioms/)
- **Rules.** Approval Voting (AV), the Chamberlin–Courant rule (CC) [[6]](#ref-chamberlin1983), Proportional Approval Voting (PAV), the sequential variants of CC and PAV, and sequential Phragmén. The two-stage rules analyzed by Elkind et al. [[7]](#ref-elkind2024) and by Brill and Peters [[4]](#ref-brill2024): the first stage is GreedyCC, the Greedy Justified Candidate Rule (GJCR) or the Method of Equal Shares (MES), and the second stage fills the remaining seats by AV or by CC. The Greedy Cohesive Rule, which satisfies FJR [[11]](#ref-peters2021). For attributes, the survey's two-stage algorithm for `EXO_t`, and AV and sequential CC under quotas. [`method/rules/`](method/rules/)
- **Exact optimization.** Given an election, an objective and any set of constraints, the platform finds a best committee of size $k$ among those that satisfy the constraints. [`method/optimize/`](method/optimize/)

### Elections

Elections come from three sources.

1. **Constructions.** The worst-case elections of the survey, generated for any $k$.
2. **Random models.**
   - *Base.* Every voter approves every candidate independently with probability $p$.
   - *Euclidean* [[7]](#ref-elkind2024). Voters and candidates are uniformly random points of the unit interval or the unit square, and a voter approves the candidates within distance $r$.
   - *Party lists with noise.* The candidates are divided evenly among three parties. Every voter is assigned to a party at random, with equal probabilities (*equal blocs*) or with probabilities 50%, 30% and 20% (*50/30/20 blocs*), and approves exactly the candidates of that party. Then each approval entry of the voter is flipped independently with probability $\varepsilon$, the *flip probability*. For $\varepsilon = 0$ the voters of a party form a cohesive group, and a larger $\varepsilon$ makes the groups less cohesive.
   - *Attribute model.* Voters and candidates are divided into three groups. To capture whether voters prefer candidates who share their attributes, we use a homophily parameter $h$ between $0$ and $1$, which sets the approval probability to $0.2(1+2h)$ for candidates in the voter's own group and to $0.2(1-h)$ for the others. For $h = 0$, the attribute is unrelated to the ballots, and for $h = 1$, voters approve only candidates from their own group.
3. **Real elections.** Ten participatory budgeting elections from Warsaw (editions 2017 to 2022) taken from [Pabulib](https://pabulib.org), with 11 to 90 projects and 606 to 5,544 voters, who cast approval ballots. We treat the projects as candidates, ignore costs, and vary $k$ between 2 and $m - 2$. The files record voter attributes (sex, age group and, in six elections, neighborhood) and project categories, which we use as candidate attributes. The [dataset guide](dataset/README.md) describes the ten elections and the loader.

### Quick start

Four voters approve candidates 0, 1 and 2, two voters approve only candidate 3, and there are three seats. Run the example from the repository root.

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

This prints `(0, 1, 2) False 1.2 (0, 1, 3)`. AV elects candidates 0, 1 and 2 with 12 approvals and leaves the other two voters without a representative. This violates JR, because two of six voters are entitled to one of three seats. The best committee that satisfies JR is `(0, 1, 3)` with 10 approvals, so the price of JR is 12/10 = 1.2 and the welfare loss is 16.7%.

### Repository layout

| Path | Contents |
| --- | --- |
| [`method/`](method/) | The library: election data model, objectives, checkers, rules, optimizers, and the `solve` interface |
| [`synthetic_exp/`](synthetic_exp/) | Election generators and the experiments `e01` to `e12`, with their results and figures |
| [`dataset/`](dataset/) | Pabulib loader, the ten Warsaw elections, and the experiments `r1` to `r5`, with their results and figures |
| [`docs/`](docs/) | Generated registry tables, the library reference, and the two figures shown below |
| [`scripts/`](scripts/) | Scripts to generate table and figures |
| [`tests/`](tests/) | Unit and integration tests |
| [`archive/`](archive/) | The frozen previous repository study (Mainly Generative Social Choice code and earlier simulations), with its own [run guide](archive/RUN_GUIDE.md) |



## Interesting findings

### Replicated Results

#### 1. Bounds

On each construction the computed price equals the closed form as a fraction.

| Construction | Price of | Closed form | Checked |
| --- | --- | --- | --- |
| Lackner and Skowron [[10]](#ref-lackner2020): $\sqrt{k}$ voters approve the same $k$ candidates, and every other voter approves a candidate of their own | JR and EJR+ for social welfare | $k/(2\sqrt{k}-1)$ | $k = 4, 9, \ldots, 64$ |
| Elkind et al. [[7]](#ref-elkind2024): half of the voters approve the same $k/2$ candidates, and every other voter approves a candidate of their own | EJR+ for coverage (the price of JR is 1) | $(4k-2)/(3k)$ | Eleven even values of $k$ up to 30 |
| The survey's construction for one voter attribute: $k$ groups of $r$ voters, one group approves the same $k$ candidates, and every other voter approves a candidate of their own | `EXO_t` for social welfare | $kr/(r+k-1)$ | $k = 2, 3, 4, 6$ and $r \le 32$ |

On the first construction we also ran sequential CC, sequential PAV, sequential Phragmén, and all two-stage rules based on GreedyCC, GJCR and MES. Each returns a committee that satisfies EJR+ and whose social welfare equals the constrained optimum, for every $k$, so none of these rules loses more than the axiom requires. On the third construction the two-stage algorithm for `EXO_t` returns an optimal committee among those satisfying `EXO_t`.

To replicate the theory support from theory, we recorded 44 guarantees of the form "rule $R$ always satisfies axiom $X$" from the literature, for example that PAV satisfies EJR [[1]](#ref-aziz2017) and EJR+ [[3]](#ref-brill2023), that GJCR satisfies EJR+ [[3]](#ref-brill2023), that MES satisfies FPJR [[9]](#ref-kalayci2025), and that the Greedy Cohesive Rule satisfies FJR [[11]](#ref-peters2021). We ran all rules on 1,250 random elections with 30 voters and $k = 4$, checked all seven JR axioms, and none of the 44 guarantees was violated. In every election we generated or loaded, synthetic or real, the price of JR for coverage is 1, as the theory requires [[1]](#ref-aziz2017), [[7]](#ref-elkind2024).

#### 2. Experiments

Elkind et al. [[7]](#ref-elkind2024) report how much social welfare JR costs in elections with $n = m = 100$ and $k = 10$. With the same parameters, 30 elections per model and exact optimization by integer programming, we obtain the following mean welfare losses. Requiring EJR+ instead of JR gives the same three values.

| Model | Elkind et al. [[7]](#ref-elkind2024) | Our platform |
| --- | --- | --- |
| Euclidean, one dimension ($r = 0.054$) | Roughly 4% | 3.4% |
| Euclidean, two dimensions ($r = 0.195$) | Roughly 1.5% | 2.0% |
| Impartial culture ($p = 0.1$) | Nothing | 0 |

Brill and Peters [[4]](#ref-brill2024) show that completing an affordable set by CC covers at least 3/4 of the maximum coverage. In 1,260 completions of first stages computed by GreedyCC, GJCR and MES (420 elections with $n = 100$, $m = 16$, $k = 6$), the completed committee always covered at least 91.8% of the maximum.

*Experiments: `e02` and `e05`.*

### Worst case versus Real-world elections

#### 3. In random elections, endogenous proportionality costs far less social welfare than the bound allows

![Mean welfare loss under JR by committee size and by flip probability, compared with the worst-case bound](docs/figures/fig_welfare_loss.png)

**Figure 1.** Mean welfare loss $1 - 1/P_{\mathit{sw}}(I, \text{JR})$ with 95% confidence intervals. (a) By committee size, for five random models ($n = 40$, $m = 12$, 100 elections per point; the party-list models use flip probability 0.10 for equal blocs and 0.02 for 50/30/20 blocs). (b) By flip probability for party lists ($n = 60$, $m = 14$, $k = 5$, 100 elections per point). The dashed line is the loss $1 - (2\sqrt{k}-1)/k$ that corresponds to the upper bound $k/(2\sqrt{k}-1)$ on the price.

For Figure 1(a) we generated 100 elections per model and committee size with $n = 40$, $m = 12$ and $k$ from 3 to 6, and computed all prices exactly. The bound allows a welfare loss between 17.9% ($k = 3$) and 35.0% ($k = 6$). The mean loss under JR is exactly 0 under impartial culture ($p = 0.25$), at most 1.1% in the Euclidean models ($r = 0.12$ in one dimension and $r = 0.30$ in two), at most 0.21% for party lists with equal blocs, and between 0.8% and 5.4% for party lists with 50/30/20 blocs. The largest loss in any single election is 18.4%. Under EJR+ the mean losses differ from those under JR by at most 0.04 percentage points.

The peak at $k = 4$ for the 50/30/20 blocs has a simple reason. With $m = 12$ each party has four candidates, so for $k = 4$ the AV committee typically consists of the four candidates of the largest party, while the second party, with about 30% of the voters, exceeds the $n/k = 10$ voters needed for a seat. For $k = 5$ and $k = 6$ the AV committee already contains candidates of a second party, and the loss is smaller.

The losses remain small in larger elections ($n = m = 100$, $k = 10$, 30 elections per model), where the bound allows 46.8%. The mean loss is 0 under impartial culture, 3.4% and 2.0% in the Euclidean models, and, for party lists with 50/30/20 blocs and flip probability 0.02, 5.1% under JR and 7.1% under EJR+.

*Experiment: `e02`.*

#### 4. The price is achieved only when large groups of voters agree on many candidates

In the lower-bound construction, a group of voters approves the same $k$ candidates while every other voter forms a cohesive group on their own. Among our random models, party lists come closest to this structure, because the voters of a party approve the same candidates. Figure 1(b) shows how their welfare loss under JR depends on the flip probability for $n = 60$, $m = 14$ and $k = 5$, where the bound allows 30.6%. The table gives the mean loss at five of the flip probabilities.

| Flip probability | 0 | 0.05 | 0.10 | 0.15 | 0.20 |
| --- | --- | --- | --- | --- | --- |
| 50/30/20 blocs | 13.2% | 3.7% | 1.1% | Below 0.1% | 0 |
| Equal blocs | 8.4% | 1.8% | 0.2% | 0 | 0 |

With 50/30/20 blocs and no noise, the worst election loses 26.7%. The share of these elections in which JR costs any social welfare falls from 98% without noise to 33% at a flip probability of 0.10 and to 0 at 0.20. Hence the welfare price of endogenous proportionality is paid only when large groups of voters agree on many candidates, and a small amount of disagreement removes it.

*Experiment: `e02`.*

#### 5. In ten real elections, endogenous proportionality is almost free

In the Warsaw elections we considered 89 pairs of an election and a committee size. The AV committee satisfies EJR+ in 83 of them, so the price for social welfare equals 1 there. We computed 640 exact prices: JR and EJR+ for all 89 pairs, and PJR and EJR for the 71 pairs from the seven elections with at most 22 projects, each for social welfare and for coverage. Of these, 621 equal 1.

The largest welfare loss is 1.09%. In each of the six pairs in which the AV committee violates EJR+, an optimal EJR+ committee differs from it in a single seat. The price for coverage exceeds 1 only for EJR+ and only in three pairs, each time by a single voter.

*Experiment: `r4`.*

#### 6. Social welfare and coverage conflict far less than the worst case suggests

In the worst case, AV attains only a $1/k$ fraction of the maximum coverage and CC only a $1/k$ fraction of the maximum social welfare [[10]](#ref-lackner2020), which is 20% for $k = 5$. We generated 100 elections with $n = 60$, $m = 14$, $k = 5$ for each of four models: impartial culture with $p = 0.2$, the two-dimensional Euclidean model with $r = 0.3$, party lists with four equal blocs and $\varepsilon = 0.1$, and party lists with 50/30/20 blocs and $\varepsilon = 0.02$. On average, AV covers between 58% and 93% of the maximum coverage, with the lowest value for the 50/30/20 blocs, and CC keeps between 80% and 92% of the maximum social welfare.

PAV and sequential Phragmén keep on average at least 85% of the maximum social welfare and at least 92% of the maximum coverage in every model. This agrees with the experiments of Lackner and Skowron [[10]](#ref-lackner2020), in which these two rules achieve high average values of both objectives.

The table shows the Warsaw elections with $k$ equal to half the number of projects, averaged over the ten elections.

| Rule | Voters covered | Social welfare relative to AV |
| --- | --- | --- |
| AV | 90.7% | 100% |
| Sequential CC | 96.6% | 89.3% |
| Sequential PAV | 94.6% | 98.2% |

*Experiments: `e03` and `r3`.*

#### 7. For predefined voter groups, the cost comes from homophily and unequal group sizes

![Mean welfare loss under EXO, JR, EJR+, and EXO together with EJR+ by homophily, for equal and unequal voter groups](docs/figures/fig_exo_vs_endo.png)

**Figure 2.** Mean welfare loss under `EXO_t`, JR, EJR+, and `EXO_t` together with EJR+, as a function of the homophily $h$, (a) for three voter groups of equal size and (b) for voter groups of sizes 60, 40 and 20. Parameters: $n = 120$, $m = 15$, $k = 6$, 60 profiles per point, 95% confidence intervals. The curves for `EXO_t` and for `EXO_t` with EJR+ coincide.

Figure 2 uses the attribute model with three candidate groups of five candidates. For low homophily ($h \le 0.4$) the mean welfare loss under `EXO_t` is below 0.05%, and the AV committee satisfies `EXO_t` in at least 56 of 60 profiles. For $h = 1$ the mean loss is 0.9% with equal groups and 12.5% with unequal groups (15.6% in the worst profile).

With unequal groups and $h \ge 0.8$, AV and the two-stage rules GreedyCC, GJCR and MES completed by AV do not satisfy `EXO_t` in a single profile, while JR and EJR+ cost no social welfare in the same profiles. The smallest group has exactly $n/k$ voters, who almost never all approve a common candidate, so the group is not cohesive and JR does not require a seat for it, whereas `EXO_t` does. In contrast to the endogenous case, the cost comes from homophily and unequal group sizes, not from cohesion. Requiring EJR+ in addition to `EXO_t` does not increase the mean loss.

With two voter attributes, a committee satisfying `EXO_T` need not exist. We generated profiles with $n = 120$, $m = 14$, $k = 6$ in which each attribute determines the approvals for seven of the candidates as in the attribute model, and the second attribute of a voter copies the first with probability $\rho$ (0, 0.25, 0.5, 0.75 or 1) and is uniformly random otherwise. No committee satisfies `EXO_T` in 19 of the 300 profiles with $h = 1$, and one exists in all 900 profiles with $h$ equal to 0.4, 0.6 or 0.8.

In the Warsaw elections with $k$ equal to half the number of projects, the AV committee satisfies `EXO_t` for sex, for age group, and for neighborhood in every election, so all 36 prices for social welfare that we computed, for each attribute alone and for all attributes together, equal 1.

*Experiments: `e07` and `r5`.*

#### 8. For candidate quotas, what the quotas are proportional to matters more than whether quotas are imposed

In the worst case the price of `DIV_t` is infinite, and `DIV_t` can be incompatible with JR. In the simulations we set proportional quotas: a class with target $a$ receives the lower quota $\lfloor a \rfloor$ and the upper quota $\lceil a \rceil$, where $a$ is $k$ times the class's share of the candidates, of the approvals, or of the voters. In every random profile we generated, a committee satisfying both `DIV_t` and EJR+ exists. The table gives the mean welfare loss for party lists with 50/30/20 blocs and flip probability 0.05 ($n = 120$, $m = 15$, $k = 6$, the parties as candidate classes, 300 profiles).

| Constraint | Mean welfare loss |
| --- | --- |
| `DIV_t`, targets follow the shares of candidates | 22.4% |
| `DIV_t`, targets follow the shares of approvals | 10.8% |
| `DIV_t`, targets follow the shares of voters | 9.1% |
| EJR+ alone | 1.0% |

In the Warsaw elections, with project categories as classes and $k$ equal to half the number of projects, the mean loss is 2.2% for targets based on the shares of projects (at most 6.8%) and 0.25% for targets based on the shares of approvals, and a feasible committee always exists. The small losses on real data are in line with the simulations of Celis et al. [[5]](#ref-celis2018), which suggest that fairness constraints need not reduce the score by much.

*Experiments: `e08` and `r5`.*

#### 10. A rule that guarantees an axiom can lose more than the axiom requires

For party lists with 50/30/20 blocs and flip probabilities 0.05 and 0.15 ($n = 100$, $m = 16$, $k = 6$, 120 elections), the price of EJR+ accounts for a mean welfare loss of 2.3%, but GJCR completed by AV loses 4.4% and MES completed by AV loses 7.9%. Completing by AV is the best possible completion for social welfare, so the gap arises in the first stage, which fixes seats that an optimal EJR+ committee would not use: MES fills 78% of the seats in its first stage and GJCR 62%. The order of the two rules is the same as the order of their worst-case guarantees, $2/\sqrt{k} - 1/k$ for GJCR and $2/\sqrt{k} - 2/k$ for MES [[4]](#ref-brill2024).

The same effect appears for the two-stage algorithm for `EXO_t`, whose first stage fixes the best candidates of every group. The algorithm is optimal when $h = 1$, but in the setting of Figure 2 with unequal groups and $h = 0.4$, where `EXO_t` itself costs 0.04% of the social welfare on average, the algorithm loses 6.1%. A rule that is optimal in the worst case need not be close to the constrained optimum in a typical election.

*Experiments: `e05` and `e07`.*

#### 11. JR excludes almost no committee, whereas EJR+ excludes almost all of them

For Praga-Północ 2022 (90 projects, 2,614 voters) and $k = 45$, we drew 1,000 committees uniformly at random: 999 satisfy JR and 9 satisfy EJR+.

*Experiment: `r1`.*



### References

1. <a id="ref-aziz2017"></a>H. Aziz, M. Brill, V. Conitzer, E. Elkind, R. Freeman and T. Walsh. Justified representation in approval-based committee voting. *Social Choice and Welfare* 48(2):461–485, 2017. [doi:10.1007/s00355-016-1019-3](https://doi.org/10.1007/s00355-016-1019-3)
2. <a id="ref-bredereck2018"></a>R. Bredereck, P. Faliszewski, A. Igarashi, M. Lackner and P. Skowron. Multiwinner elections with diversity constraints. *Proceedings of the AAAI Conference on Artificial Intelligence* 32(1), 2018. [doi:10.1609/aaai.v32i1.11457](https://doi.org/10.1609/aaai.v32i1.11457)
3. <a id="ref-brill2023"></a>M. Brill and J. Peters. Robust and verifiable proportionality axioms for multiwinner voting. *Proceedings of the 24th ACM Conference on Economics and Computation (EC '23)*, page 301, 2023. [doi:10.1145/3580507.3597785](https://doi.org/10.1145/3580507.3597785)
4. <a id="ref-brill2024"></a>M. Brill and J. Peters. Completing priceable committees: utilitarian and representation guarantees for proportional multiwinner voting. *Proceedings of the AAAI Conference on Artificial Intelligence* 38(9):9528–9536, 2024. [doi:10.1609/aaai.v38i9.28808](https://doi.org/10.1609/aaai.v38i9.28808)
5. <a id="ref-celis2018"></a>L. E. Celis, L. Huang and N. K. Vishnoi. Multiwinner voting with fairness constraints. *Proceedings of the Twenty-Seventh International Joint Conference on Artificial Intelligence (IJCAI)*, pages 144–151, 2018. [doi:10.24963/ijcai.2018/20](https://doi.org/10.24963/ijcai.2018/20)
6. <a id="ref-chamberlin1983"></a>J. R. Chamberlin and P. N. Courant. Representative deliberations and representative decisions: proportional representation and the Borda rule. *The American Political Science Review* 77(3):718–733, 1983. [doi:10.2307/1957270](https://doi.org/10.2307/1957270)
7. <a id="ref-elkind2024"></a>E. Elkind, P. Faliszewski, A. Igarashi, P. Manurangsi, U. Schmidt-Kraepelin and W. Suksompong. The price of justified representation. *ACM Transactions on Economics and Computation* 12(3), article 11, 2024. [doi:10.1145/3676953](https://doi.org/10.1145/3676953)
8. <a id="ref-hershkowitz2021"></a>D. E. Hershkowitz, A. Kahng, D. Peters and A. D. Procaccia. District-fair participatory budgeting. *Proceedings of the AAAI Conference on Artificial Intelligence* 35(6):5464–5471, 2021. [doi:10.1609/aaai.v35i6.16688](https://doi.org/10.1609/aaai.v35i6.16688)
9. <a id="ref-kalayci2025"></a>Y. H. Kalayci, J. Liu and D. Kempe. Full proportional justified representation. *Proceedings of the 24th International Conference on Autonomous Agents and Multiagent Systems (AAMAS '25)*, pages 1070–1078, 2025. [arXiv:2501.12015](https://arxiv.org/abs/2501.12015)
10. <a id="ref-lackner2020"></a>M. Lackner and P. Skowron. Utilitarian welfare and representation guarantees of approval-based multiwinner rules. *Artificial Intelligence* 288:103366, 2020. [doi:10.1016/j.artint.2020.103366](https://doi.org/10.1016/j.artint.2020.103366)
11. <a id="ref-peters2021"></a>D. Peters, G. Pierczyński and P. Skowron. Proportional participatory budgeting with additive utilities. *Advances in Neural Information Processing Systems* 34:12726–12737, 2021. [NeurIPS proceedings](https://proceedings.neurips.cc/paper/2021/hash/69f8ea31de0c00502b2ae571fbab1f95-Abstract.html)
12. <a id="ref-relia2022"></a>K. Relia. DiRe committee: diversity and representation constraints in multiwinner elections. *Proceedings of the Thirty-First International Joint Conference on Artificial Intelligence (IJCAI)*, pages 5143–5149, 2022. [doi:10.24963/ijcai.2022/714](https://doi.org/10.24963/ijcai.2022/714)
13. <a id="ref-sanchez2017"></a>L. Sánchez-Fernández, E. Elkind, M. Lackner, N. Fernández, J. Fisteus, P. Basanta Val and P. Skowron. Proportional justified representation. *Proceedings of the AAAI Conference on Artificial Intelligence* 31(1), 2017. [doi:10.1609/aaai.v31i1.10611](https://doi.org/10.1609/aaai.v31i1.10611)

## Replicating the results

Once the dependencies are installed, everything runs offline from the repository root. The committed tables and figures were produced by the `paper` presets described below.

### 1. Set up the environment

Use Python 3.11. The dependencies are NumPy, SciPy (whose HiGHS solver handles the integer programs), Matplotlib and pandas, listed in [requirements.txt](requirements.txt).

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export MPLBACKEND=Agg MPLCONFIGDIR=.cache/mpl
```

### 2. Run the tests

```sh
python -m unittest discover -s tests -t .
```

### 3. Re-run an experiment

Every experiment is a module with two presets. `quick` is a small version that finishes in seconds, and `paper` is the design behind the committed results.

```sh
# A small version of e02
python -m synthetic_exp.experiments.e02_average_price --preset quick

# The committed design of e02 (--force replaces the committed run in place)
python -m synthetic_exp.experiments.e02_average_price --preset paper --force

# A real-data experiment, written to another directory
python -m dataset.experiments.r4_real_prices --preset paper --out /tmp/r4
```

- A run writes `summary.csv`, `trials.csv` and a `manifest.json` with the parameters, seeds, package versions and source hashes to `synthetic_exp/results/<id>/<preset>/` or `dataset/results/<id>/<preset>/`.
- A finished run is not overwritten unless `--force` is given. `--out DIR` writes to another directory, `--workers N` sets the number of processes, and `--no-plot` skips the figures.
- The figures of a default `paper` run go to the `figures/` directory of the package. Other runs put them in a `figures/` directory next to their tables.
- Runs are seeded. On our machine, re-running the `paper` preset of all 17 experiments reproduced every committed table byte for byte, except for the running times that `e10` measures. With eight processes, `e04`, `e11` and `r3` took between one and three minutes each, `e02` and `r4` less than a minute, and every other experiment less than half a minute.

### 4. Figures

```sh
python scripts/make_paper_figures.py
python scripts/make_tables.py
```

The first command draws Figures 1 and 2 from the committed summaries of `e02` and `e07` into `docs/figures/`, as PDF and PNG, and takes `--out DIR` for another directory. The second regenerates the registry tables and the rule-by-axiom matrix in `docs/`, as Markdown and LaTeX, from the code registry and the summary of `e12`. 

### Experiment index

The fourth column gives the numbers of the findings above that rely on the experiment. `e10` measures the running times quoted in the project description, and `e04`, `e06`, `e09` and `r2` are not discussed on this page.

| ID | Module | Question |
| --- | --- | --- |
| e01 | [e01_worst_case](synthetic_exp/experiments/e01_worst_case.py) | Which rules attain the prices on three worst-case elections? |
| e02 | [e02_average_price](synthetic_exp/experiments/e02_average_price.py) | How much welfare or coverage does endogenous proportionality cost on average? |
| e03 | [e03_frontier](synthetic_exp/experiments/e03_frontier.py) | Which welfare–coverage tradeoffs remain attainable under JR or EJR+? |
| e04 | [e04_thiele_interpolation](synthetic_exp/experiments/e04_thiele_interpolation.py) | How do welfare, coverage and representation change from AV through PAV to CC? |
| e05 | [e05_completion](synthetic_exp/experiments/e05_completion.py) | Which completion preserves welfare or coverage, and where does the loss arise? |
| e06 | [e06_relaxation](synthetic_exp/experiments/e06_relaxation.py) | How much does tightening an endogenous representation requirement cost? |
| e07 | [e07_exo_vs_endo](synthetic_exp/experiments/e07_exo_vs_endo.py) | When do predefined voter groups receive their share, and at what cost? |
| e08 | [e08_quota_tightness](synthetic_exp/experiments/e08_quota_tightness.py) | How do quota tightness and the choice of quota basis affect outcomes? |
| e09 | [e09_noise](synthetic_exp/experiments/e09_noise.py) | How robust are rule outcomes to errors and truncation in approval ballots? |
| e10 | [e10_runtime](synthetic_exp/experiments/e10_runtime.py) | How do runtimes of rules and representation checkers scale? |
| e11 | [e11_extremal_search](synthetic_exp/experiments/e11_extremal_search.py) | How high can prices rise, and which constraints become jointly infeasible? |
| e12 | [e12_guarantee_matrix](synthetic_exp/experiments/e12_guarantee_matrix.py) | How often does each rule satisfy each endogenous axiom and how much of each optimum does it attain? |
| r1 | [r1_axiom_likelihood](dataset/experiments/r1_axiom_likelihood.py) | How often does a uniform committee satisfy JR or EJR+ in Warsaw? |
| r2 | [r2_prevalence](dataset/experiments/r2_prevalence.py) | Which projects appear in uniformly sampled committees satisfying JR or EJR+? |
| r3 | [r3_rules](dataset/experiments/r3_rules.py) | How do nine rules trade welfare, coverage and representation in Warsaw? |
| r4 | [r4_real_prices](dataset/experiments/r4_real_prices.py) | How much welfare or coverage does endogenous proportionality cost in Warsaw? |
| r5 | [r5_real_attributes](dataset/experiments/r5_real_attributes.py) | Do Warsaw voter groups and project categories receive their proportional shares? |

### Data

The ten Warsaw elections are bundled in `dataset/pabulib/selected/` and load offline, for example with `dataset.selection.load_selected("wola_2018")`. Other Pabulib files can be placed in `dataset/pabulib/raw/`, which is not tracked. The [dataset guide](dataset/README.md) gives the source of each election, its size, the attributes it records, and the conversion conventions.

### Earlier work

At the start of this project we also experimented with generative social choice. The code from that stage is kept in [`archive/`](archive/), and the [archived run guide](archive/RUN_GUIDE.md) explains how to run it.
