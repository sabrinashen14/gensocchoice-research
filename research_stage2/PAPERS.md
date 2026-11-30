# Reading list and implementation coverage

This map covers the nine requested works. Accessible revisions were consulted;
publication years below identify the requested works, not the upload dates of
all arXiv versions. The original proceedings and later revisions can differ.
The map targets representation definitions, relationships, and experiment design;
it does not claim to audit every theorem or reproduce the papers' datasets.

| # | Requested paper / publication reference | Consulted text and relevant location | Result in this increment |
| --- | --- | --- | --- |
| 1 | *Justified Representation in Approval-Based Committee Voting* (2015), DOI 10.1609/aaai.v29i1.9324 | [Extended text, arXiv v4](https://arxiv.org/html/1407.8269v4), sections 3 and 5 | Retains JR/EJR; tests exact PAV's representation guarantee. |
| 2 | *Proportional Justified Representation* (2017), DOI 10.1609/aaai.v31i1.10611 | [Paper record and available versions](https://arxiv.org/abs/1611.09928) | Retains PJR, compares collective and individual representation. |
| 3 | *Proportional Participatory Budgeting with Additive Utilities* (2021), arXiv:2008.13276 | [v2](https://arxiv.org/html/2008.13276v2), Definitions 4 and 11 | Approval FJR, plus PB EJR/FJR for integer-scaled additive utilities and unequal project costs. |
| 4 | *Robust and Verifiable Proportionality Axioms for Multiwinner Voting* (2023), DOI 10.1145/3580507.3597785 | [arXiv v1](https://arxiv.org/html/2302.01989v1), sections 3.1–3.3 and 4 | PJR+/EJR+ checks; GJCR; strict-ranking rank-PJR+ helper. |
| 5 | *The Price of Justified Representation* (2024), DOI 10.1145/3676953 | [Published article](https://pure.tue.nl/ws/portalfiles/portal/354222551/3676953.pdf), welfare and coverage price definitions | Exact instance-wise welfare/coverage frontiers. This is an objective comparison, not a new axiom. |
| 6 | *Full Proportional Justified Representation* (2025), DOI 10.5555/3709347.3743627 | [arXiv v1](https://arxiv.org/html/2501.12015v1), Definitions 2.2/3.1, Example 3.4, Appendix A | FPJR checker, weak-cohesion witnesses, PAV counterexample regression. |
| 7 | *Generative Social Choice* (2024), DOI 10.1145/3670865.3673547 | [Revised v3, 2025](https://arxiv.org/html/2309.01291v3), Definition 1, Footnote 6, Appendix A | Exact finite-universe BJR using the explicitly stated set variant. Multiset statement generation is not implemented. |
| 8 | *Generative Social Choice: The Next Generation* (2025), arXiv:2505.22939 | [v1](https://arxiv.org/html/2505.22939v1), Definition 2.1 | Exact finite costBJR and relaxed (b,d)-costBJR; assignment audit/export. Existing PROSE retained; no fresh inference. |
| 9 | *Algorithmic Approaches to Opinion Selection for Online Deliberation: A Comparative Study* (2026), arXiv:2602.15439 | [v1 PDF](https://arxiv.org/pdf/2602.15439v1), Definitions 3.2–3.4, Algorithms 1/2 | Deterministic implementation of the approximation, literal-definition checks, and Hamming diversity metrics. The formal condition is distinguished from heuristic success. |

## Additional notions occurring in the readings

| Notion | Role in the comparison | Current scope |
| --- | --- | --- |
| Core / approximate core | Coalitions compare their current utilities against an affordable alternative; stronger than the corresponding FJR requirement | Reviewed as a relationship/context notion; no general core solver. |
| Perfect representation (PR/PER), fractional perfect representation | Balanced representation / compatibility motivation for PJR and FPJR | Reviewed; no dedicated PR/FPR checker or optimization rule. |
| Priceability, stable priceability | Supporting payments/budget certificates; links to MES and Phragmén | Reviewed; no LP certificate solver. Priceability and the welfare *price* are different concepts. |
| PSC, generalized PSC, IPSC, rank-PJR+, rank-EJR+ | Representation for ranked/weak preferences; approval IPSC corresponds to PJR+ | Strict rank-PJR+ helper implemented and tested. Full weak-ranking models and ordinal experiments remain open. Rank-EJR+ is not always satisfiable. |
| PB EJR up to one project, exhaustiveness | Important qualifications of PB guarantees and budget completion | Discussed as variants; no dedicated up-to-one or exhaustiveness comparison. Exact PB EJR/FJR is implemented. |
| Unanimity, committee monotonicity, proportionality degree | Secondary rule properties / strength measures | Context only; not presented as implemented checks. |
| Query approximation parameters | Bounds on estimated utility, support, and cost search | (b,d)-costBJR audit implemented; no new approximate-oracle or LLM error calibration experiment. |
| Coverage, redundancy, group utility disparities | Empirical objectives, not interchangeable proportionality axioms | Voter coverage, approval-vector diversity and opinion-space distance measured. Full demographic/embedding benchmark not rerun. |

A reasonable next expansion is MES and Phragmén rules, then priceability
certificates and weak rankings. These are future tasks, not hidden guarantees of
the present code. Formal implication statements must always retain the setting,
quota, and set-versus-multiset assumptions of their source.
