# TA check-in update

## Completed since the previous check-in

- Built an approval-based multiwinner simulator inside the project.
- Implemented approval voting, sequential PAV and exact PAV.
- Added exact JR, PJR and EJR checks with explicit voter-group witnesses for failures.
- Ran 400 election configurations using 200 distinct ballot profiles. Each profile
  was tested with committee sizes three and four. Elections had 24 voters and eight
  candidates, covering independent approvals, party lists, noisy blocs and spatial
  preferences.
- Evaluated 1,200 committees on the same ballots within each configuration.
- All seven new tests passed. These include comparing the axiom checker against
  complete voter-coalition enumeration on 600 small profile/committee combinations,
  plus examples that distinguish JR from PJR and PJR from EJR.

## Results to report

| Rule | JR passed | PJR passed | EJR passed | Mean approved winners | Voters represented |
| --- | --- | --- | --- | --- | --- |
| Approval voting | 367/400 | 367/400 | 367/400 | 1.816 | 82.5% |
| Sequential PAV | 400/400 | 400/400 | 400/400 | 1.749 | 91.6% |
| Exact PAV | 400/400 | 400/400 | 400/400 | 1.748 | 91.8% |

The values pool equally many configurations from each preference family and
committee size. Voters represented means voters with at least one approved winner.

Approval voting had the largest mean approval utility and left more voters with
zero approved winners. Its 33 failures occurred in party-list (21), noisy-bloc (3)
and spatial (9) configurations. Sequential and exact PAV passed all three axioms
throughout this sample. Broader instances are needed to probe sequential PAV's
limitations.

## Example to walk through with the TA

- Eight voters approve candidates A, B, C. Four voters approve D, E, F.
- With three seats, a group of four voters reaches the JR quota of 12/3=4.
- Approval voting selects A, B, C. The four minority voters have zero approved
  winners, producing a JR violation. Mean utility is 2.00, and 8/12 voters are
  represented.
- Both PAV variants select A, B, D under the implemented tie rule. The majority
  gets two approved winners and the minority gets one. All 12 voters are
  represented, mean utility is 1.67, and the committee passes JR, PJR and EJR.
- The trade-off is visible in both outputs and the recorded voter-group witness.

## Next steps

- Discuss the initial parameter choices with the TA, particularly voter counts,
  preference distributions and which voting rules to prioritize.
- Extend the experiments to larger committee sizes and more demanding structured
  profiles, and inspect when sequential PAV differs from exact PAV.
- Add ranking or numerical-utility preferences after agreeing on their voting rules
  and appropriate representation criteria.
- Connect the finite-candidate simulator to generated statement candidates from
  PROSE once the basic comparisons are established.
- A fresh GPT-OSS-20B run still requires a suitable model runtime. This week's
  completed experiments use the new synthetic approval-voting simulator.

Implementation and results are in `multiwinner_sim`. To demonstrate a fresh run,
use the commands in its README with a new output directory.
