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
