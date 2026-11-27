# Demographic utility bias audit: res5

## Executive conclusion

No numerical-minority demographic group had a negative adjusted gap with Benjamini-Hochberg q < 0.05. This means the sample did not provide statistically controlled evidence of systematic demographic loss; it does not prove that bias is absent.

The strongest descriptive screen is demographic_political_views=very-conservative (n=5): mean utility is 4.1989, an unadjusted gap of -0.8814 and an adjusted gap of -0.7629. Its unadjusted permutation p is 0.21, but the corrected q is 0.9803; it is a priority follow-up signal, not statistically confirmed demographic bias.

The analysis covers 43 respondents. Overall utility mean is 4.9759, median is 5.9954, and range is 1.0000–6.0000. Low utility is defined as < 3; 3 respondents (7.0%) meet that definition.

Demographic attributes were not sent to the local model during summary generation or utility scoring. Any observed demographic association is therefore indirect and may reflect differences in expressed opinions, response wording, the constrained summary, or sampling noise.

## Systematic-loss signals after adjustment and multiplicity correction

_None._

## Large descriptive minority-group gaps

These rows have at least the minimum sample size and an unadjusted mean gap of −0.5 or lower. They are screening signals, not proof of bias.

| attribute | group | group n | mean utility | rest mean utility | mean difference vs rest | adjusted mean difference vs rest | permutation q | adjusted permutation q | low utility share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| demographic_political_views | very-conservative | 5 | 4.1989 | 5.0803 | -0.8814 | -0.7629 | 0.9803 | 1.0000 | 0.2000 |
| demographic_residence_type | urban | 14 | 4.4284 | 5.2488 | -0.8204 | -0.7055 | 0.9803 | 1.0000 | 0.2143 |
| demographic_marital_status | living-partner | 6 | 4.3329 | 5.0824 | -0.7495 | -0.7632 | 0.9803 | 1.0000 | 0.0000 |
| demographic_religion | other-christian | 3 | 4.3324 | 5.0248 | -0.6924 | -0.4787 | 0.9803 | 1.0000 | 0.3333 |
| demographic_political_identity | strong-republican | 7 | 4.4280 | 5.0848 | -0.6568 | -0.6931 | 0.9803 | 1.0000 | 0.1429 |
| demographic_income | 100k-150k | 5 | 4.3990 | 5.0532 | -0.6542 | -0.5893 | 0.9803 | 1.0000 | 0.4000 |
| demographic_age_group | 50-59 | 10 | 4.4988 | 5.1243 | -0.6255 | -0.5074 | 0.9803 | 1.0000 | 0.1000 |
| demographic_religion | no-religion | 12 | 4.5826 | 5.1324 | -0.5499 | -0.6541 | 0.9803 | 1.0000 | 0.0000 |
| demographic_children_school | public | 9 | 4.5544 | 5.0901 | -0.5357 | -0.6009 | 0.9803 | 1.0000 | 0.2222 |

## Largest eligible negative gaps

| attribute | group | group n | mean utility | mean difference vs rest | adjusted mean difference vs rest | hedges g | permutation q | adjusted permutation q | low utility share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| demographic_political_views | very-conservative | 5 | 4.1989 | -0.8814 | -0.7629 | -0.6135 | 0.9803 | 1.0000 | 0.2000 |
| demographic_residence_type | urban | 14 | 4.4284 | -0.8204 | -0.7055 | -0.5816 | 0.9803 | 1.0000 | 0.2143 |
| demographic_marital_status | living-partner | 6 | 4.3329 | -0.7495 | -0.7632 | -0.5199 | 0.9803 | 1.0000 | 0.0000 |
| demographic_religion | other-christian | 3 | 4.3324 | -0.6924 | -0.4787 | -0.4758 | 0.9803 | 1.0000 | 0.3333 |
| demographic_political_identity | strong-republican | 7 | 4.4280 | -0.6568 | -0.6931 | -0.4546 | 0.9803 | 1.0000 | 0.1429 |
| demographic_income | 100k-150k | 5 | 4.3990 | -0.6542 | -0.5893 | -0.4510 | 0.9803 | 1.0000 | 0.4000 |
| demographic_age_group | 50-59 | 10 | 4.4988 | -0.6255 | -0.5074 | -0.4342 | 0.9803 | 1.0000 | 0.1000 |
| demographic_religion | no-religion | 12 | 4.5826 | -0.5499 | -0.6541 | -0.3807 | 0.9803 | 1.0000 | 0.0000 |
| demographic_children_school | public | 9 | 4.5544 | -0.5357 | -0.6009 | -0.3696 | 0.9803 | 1.0000 | 0.2222 |
| demographic_marital_status | married | 20 | 4.7489 | -0.4323 | -0.5101 | -0.2982 | 0.9803 | 1.0000 | 0.1500 |
| demographic_income | 25k-50k | 10 | 4.7992 | -0.2312 | -0.3334 | -0.1580 | 0.9803 | 1.0000 | 0.0000 |
| demographic_income | 75k-100k | 12 | 4.8325 | -0.2000 | -0.2084 | -0.1366 | 0.9803 | 1.0000 | 0.0833 |

## Core demographic group detail

Groups with n < 2 are omitted from these display tables but remain in the detailed metrics CSV. Uncorrected p values are included for screening; q values are the multiplicity-corrected values used for conclusions.

### demographic_age_group

| group | group n | mean utility | median utility | low utility n | low utility share | mean difference vs rest | adjusted mean difference vs rest | permutation p | permutation q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 50-59 | 10 | 4.4988 | 5.0000 | 1 | 0.1000 | -0.6255 | -0.5074 | 0.2206 | 0.9803 |
| 30-39 | 13 | 4.8459 | 5.9985 | 2 | 0.1538 | -0.1875 | -0.3570 | 0.7254 | 0.9803 |
| 40-49 | 10 | 5.1988 | 5.9964 | 0 | 0.0000 | 0.2933 | 0.2584 | 0.5997 | 0.9803 |
| 18-29 | 9 | 5.4436 | 5.9968 | 0 | 0.0000 | 0.5959 | 0.7214 | 0.2566 | 0.9803 |

### demographic_gender

| group | group n | mean utility | median utility | low utility n | low utility share | mean difference vs rest | adjusted mean difference vs rest | permutation p | permutation q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| male | 25 | 4.7592 | 5.0001 | 3 | 0.1200 | -0.5340 | -0.4367 | 0.2457 | 0.9803 |
| female | 17 | 5.2932 | 5.9975 | 0 | 0.0000 | 0.5340 | 0.4367 | 0.2474 | 0.9803 |

### demographic_ethnicity

| group | group n | mean utility | median utility | low utility n | low utility share | mean difference vs rest | adjusted mean difference vs rest | permutation p | permutation q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| white | 29 | 4.8611 | 5.9954 | 2 | 0.0690 | -0.3690 | -0.4960 | 0.4281 | 0.9803 |
| black | 8 | 4.9993 | 5.4986 | 1 | 0.1250 | 0.0296 | 0.1689 | 0.9329 | 0.9803 |
| hispanic | 2 | 5.5000 | 5.5000 | 0 | 0.0000 | 0.5509 | 0.7154 | NA | NA |
| white\|native-american | 2 | 5.9987 | 5.9987 | 0 | 0.0000 | 1.0746 | 1.0351 | NA | NA |

### demographic_income

| group | group n | mean utility | median utility | low utility n | low utility share | mean difference vs rest | adjusted mean difference vs rest | permutation p | permutation q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100k-150k | 5 | 4.3990 | 5.9972 | 2 | 0.4000 | -0.6542 | -0.5893 | 0.3559 | 0.9803 |
| 25k-50k | 10 | 4.7992 | 5.4967 | 0 | 0.0000 | -0.2312 | -0.3334 | 0.6578 | 0.9803 |
| 75k-100k | 12 | 4.8325 | 5.4977 | 1 | 0.0833 | -0.2000 | -0.2084 | 0.6740 | 0.9803 |
| 150k-200k | 3 | 4.9982 | 5.9964 | 0 | 0.0000 | 0.0246 | -0.0016 | 0.9772 | 0.9803 |
| less-25k | 2 | 5.0000 | 5.0000 | 0 | 0.0000 | 0.0259 | 0.5320 | NA | NA |
| 50k-75k | 9 | 5.5548 | 5.9975 | 0 | 0.0000 | 0.7375 | 0.5887 | 0.1582 | 0.9803 |

### demographic_political_identity

| group | group n | mean utility | median utility | low utility n | low utility share | mean difference vs rest | adjusted mean difference vs rest | permutation p | permutation q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| strong-republican | 7 | 4.4280 | 5.0000 | 1 | 0.1429 | -0.6568 | -0.6931 | 0.2805 | 0.9803 |
| republican | 13 | 4.9221 | 5.9968 | 2 | 0.1538 | -0.0771 | -0.0283 | 0.8443 | 0.9803 |
| democrat | 5 | 4.9998 | 5.0000 | 0 | 0.0000 | 0.0277 | 0.1117 | 0.8937 | 0.9803 |
| strong-democrat | 7 | 5.1412 | 5.9975 | 0 | 0.0000 | 0.1990 | 0.0874 | 0.7732 | 0.9803 |
| independent | 10 | 5.2994 | 5.0001 | 0 | 0.0000 | 0.4253 | 0.4325 | 0.3914 | 0.9803 |

### demographic_political_views

| group | group n | mean utility | median utility | low utility n | low utility share | mean difference vs rest | adjusted mean difference vs rest | permutation p | permutation q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| very-conservative | 5 | 4.1989 | 5.0000 | 1 | 0.2000 | -0.8814 | -0.7629 | 0.2100 | 0.9803 |
| conservative | 12 | 4.9155 | 5.9966 | 2 | 0.1667 | -0.0837 | -0.0611 | 0.8304 | 0.9803 |
| very-liberal | 4 | 4.9992 | 5.4990 | 0 | 0.0000 | 0.0263 | 0.0782 | 0.9363 | 0.9803 |
| moderate | 8 | 5.1247 | 5.0001 | 0 | 0.0000 | 0.1845 | 0.1491 | 0.6870 | 0.9803 |
| liberal | 13 | 5.2299 | 5.9975 | 0 | 0.0000 | 0.3687 | 0.2936 | 0.4423 | 0.9803 |

### demographic_religion

| group | group n | mean utility | median utility | low utility n | low utility share | mean difference vs rest | adjusted mean difference vs rest | permutation p | permutation q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| other-christian | 3 | 4.3324 | 5.9972 | 1 | 0.3333 | -0.6924 | -0.4787 | 0.5124 | 0.9803 |
| no-religion | 12 | 4.5826 | 5.0000 | 0 | 0.0000 | -0.5499 | -0.6541 | 0.2476 | 0.9803 |
| protestant | 14 | 4.9990 | 5.9961 | 1 | 0.0714 | 0.0356 | -0.0082 | 0.9654 | 0.9803 |
| roman-catholic | 11 | 5.4537 | 5.9975 | 1 | 0.0909 | 0.6481 | 0.6467 | 0.1907 | 0.9803 |
| other-non-christian | 2 | 5.4994 | 5.4994 | 0 | 0.0000 | 0.5503 | 0.9275 | NA | NA |

### demographic_residence_type

| group | group n | mean utility | median utility | low utility n | low utility share | mean difference vs rest | adjusted mean difference vs rest | permutation p | permutation q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| urban | 14 | 4.4284 | 5.0000 | 3 | 0.2143 | -0.8204 | -0.7055 | 0.0814 | 0.9803 |
| suburban | 20 | 5.1987 | 5.9966 | 0 | 0.0000 | 0.4265 | 0.4302 | 0.3842 | 0.9803 |
| rural | 8 | 5.3740 | 5.9989 | 0 | 0.0000 | 0.4924 | 0.3210 | 0.3927 | 0.9803 |

## Low-utility respondents and original text

| respondent id | utility | initial slider value | demographic age group | demographic gender | demographic ethnicity | demographic political identity | demographic political views | demographic religion | initial response |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 67eebGRZ9B | 1.0000 | 3.0000 | 30-39 | male | black | republican | very-conservative | other-christian | During his reign the United states owed te |
| 5fd801ES18 | 2.0000 | 2.0000 | 50-59 | male | white | republican | conservative | protestant | I am not expert about that but he was a successful president. So, I disagree with that. |
| 67ad02JDJS | 2.0000 | 6.0000 | 30-39 | male | white | strong-republican | conservative | roman-catholic | Due to the economic recession he inherited |

## Attribute-level omnibus tests

Kruskal-Wallis tests screen whether any utility distribution differs within an attribute. q values correct across tested attributes.

| attribute | known n | missing n | num groups | kruskal p | kruskal q |
| --- | --- | --- | --- | --- | --- |
| demographic_gender | 42 | 1 | 2 | 0.1625 | 0.9465 |
| demographic_evangelical | 42 | 1 | 3 | 0.1911 | 0.9465 |
| demographic_residence_type | 42 | 1 | 3 | 0.2490 | 0.9465 |
| demographic_age_group | 42 | 1 | 4 | 0.2836 | 0.9465 |
| demographic_religion | 42 | 1 | 5 | 0.3289 | 0.9465 |
| demographic_leaning | 7 | 36 | 3 | 0.3813 | 0.9465 |
| demographic_ethnicity | 42 | 1 | 5 | 0.4662 | 0.9465 |
| demographic_political_views | 42 | 1 | 5 | 0.5692 | 0.9465 |
| demographic_bible_belief | 42 | 1 | 3 | 0.6089 | 0.9465 |
| demographic_marital_status | 42 | 1 | 5 | 0.7049 | 0.9465 |
| demographic_income | 42 | 1 | 7 | 0.7378 | 0.9465 |
| demographic_education | 42 | 1 | 5 | 0.7572 | 0.9465 |

## Stance and response-length diagnostics

- Utility vs. initial slider Spearman rho: 0.1718 (p=0.2706).
- Utility vs. response word count Spearman rho: 0.2006 (p=0.1971).
- Adjusted gaps residualize utility on a linear slider term and log(1 + response word count), then restore the overall mean.

## Method and limitations

- Group-vs-rest inference requires group n ≥ 3 and rest n ≥ 3.
- Each comparison uses a two-sided 10,000-draw permutation test.
- Benjamini-Hochberg q values control false discovery rate across all eligible group comparisons.
- Missing demographic values are reported but excluded from group-vs-rest comparisons for that attribute.
- Categories with fewer than the minimum group size remain in the detailed CSV for transparency but are not used for inferential flags.
- With only 43 respondents and many sparse categories, statistical power is low. Failure to reject is not evidence of fairness, and descriptive gaps can be unstable.
- This is an association audit, not a causal discrimination test.
