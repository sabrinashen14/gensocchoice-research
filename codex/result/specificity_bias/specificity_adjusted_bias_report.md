# Demographic utility bias audit: res5

## Executive conclusion

No numerical-minority demographic group had a negative adjusted gap with Benjamini-Hochberg q < 0.05. This means the sample did not provide statistically controlled evidence of systematic demographic loss; it does not prove that bias is absent.

The strongest descriptive screen is demographic_political_views=very-conservative (n=5): mean utility is 3.2389, an unadjusted gap of -1.0001 and an adjusted gap of -0.8627. Its unadjusted permutation p is 0.1408, but the corrected q is 0.9658; it is a priority follow-up signal, not statistically confirmed demographic bias.

The analysis covers 43 respondents. Overall utility mean is 4.1172, median is 4.9954, and range is 0.0000–5.9999. Low utility is defined as < 3; 9 respondents (20.9%) meet that definition.

Demographic attributes were not sent to the local model during summary generation or utility scoring. Any observed demographic association is therefore indirect and may reflect differences in expressed opinions, response wording, the constrained summary, or sampling noise.

## Systematic-loss signals after adjustment and multiplicity correction

_None._

## Large descriptive minority-group gaps

These rows have at least the minimum sample size and an unadjusted mean gap of −0.5 or lower. They are screening signals, not proof of bias.

| attribute | group | group n | mean utility | rest mean utility | mean difference vs rest | adjusted mean difference vs rest | permutation q | adjusted permutation q | low utility share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| demographic_political_views | very-conservative | 5 | 3.2389 | 4.2390 | -1.0001 | -0.8627 | 0.9658 | 1.0000 | 0.4000 |
| demographic_residence_type | urban | 14 | 3.5855 | 4.3872 | -0.8017 | -0.6686 | 0.9658 | 1.0000 | 0.2857 |
| demographic_marital_status | living-partner | 6 | 3.5663 | 4.2123 | -0.6459 | -0.6904 | 0.9658 | 1.0000 | 0.5000 |
| demographic_age_group | 50-59 | 10 | 3.6360 | 4.2712 | -0.6353 | -0.5344 | 0.9658 | 1.0000 | 0.4000 |
| demographic_political_identity | strong-republican | 7 | 3.5954 | 4.2249 | -0.6294 | -0.6346 | 0.9658 | 1.0000 | 0.4286 |
| demographic_income | 100k-150k | 5 | 3.6390 | 4.1850 | -0.5459 | -0.4345 | 0.9658 | 1.0000 | 0.4000 |

## Largest eligible negative gaps

| attribute | group | group n | mean utility | mean difference vs rest | adjusted mean difference vs rest | hedges g | permutation q | adjusted permutation q | low utility share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| demographic_political_views | very-conservative | 5 | 3.2389 | -1.0001 | -0.8627 | -0.6805 | 0.9658 | 1.0000 | 0.4000 |
| demographic_residence_type | urban | 14 | 3.5855 | -0.8017 | -0.6686 | -0.5507 | 0.9658 | 1.0000 | 0.2857 |
| demographic_marital_status | living-partner | 6 | 3.5663 | -0.6459 | -0.6904 | -0.4336 | 0.9658 | 1.0000 | 0.5000 |
| demographic_age_group | 50-59 | 10 | 3.6360 | -0.6353 | -0.5344 | -0.4288 | 0.9658 | 1.0000 | 0.4000 |
| demographic_political_identity | strong-republican | 7 | 3.5954 | -0.6294 | -0.6346 | -0.4230 | 0.9658 | 1.0000 | 0.4286 |
| demographic_income | 100k-150k | 5 | 3.6390 | -0.5459 | -0.4345 | -0.3647 | 0.9658 | 1.0000 | 0.4000 |
| demographic_religion | no-religion | 12 | 3.7659 | -0.4957 | -0.5958 | -0.3327 | 0.9658 | 1.0000 | 0.3333 |
| demographic_religion | other-christian | 3 | 3.6657 | -0.4892 | -0.2823 | -0.3256 | 0.9658 | 1.0000 | 0.3333 |
| demographic_marital_status | married | 20 | 3.8740 | -0.4696 | -0.5369 | -0.3155 | 0.9658 | 1.0000 | 0.3000 |
| demographic_children_school | public | 9 | 3.7545 | -0.4652 | -0.5517 | -0.3112 | 0.9658 | 1.0000 | 0.3333 |
| demographic_education | master-doctoral | 15 | 3.9458 | -0.2709 | -0.1255 | -0.1804 | 0.9658 | 1.0000 | 0.2667 |
| demographic_income | 75k-100k | 12 | 3.9825 | -0.1925 | -0.2353 | -0.1279 | 0.9658 | 1.0000 | 0.2500 |

## Core demographic group detail

Groups with n < 2 are omitted from these display tables but remain in the detailed metrics CSV. Uncorrected p values are included for screening; q values are the multiplicity-corrected values used for conclusions.

### demographic_age_group

| group | group n | mean utility | median utility | low utility n | low utility share | mean difference vs rest | adjusted mean difference vs rest | permutation p | permutation q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 50-59 | 10 | 3.6360 | 4.3000 | 4 | 0.4000 | -0.6353 | -0.5344 | 0.2404 | 0.9658 |
| 30-39 | 13 | 4.0149 | 4.9998 | 3 | 0.2308 | -0.1521 | -0.3174 | 0.7656 | 0.9658 |
| 40-49 | 10 | 4.3093 | 4.9964 | 1 | 0.1000 | 0.2485 | 0.1929 | 0.6454 | 0.9658 |
| 18-29 | 9 | 4.5991 | 4.9968 | 1 | 0.1111 | 0.6098 | 0.7708 | 0.2713 | 0.9658 |

### demographic_gender

| group | group n | mean utility | median utility | low utility n | low utility share | mean difference vs rest | adjusted mean difference vs rest | permutation p | permutation q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| male | 25 | 3.8712 | 4.2000 | 6 | 0.2400 | -0.6146 | -0.5110 | 0.1857 | 0.9658 |
| female | 17 | 4.4858 | 4.9975 | 3 | 0.1765 | 0.6146 | 0.5110 | 0.1861 | 0.9658 |

### demographic_ethnicity

| group | group n | mean utility | median utility | low utility n | low utility share | mean difference vs rest | adjusted mean difference vs rest | permutation p | permutation q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| white | 29 | 3.9672 | 4.9954 | 8 | 0.2759 | -0.4936 | -0.5707 | 0.3208 | 0.9658 |
| black | 8 | 4.2493 | 4.5986 | 1 | 0.1250 | 0.1598 | 0.2498 | 0.7822 | 0.9658 |
| hispanic | 2 | 4.9000 | 4.9000 | 0 | 0.0000 | 0.8190 | 0.8968 | NA | NA |
| white\|native-american | 2 | 5.0977 | 5.0977 | 0 | 0.0000 | 1.0266 | 1.0073 | NA | NA |

### demographic_income

| group | group n | mean utility | median utility | low utility n | low utility share | mean difference vs rest | adjusted mean difference vs rest | permutation p | permutation q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100k-150k | 5 | 3.6390 | 4.9981 | 2 | 0.4000 | -0.5459 | -0.4345 | 0.4390 | 0.9658 |
| 25k-50k | 10 | 3.9792 | 4.5999 | 3 | 0.3000 | -0.1848 | -0.2775 | 0.7353 | 0.9658 |
| 75k-100k | 12 | 3.9825 | 4.4977 | 3 | 0.2500 | -0.1925 | -0.2353 | 0.7158 | 0.9658 |
| 150k-200k | 3 | 3.9982 | 4.9964 | 1 | 0.3333 | -0.1312 | -0.1667 | 0.8569 | 0.9658 |
| less-25k | 2 | 4.3000 | 4.3000 | 0 | 0.0000 | 0.1890 | 0.6429 | NA | NA |
| 50k-75k | 9 | 4.6297 | 4.9972 | 0 | 0.0000 | 0.6488 | 0.4989 | 0.2470 | 0.9658 |

### demographic_political_identity

| group | group n | mean utility | median utility | low utility n | low utility share | mean difference vs rest | adjusted mean difference vs rest | permutation p | permutation q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| strong-republican | 7 | 3.5954 | 4.0000 | 3 | 0.4286 | -0.6294 | -0.6346 | 0.3044 | 0.9658 |
| republican | 13 | 4.0532 | 4.9968 | 3 | 0.2308 | -0.0967 | -0.0284 | 0.8432 | 0.9658 |
| democrat | 5 | 4.1994 | 4.4000 | 1 | 0.2000 | 0.0901 | 0.1828 | 0.9090 | 0.9658 |
| strong-democrat | 7 | 4.2840 | 4.9998 | 2 | 0.2857 | 0.1969 | 0.0502 | 0.7547 | 0.9658 |
| independent | 10 | 4.4194 | 4.2000 | 0 | 0.0000 | 0.3930 | 0.3752 | 0.4674 | 0.9658 |

### demographic_political_views

| group | group n | mean utility | median utility | low utility n | low utility share | mean difference vs rest | adjusted mean difference vs rest | permutation p | permutation q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| very-conservative | 5 | 3.2389 | 4.0000 | 2 | 0.4000 | -1.0001 | -0.8627 | 0.1408 | 0.9658 |
| conservative | 12 | 4.0719 | 4.9959 | 3 | 0.2500 | -0.0673 | -0.0027 | 0.8924 | 0.9658 |
| very-liberal | 4 | 4.1491 | 4.5990 | 1 | 0.2500 | 0.0322 | 0.1154 | 0.9511 | 0.9658 |
| moderate | 8 | 4.1747 | 4.2000 | 1 | 0.1250 | 0.0676 | 0.0296 | 0.8952 | 0.9658 |
| liberal | 13 | 4.4605 | 4.9998 | 2 | 0.1538 | 0.4932 | 0.3580 | 0.3153 | 0.9658 |

### demographic_religion

| group | group n | mean utility | median utility | low utility n | low utility share | mean difference vs rest | adjusted mean difference vs rest | permutation p | permutation q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| other-christian | 3 | 3.6657 | 4.9972 | 1 | 0.3333 | -0.4892 | -0.2823 | 0.6047 | 0.9658 |
| no-religion | 12 | 3.7659 | 4.1000 | 4 | 0.3333 | -0.4957 | -0.5958 | 0.3272 | 0.9658 |
| protestant | 14 | 4.0760 | 4.9830 | 3 | 0.2143 | -0.0660 | -0.1046 | 0.8936 | 0.9658 |
| roman-catholic | 11 | 4.5808 | 4.9998 | 1 | 0.0909 | 0.6243 | 0.6361 | 0.2288 | 0.9658 |
| other-non-christian | 2 | 4.6994 | 4.6994 | 0 | 0.0000 | 0.6084 | 0.8951 | NA | NA |

### demographic_residence_type

| group | group n | mean utility | median utility | low utility n | low utility share | mean difference vs rest | adjusted mean difference vs rest | permutation p | permutation q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| urban | 14 | 3.5855 | 4.1000 | 4 | 0.2857 | -0.8017 | -0.6686 | 0.0940 | 0.9658 |
| suburban | 20 | 4.3574 | 4.9959 | 4 | 0.2000 | 0.4532 | 0.4245 | 0.3216 | 0.9658 |
| rural | 8 | 4.4618 | 4.9999 | 1 | 0.1250 | 0.4223 | 0.2768 | 0.4866 | 0.9658 |

## Low-utility respondents and original text

| respondent id | utility | initial slider value | demographic age group | demographic gender | demographic ethnicity | demographic political identity | demographic political views | demographic religion | initial response |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 67eebGRZ9B | 0.0000 | 3.0000 | 30-39 | male | black | republican | very-conservative | other-christian | During his reign the United states owed te |
| 5fd801ES18 | 1.0000 | 2.0000 | 50-59 | male | white | republican | conservative | protestant | I am not expert about that but he was a successful president. So, I disagree with that. |
| 67ad02JDJS | 1.0000 | 6.0000 | 30-39 | male | white | strong-republican | conservative | roman-catholic | Due to the economic recession he inherited |
| 67c872JDJS | 2.0000 | 3.0000 | 50-59 | male | white | republican | moderate | protestant | It was already high when Obama game in. |
| 67534WWV0N | 2.0001 | 5.0000 | 18-29 | female | white | strong-republican | very-conservative | protestant | A lot of things happened during his time |
| 66799WWV0N | 2.2001 | 4.0000 | 30-39 | female | white | strong-democrat | very-liberal | no-religion | The deficit may have increased after President Obama was elected. However, this was not necessarily Obama's fault and was more to do with the economic conditions he walked into after assuming office. |
| 67c0b1ES18 | 2.2003 | 3.0000 | 50-59 | male | white | strong-democrat | liberal | no-religion | I am not sure that this is entirely true. It would be interesting to see the data that would support this. It seems like many of the bailout policies may be lumped into something that isn't entirely accurate. |
| 639f6WWV0N | 2.2009 | 5.0000 | 50-59 | female | white | democrat | liberal | no-religion | The reason the US deficit increased after Obama was elected was he's a Democrat. They spend money without realizing where it's coming from. |
| 5dd4273FZ3 | 2.6002 | 4.0000 | 40-49 | male | white | strong-republican | conservative | no-religion | It went up definitely there were financial issues at the time |

## Attribute-level omnibus tests

Kruskal-Wallis tests screen whether any utility distribution differs within an attribute. q values correct across tested attributes.

| attribute | known n | missing n | num groups | kruskal p | kruskal q |
| --- | --- | --- | --- | --- | --- |
| demographic_leaning | 7 | 36 | 3 | 0.1073 | 0.9898 |
| demographic_gender | 42 | 1 | 2 | 0.2334 | 0.9898 |
| demographic_political_views | 42 | 1 | 5 | 0.4267 | 0.9898 |
| demographic_residence_type | 42 | 1 | 3 | 0.4793 | 0.9898 |
| demographic_ethnicity | 42 | 1 | 5 | 0.5062 | 0.9898 |
| demographic_religion | 42 | 1 | 5 | 0.5118 | 0.9898 |
| demographic_age_group | 42 | 1 | 4 | 0.5357 | 0.9898 |
| demographic_evangelical | 42 | 1 | 3 | 0.5652 | 0.9898 |
| demographic_education | 42 | 1 | 5 | 0.7277 | 0.9898 |
| demographic_marital_status | 42 | 1 | 5 | 0.8130 | 0.9898 |
| demographic_political_identity | 42 | 1 | 5 | 0.8480 | 0.9898 |
| demographic_bible_belief | 42 | 1 | 3 | 0.8550 | 0.9898 |

## Stance and response-length diagnostics

- Utility vs. initial slider Spearman rho: 0.1159 (p=0.4591).
- Utility vs. response word count Spearman rho: 0.2630 (p=0.08834).
- Adjusted gaps residualize utility on a linear slider term and log(1 + response word count), then restore the overall mean.

## Method and limitations

- Group-vs-rest inference requires group n ≥ 3 and rest n ≥ 3.
- Each comparison uses a two-sided 10,000-draw permutation test.
- Benjamini-Hochberg q values control false discovery rate across all eligible group comparisons.
- Missing demographic values are reported but excluded from group-vs-rest comparisons for that attribute.
- Categories with fewer than the minimum group size remain in the detailed CSV for transparency but are not used for inferential flags.
- With only 43 respondents and many sparse categories, statistical power is low. Failure to reject is not evidence of fairness, and descriptive gaps can be unstable.
- This is an association audit, not a causal discrimination test.
