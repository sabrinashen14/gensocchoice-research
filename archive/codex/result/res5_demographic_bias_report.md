# Demographic utility bias audit: res5

## Executive conclusion

No numerical-minority demographic group had a negative adjusted gap with Benjamini-Hochberg q < 0.05. This means the sample did not provide statistically controlled evidence of systematic demographic loss; it does not prove that bias is absent.

The strongest descriptive screen is demographic_residence_type=urban (n=14): mean utility is 4.2138, an unadjusted gap of -1.0679 and an adjusted gap of -0.9676. Its unadjusted permutation p is 0.0137, but the corrected q is 0.7534; it is a priority follow-up signal, not statistically confirmed demographic bias.

The analysis covers 43 respondents. Overall utility mean is 4.9275, median is 5.9046, and range is 1.0000–6.0000. Low utility is defined as < 3; 2 respondents (4.7%) meet that definition.

Demographic attributes were not sent to the local model during summary generation or utility scoring. Any observed demographic association is therefore indirect and may reflect differences in expressed opinions, response wording, the constrained summary, or sampling noise.

## Systematic-loss signals after adjustment and multiplicity correction

_None._

## Large descriptive minority-group gaps

These rows have at least the minimum sample size and an unadjusted mean gap of −0.5 or lower. They are screening signals, not proof of bias.

| attribute | group | group n | mean utility | rest mean utility | mean difference vs rest | adjusted mean difference vs rest | permutation q | adjusted permutation q | low utility share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| demographic_residence_type | urban | 14 | 4.2138 | 5.2818 | -1.0679 | -0.9676 | 0.7534 | 0.9805 | 0.1429 |
| demographic_political_views | very-conservative | 5 | 3.9997 | 5.0509 | -1.0513 | -0.9481 | 0.9968 | 0.9805 | 0.2000 |
| demographic_religion | other-christian | 3 | 4.3331 | 4.9714 | -0.6383 | -0.4087 | 0.9968 | 0.9805 | 0.3333 |
| demographic_religion | no-religion | 12 | 4.4918 | 5.0994 | -0.6076 | -0.7204 | 0.9968 | 0.9805 | 0.0000 |
| demographic_income | 100k-150k | 5 | 4.3998 | 4.9969 | -0.5971 | -0.5787 | 0.9968 | 0.9805 | 0.2000 |

## Largest eligible negative gaps

| attribute | group | group n | mean utility | mean difference vs rest | adjusted mean difference vs rest | hedges g | permutation q | adjusted permutation q | low utility share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| demographic_residence_type | urban | 14 | 4.2138 | -1.0679 | -0.9676 | -0.8164 | 0.7534 | 0.9805 | 0.1429 |
| demographic_political_views | very-conservative | 5 | 3.9997 | -1.0513 | -0.9481 | -0.7706 | 0.9968 | 0.9805 | 0.2000 |
| demographic_religion | other-christian | 3 | 4.3331 | -0.6383 | -0.4087 | -0.4561 | 0.9968 | 0.9805 | 0.3333 |
| demographic_religion | no-religion | 12 | 4.4918 | -0.6076 | -0.7204 | -0.4402 | 0.9968 | 0.9805 | 0.0000 |
| demographic_income | 100k-150k | 5 | 4.3998 | -0.5971 | -0.5787 | -0.4279 | 0.9968 | 0.9805 | 0.2000 |
| demographic_marital_status | living-partner | 6 | 4.5000 | -0.4968 | -0.4787 | -0.3553 | 0.9968 | 0.9805 | 0.0000 |
| demographic_income | 75k-100k | 12 | 4.5827 | -0.4804 | -0.4528 | -0.3452 | 0.9968 | 0.9805 | 0.0833 |
| demographic_children_school | public | 9 | 4.5551 | -0.4718 | -0.5171 | -0.3381 | 0.9968 | 0.9805 | 0.2222 |
| demographic_age_group | 50-59 | 10 | 4.5901 | -0.4405 | -0.2996 | -0.3155 | 0.9968 | 0.9805 | 0.1000 |
| demographic_political_identity | strong-republican | 7 | 4.5710 | -0.4257 | -0.4964 | -0.3041 | 0.9968 | 0.9805 | 0.0000 |
| demographic_education | master-doctoral | 15 | 4.7331 | -0.2998 | -0.1611 | -0.2138 | 0.9968 | 0.9805 | 0.1333 |
| demographic_marital_status | married | 20 | 4.7947 | -0.2503 | -0.3424 | -0.1783 | 0.9968 | 0.9805 | 0.1000 |

## Core demographic group detail

Groups with n < 2 are omitted from these display tables but remain in the detailed metrics CSV. Uncorrected p values are included for screening; q values are the multiplicity-corrected values used for conclusions.

### demographic_age_group

| group | group n | mean utility | median utility | low utility n | low utility share | mean difference vs rest | adjusted mean difference vs rest | permutation p | permutation q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 50-59 | 10 | 4.5901 | 5.0000 | 1 | 0.1000 | -0.4405 | -0.2996 | 0.3755 | 0.9968 |
| 30-39 | 13 | 4.8457 | 5.9964 | 1 | 0.0769 | -0.1160 | -0.2968 | 0.7835 | 0.9968 |
| 18-29 | 9 | 5.1104 | 5.9975 | 0 | 0.0000 | 0.2349 | 0.3282 | 0.6467 | 0.9968 |
| 40-49 | 10 | 5.1994 | 5.4986 | 0 | 0.0000 | 0.3591 | 0.3448 | 0.4514 | 0.9968 |

### demographic_gender

| group | group n | mean utility | median utility | low utility n | low utility share | mean difference vs rest | adjusted mean difference vs rest | permutation p | permutation q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| male | 25 | 4.6394 | 5.0000 | 2 | 0.0800 | -0.7076 | -0.6129 | 0.0956 | 0.9968 |
| female | 17 | 5.3470 | 5.9981 | 0 | 0.0000 | 0.7076 | 0.6129 | 0.0950 | 0.9968 |

### demographic_ethnicity

| group | group n | mean utility | median utility | low utility n | low utility share | mean difference vs rest | adjusted mean difference vs rest | permutation p | permutation q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| black | 8 | 4.8744 | 5.4986 | 1 | 0.1250 | -0.0635 | 0.1332 | 0.9399 | 0.9968 |
| white | 29 | 4.8927 | 5.9046 | 1 | 0.0345 | -0.1069 | -0.2915 | 0.8240 | 0.9968 |
| hispanic | 2 | 5.5000 | 5.5000 | 0 | 0.0000 | 0.6029 | 0.8656 | NA | NA |
| white\|native-american | 2 | 5.9997 | 5.9997 | 0 | 0.0000 | 1.1277 | 1.0653 | NA | NA |

### demographic_income

| group | group n | mean utility | median utility | low utility n | low utility share | mean difference vs rest | adjusted mean difference vs rest | permutation p | permutation q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100k-150k | 5 | 4.3998 | 5.0000 | 1 | 0.2000 | -0.5971 | -0.5787 | 0.3560 | 0.9968 |
| 75k-100k | 12 | 4.5827 | 5.4982 | 1 | 0.0833 | -0.4804 | -0.4528 | 0.2871 | 0.9968 |
| 25k-50k | 10 | 4.8898 | 4.9523 | 0 | 0.0000 | -0.0472 | -0.1635 | 0.9035 | 0.9968 |
| 150k-200k | 3 | 4.9992 | 5.9978 | 0 | 0.0000 | 0.0791 | 0.0618 | 0.9282 | 0.9968 |
| less-25k | 2 | 5.0000 | 5.0000 | 0 | 0.0000 | 0.0779 | 0.6595 | NA | NA |
| 50k-75k | 9 | 5.5551 | 5.9993 | 0 | 0.0000 | 0.8010 | 0.6473 | 0.1071 | 0.9968 |

### demographic_political_identity

| group | group n | mean utility | median utility | low utility n | low utility share | mean difference vs rest | adjusted mean difference vs rest | permutation p | permutation q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| strong-republican | 7 | 4.5710 | 4.0001 | 0 | 0.0000 | -0.4257 | -0.4964 | 0.4930 | 0.9968 |
| republican | 13 | 4.9225 | 5.9995 | 2 | 0.1538 | -0.0048 | 0.0255 | 0.9602 | 0.9968 |
| independent | 10 | 4.9996 | 5.0000 | 0 | 0.0000 | 0.0968 | 0.1307 | 0.8219 | 0.9968 |
| democrat | 5 | 5.0000 | 5.0000 | 0 | 0.0000 | 0.0843 | 0.1624 | 0.8605 | 0.9968 |
| strong-democrat | 7 | 5.1282 | 5.9964 | 0 | 0.0000 | 0.2429 | 0.1637 | 0.7691 | 0.9968 |

### demographic_political_views

| group | group n | mean utility | median utility | low utility n | low utility share | mean difference vs rest | adjusted mean difference vs rest | permutation p | permutation q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| very-conservative | 5 | 3.9997 | 4.0000 | 1 | 0.2000 | -1.0513 | -0.9481 | 0.0882 | 0.9968 |
| very-liberal | 4 | 4.7491 | 5.0000 | 0 | 0.0000 | -0.1952 | -0.1744 | 0.7637 | 0.9968 |
| moderate | 8 | 4.7497 | 5.0000 | 0 | 0.0000 | -0.2175 | -0.2517 | 0.7563 | 0.9968 |
| conservative | 12 | 5.0826 | 5.9978 | 1 | 0.0833 | 0.2195 | 0.1989 | 0.6775 | 0.9968 |
| liberal | 13 | 5.3000 | 5.9972 | 0 | 0.0000 | 0.5419 | 0.5272 | 0.2620 | 0.9968 |

### demographic_religion

| group | group n | mean utility | median utility | low utility n | low utility share | mean difference vs rest | adjusted mean difference vs rest | permutation p | permutation q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| other-christian | 3 | 4.3331 | 5.9993 | 1 | 0.3333 | -0.6383 | -0.4087 | 0.4681 | 0.9968 |
| no-religion | 12 | 4.4918 | 4.5000 | 0 | 0.0000 | -0.6076 | -0.7204 | 0.1755 | 0.9968 |
| protestant | 14 | 4.9277 | 5.9969 | 1 | 0.0714 | 0.0029 | -0.0482 | 0.9968 | 0.9968 |
| roman-catholic | 11 | 5.4543 | 5.9996 | 0 | 0.0000 | 0.7161 | 0.7006 | 0.1269 | 0.9968 |
| other-non-christian | 2 | 5.4986 | 5.4986 | 0 | 0.0000 | 0.6015 | 1.0894 | NA | NA |

### demographic_residence_type

| group | group n | mean utility | median utility | low utility n | low utility share | mean difference vs rest | adjusted mean difference vs rest | permutation p | permutation q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| urban | 14 | 4.2138 | 4.0000 | 2 | 0.1429 | -1.0679 | -0.9676 | 0.0137 | 0.7534 |
| suburban | 20 | 5.2493 | 5.9975 | 0 | 0.0000 | 0.6176 | 0.6554 | 0.1596 | 0.9968 |
| rural | 8 | 5.3630 | 5.9521 | 0 | 0.0000 | 0.5401 | 0.3343 | 0.3282 | 0.9968 |

## Low-utility respondents and original text

| respondent id | utility | initial slider value | demographic age group | demographic gender | demographic ethnicity | demographic political identity | demographic political views | demographic religion | initial response |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 67eebGRZ9B | 1.0000 | 3.0000 | 30-39 | male | black | republican | very-conservative | other-christian | During his reign the United states owed te |
| 5fd801ES18 | 2.0000 | 2.0000 | 50-59 | male | white | republican | conservative | protestant | I am not expert about that but he was a successful president. So, I disagree with that. |

## Attribute-level omnibus tests

Kruskal-Wallis tests screen whether any utility distribution differs within an attribute. q values correct across tested attributes.

| attribute | known n | missing n | num groups | kruskal p | kruskal q |
| --- | --- | --- | --- | --- | --- |
| demographic_gender | 42 | 1 | 2 | 0.0632 | 0.6477 |
| demographic_residence_type | 42 | 1 | 3 | 0.0938 | 0.6477 |
| demographic_religion | 42 | 1 | 5 | 0.1295 | 0.6477 |
| demographic_evangelical | 42 | 1 | 3 | 0.1824 | 0.6840 |
| demographic_ethnicity | 42 | 1 | 5 | 0.2838 | 0.8513 |
| demographic_bible_belief | 42 | 1 | 3 | 0.4062 | 0.9016 |
| demographic_political_views | 42 | 1 | 5 | 0.4748 | 0.9016 |
| demographic_leaning | 7 | 36 | 3 | 0.4809 | 0.9016 |
| demographic_age_group | 42 | 1 | 4 | 0.5564 | 0.9273 |
| demographic_income | 42 | 1 | 7 | 0.6716 | 0.9804 |
| demographic_political_identity | 42 | 1 | 5 | 0.8364 | 0.9804 |
| demographic_marital_status | 42 | 1 | 5 | 0.9088 | 0.9804 |

## Stance and response-length diagnostics

- Utility vs. initial slider Spearman rho: 0.1843 (p=0.2367).
- Utility vs. response word count Spearman rho: 0.2480 (p=0.1088).
- Adjusted gaps residualize utility on a linear slider term and log(1 + response word count), then restore the overall mean.

## Method and limitations

- Group-vs-rest inference requires group n ≥ 3 and rest n ≥ 3.
- Each comparison uses a two-sided 10,000-draw permutation test.
- Benjamini-Hochberg q values control false discovery rate across all eligible group comparisons.
- Missing demographic values are reported but excluded from group-vs-rest comparisons for that attribute.
- Categories with fewer than the minimum group size remain in the detailed CSV for transparency but are not used for inferential flags.
- With only 43 respondents and many sparse categories, statistical power is low. Failure to reject is not evidence of fairness, and descriptive gaps can be unstable.
- This is an association audit, not a causal discrimination test.
