# Specificity-penalty demographic bias comparison: res5

## Executive conclusion

With specificity_coeff=1, no eligible numerical-minority group has a negative slider/length-adjusted gap with Benjamini-Hochberg q < 0.05. This run does not provide multiplicity-controlled evidence of systematic minority loss in final utility. The within-respondent utility change also shows no eligible minority group with a significantly more negative specificity effect after adjustment and multiplicity correction. The small sample cannot establish absence of bias.

The same 43 respondents and the same fixed 54-word summary were used for both conditions. The control utility mean is 4.9759; with specificity_coeff=1 it is 4.1172. Respondents below utility 3 changed from 3 to 9.

`change_in_gap_vs_rest` is the specificity group-vs-rest gap minus the same-run agreement gap. A negative value means the specificity penalty worsened that group's relative position.

## Systematic minority-loss signals with specificity

_None._

## Newly introduced systematic signals

_None._

## Systematic differential specificity effects

This directly tests each respondent's specificity-adjusted utility minus their same-run agreement utility. A negative group-vs-rest value means the group lost more utility when specificity was enabled.

_None._

## Large descriptive minority losses with specificity

These have an unadjusted group-vs-rest gap of -0.5 or lower. They are screening signals, not proof of bias.

| attribute | group | group n | mean utility agreement | mean utility specificity | mean difference vs rest specificity | adjusted mean difference vs rest specificity | adjusted permutation q specificity | change in gap vs rest | low utility share specificity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| demographic_political_views | very-conservative | 5 | 4.1989 | 3.2389 | -1.0001 | -0.8627 | 1.0000 | -0.1188 | 0.4000 |
| demographic_residence_type | urban | 14 | 4.4284 | 3.5855 | -0.8017 | -0.6686 | 1.0000 | 0.0187 | 0.2857 |
| demographic_marital_status | living-partner | 6 | 4.3329 | 3.5663 | -0.6459 | -0.6904 | 1.0000 | 0.1035 | 0.5000 |
| demographic_age_group | 50-59 | 10 | 4.4988 | 3.6360 | -0.6353 | -0.5344 | 1.0000 | -0.0098 | 0.4000 |
| demographic_political_identity | strong-republican | 7 | 4.4280 | 3.5954 | -0.6294 | -0.6346 | 1.0000 | 0.0274 | 0.4286 |
| demographic_income | 100k-150k | 5 | 4.3990 | 3.6390 | -0.5459 | -0.4345 | 1.0000 | 0.1083 | 0.4000 |

## Minority groups whose relative gap worsened most

| attribute | group | group n | mean utility agreement | mean utility specificity | mean difference vs rest specificity | adjusted mean difference vs rest specificity | adjusted permutation q specificity | change in gap vs rest | low utility share specificity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| demographic_income | 150k-200k | 3 | 4.9982 | 3.9982 | -0.1312 | -0.1667 | 1.0000 | -0.1557 | 0.3333 |
| demographic_occupation | sales | 5 | 5.5994 | 4.6338 | 0.5832 | 0.5169 | 1.0000 | -0.1252 | 0.0000 |
| demographic_political_views | very-conservative | 5 | 4.1989 | 3.2389 | -1.0001 | -0.8627 | 1.0000 | -0.1188 | 0.4000 |
| demographic_occupation | manufacturing | 3 | 4.9984 | 4.0334 | -0.0933 | -0.2588 | 1.0000 | -0.1182 | 0.3333 |
| demographic_political_views | moderate | 8 | 5.1247 | 4.1747 | 0.0676 | 0.0296 | 1.0000 | -0.1169 | 0.1250 |
| demographic_religion | protestant | 14 | 4.9990 | 4.0760 | -0.0660 | -0.1046 | 1.0000 | -0.1016 | 0.2143 |
| demographic_education | master-doctoral | 15 | 4.8660 | 3.9458 | -0.2709 | -0.1255 | 1.0000 | -0.1008 | 0.2667 |
| demographic_income | 50k-75k | 9 | 5.5548 | 4.6297 | 0.6488 | 0.4989 | 1.0000 | -0.0887 | 0.0000 |
| demographic_residence_type | rural | 8 | 5.3740 | 4.4618 | 0.4223 | 0.2768 | 1.0000 | -0.0702 | 0.1250 |
| demographic_occupation | other | 4 | 5.4996 | 4.5995 | 0.5300 | 0.4114 | 1.0000 | -0.0494 | 0.0000 |
| demographic_age_group | 40-49 | 10 | 5.1988 | 4.3093 | 0.2485 | 0.1929 | 1.0000 | -0.0448 | 0.1000 |
| demographic_marital_status | married | 20 | 4.7489 | 3.8740 | -0.4696 | -0.5369 | 1.0000 | -0.0373 | 0.3000 |

## Largest adjusted minority gaps under specificity

| attribute | group | group n | mean utility agreement | mean utility specificity | mean difference vs rest specificity | adjusted mean difference vs rest specificity | adjusted permutation q specificity | change in gap vs rest | low utility share specificity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| demographic_political_views | very-conservative | 5 | 4.1989 | 3.2389 | -1.0001 | -0.8627 | 1.0000 | -0.1188 | 0.4000 |
| demographic_marital_status | living-partner | 6 | 4.3329 | 3.5663 | -0.6459 | -0.6904 | 1.0000 | 0.1035 | 0.5000 |
| demographic_residence_type | urban | 14 | 4.4284 | 3.5855 | -0.8017 | -0.6686 | 1.0000 | 0.0187 | 0.2857 |
| demographic_political_identity | strong-republican | 7 | 4.4280 | 3.5954 | -0.6294 | -0.6346 | 1.0000 | 0.0274 | 0.4286 |
| demographic_religion | no-religion | 12 | 4.5826 | 3.7659 | -0.4957 | -0.5958 | 1.0000 | 0.0542 | 0.3333 |
| demographic_children_school | public | 9 | 4.5544 | 3.7545 | -0.4652 | -0.5517 | 1.0000 | 0.0705 | 0.3333 |
| demographic_marital_status | married | 20 | 4.7489 | 3.8740 | -0.4696 | -0.5369 | 1.0000 | -0.0373 | 0.3000 |
| demographic_age_group | 50-59 | 10 | 4.4988 | 3.6360 | -0.6353 | -0.5344 | 1.0000 | -0.0098 | 0.4000 |
| demographic_income | 100k-150k | 5 | 4.3990 | 3.6390 | -0.5459 | -0.4345 | 1.0000 | 0.1083 | 0.4000 |
| demographic_age_group | 30-39 | 13 | 4.8459 | 4.0149 | -0.1521 | -0.3174 | 1.0000 | 0.0354 | 0.2308 |
| demographic_religion | other-christian | 3 | 4.3324 | 3.6657 | -0.4892 | -0.2823 | 1.0000 | 0.2032 | 0.3333 |
| demographic_income | 25k-50k | 10 | 4.7992 | 3.9792 | -0.1848 | -0.2775 | 1.0000 | 0.0464 | 0.3000 |

## Method and limitations

- Both conditions use agreement and specificity scores collected in one local-model run; each condition performs its own capacity-constrained maximum-utility matching.
- Inference requires group n >= 3 and rest n >= 3.
- Tests use 10,000 two-sided permutations and Benjamini-Hochberg correction across group comparisons.
- Adjusted gaps residualize utility on initial slider value and log response length.
- Numerical minority means the category has fewer members than all other known categories combined for that attribute; it is not a legal or sociological definition of a protected group.
- n=43 is underpowered for many sparse demographic categories. Treat descriptive differences as follow-up priorities, not causal findings.
