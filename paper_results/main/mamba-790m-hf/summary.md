# Memory half-life summary: `mamba-790m-hf`

Half-life = tokens of distractor after which decodability falls to half its d=0 level (chance-corrected accuracy). 95% bootstrap CI over examples in brackets. `>4096` = never fell below half within the tested range; `n/d` = not decodable even at d=0.

## behavioral_cal | feature=- | probe=- | metric=acc

| concept | acc@d0 (best layer) | L-1 |
|---|---|---|
| fact_city | 0.99 | 823 [730, 920] |
| fact_binding | 0.65 | 894 [739, 1084] |
| fact_number | 1.00 | 1922 [1799, 2067] |
| sentiment | 0.96 | 570 [433, 676] |
| opinion | 0.63 | 319 [167, 1218] |
| topic | 0.49 | 41 [31, 55] |

## behavioral_raw | feature=- | probe=- | metric=acc

| concept | acc@d0 (best layer) | L-1 |
|---|---|---|
| fact_city | 1.00 | 490 [427, 546] |
| fact_binding | 0.81 | 312 [205, 507] |
| fact_number | 1.00 | 1388 [1300, 1482] |
| sentiment | 0.55 | n/d |
| opinion | 0.51 | n/d |
| topic | 0.42 | 77 [48, 123] |

## per_distance | feature=resid | probe=linear | metric=acc

| concept | acc@d0 (best layer) | L0 | L9 | L19 | L28 | L38 | L47 |
|---|---|---|---|---|---|---|---|
| fact_city | 0.94 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 3 [3, 4] | 3 [3, 4] |
| fact_binding | 0.47 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [1, 2] | 2 [2, 2] | 3 [2, 3] |
| fact_number | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] |
| sentiment | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 3 [2, 3] | 3 [3, 4] |
| opinion | 1.00 | 2 [2, 3] | 2 [2, 3] | 2 [2, 3] | 2 [2, 3] | 2 [2, 3] | 2 [2, 3] |
| topic | 1.00 | 2 [2, 2] | 3 [3, 3] | 3 [3, 4] | 3 [3, 4] | 6 [5, 7] | 8 [7, 9] |

## transfer | feature=resid | probe=linear | metric=acc

| concept | acc@d0 (best layer) | L0 | L9 | L19 | L28 | L38 | L47 |
|---|---|---|---|---|---|---|---|
| fact_city | 0.94 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 5 [4, 6] | 5 [4, 6] |
| fact_binding | 0.47 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [1, 3] | 5 [3, 7] | 4 [3, 5] |
| fact_number | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 3 [3, 3] | 3 [2, 3] |
| sentiment | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 3 [2, 3] | 4 [3, 5] |
| opinion | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 3] | 2 [2, 2] |
| topic | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 3 [3, 4] | 5 [4, 6] |

## per_distance | feature=resid | probe=mlp | metric=acc

| concept | acc@d0 (best layer) | L0 | L9 | L19 | L28 | L38 | L47 |
|---|---|---|---|---|---|---|---|
| fact_city | 0.93 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 3 [3, 4] | 3 [3, 3] |
| fact_binding | 0.47 | 2 [2, 2] | 2 [2, 2] | 2 [2, 3] | n/d | 2 [2, 2] | 2 [2, 3] |
| fact_number | 0.99 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] |
| sentiment | 0.99 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 3] |
| opinion | 1.00 | 2 [1, 4] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] |
| topic | 1.00 | 2 [2, 2] | 3 [3, 3] | 4 [3, 4] | 3 [3, 4] | 6 [5, 7] | 9 [7, 10] |

## transfer | feature=resid | probe=mlp | metric=acc

| concept | acc@d0 (best layer) | L0 | L9 | L19 | L28 | L38 | L47 |
|---|---|---|---|---|---|---|---|
| fact_city | 0.93 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 5 [4, 6] | 5 [4, 6] |
| fact_binding | 0.47 | 2 [2, 2] | 2 [2, 3] | 2 [2, 3] | n/d | 6 [4, 9] | 4 [3, 5] |
| fact_number | 0.99 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 3 [3, 4] | 3 [2, 3] |
| sentiment | 0.99 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 3 [3, 4] | 4 [3, 4] |
| opinion | 1.00 | 3 [2, 6] | 2 [2, 3] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 3] |
| topic | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 4 [4, 5] | 5 [5, 6] |

## per_distance | feature=ssm | probe=linear | metric=acc

| concept | acc@d0 (best layer) | L0 | L9 | L19 | L28 | L38 | L47 |
|---|---|---|---|---|---|---|---|
| fact_city | 1.00 | 11 [10, 11] | 3 [3, 3] | 88 [75, 101] | 2 [2, 3] | 5 [5, 6] | 4 [4, 5] |
| fact_binding | 0.51 | 14 [11, 18] | 3 [3, 4] | 73 [54, 107] | 2 [2, 3] | 4 [3, 5] | 3 [3, 4] |
| fact_number | 1.00 | 12 [11, 13] | 2 [2, 3] | 262 [233, 296] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] |
| sentiment | 1.00 | 31 [27, 34] | 9 [6, 10] | 517 [446, 632] | 59 [54, 68] | 18 [15, 21] | 12 [11, 13] |
| opinion | 1.00 | 10 [8, 13] | 3 [3, 4] | 316 [250, 381] | 58 [53, 67] | 7 [5, 8] | 3 [3, 4] |
| topic | 1.00 | 92 [86, 97] | 54 [51, 59] | >4096 | 94 [86, 101] | 109 [99, 120] | 43 [41, 45] |

## transfer | feature=ssm | probe=linear | metric=acc

| concept | acc@d0 (best layer) | L0 | L9 | L19 | L28 | L38 | L47 |
|---|---|---|---|---|---|---|---|
| fact_city | 1.00 | 2 [2, 2] | 2 [2, 3] | 29 [25, 34] | 3 [3, 3] | 3 [3, 3] | 5 [4, 6] |
| fact_binding | 0.51 | 4 [3, 6] | 3 [2, 3] | 18 [14, 27] | 2 [2, 3] | 2 [2, 3] | 3 [3, 4] |
| fact_number | 1.00 | 2 [2, 2] | 2 [2, 2] | 14 [12, 18] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] |
| sentiment | 1.00 | 2 [2, 3] | 4 [3, 4] | 33 [26, 46] | 2 [2, 2] | 3 [3, 4] | 4 [3, 5] |
| opinion | 1.00 | 2 [2, 2] | 2 [2, 3] | 2 [2, 3] | 2 [2, 2] | 3 [2, 3] | 3 [2, 3] |
| topic | 1.00 | 3 [2, 3] | 6 [5, 8] | 1739 [1513, 2087] | 5 [4, 6] | 5 [4, 5] | 8 [7, 9] |

## per_distance | feature=ssm | probe=mlp | metric=acc

| concept | acc@d0 (best layer) | L0 | L9 | L19 | L28 | L38 | L47 |
|---|---|---|---|---|---|---|---|
| fact_city | 1.00 | 10 [9, 10] | 3 [3, 3] | 74 [60, 96] | 2 [2, 3] | 5 [4, 6] | 4 [4, 5] |
| fact_binding | 0.88 | 4 [4, 5] | 3 [2, 3] | 47 [31, 67] | 2 [2, 3] | 3 [3, 4] | 3 [2, 3] |
| fact_number | 1.00 | 10 [9, 11] | 2 [2, 3] | 229 [204, 268] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] |
| sentiment | 1.00 | 23 [21, 26] | 7 [6, 9] | 411 [366, 467] | 52 [46, 61] | 12 [11, 13] | 10 [9, 10] |
| opinion | 1.00 | 8 [6, 9] | 3 [2, 3] | 229 [185, 292] | 50 [46, 55] | 4 [3, 5] | 2 [2, 3] |
| topic | 1.00 | 85 [79, 90] | 51 [48, 55] | 3456 [3028, >4096] | 88 [82, 94] | 94 [87, 102] | 36 [34, 38] |

## transfer | feature=ssm | probe=mlp | metric=acc

| concept | acc@d0 (best layer) | L0 | L9 | L19 | L28 | L38 | L47 |
|---|---|---|---|---|---|---|---|
| fact_city | 1.00 | 2 [2, 2] | 2 [2, 2] | 20 [17, 23] | 3 [3, 3] | 3 [3, 3] | 5 [4, 6] |
| fact_binding | 0.88 | 3 [2, 3] | 2 [2, 3] | 13 [10, 17] | 3 [2, 3] | 2 [2, 3] | 4 [3, 5] |
| fact_number | 1.00 | 2 [2, 2] | 2 [2, 2] | 8 [7, 10] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] |
| sentiment | 1.00 | 2 [2, 3] | 4 [3, 5] | 28 [23, 36] | 2 [2, 2] | 4 [3, 4] | 5 [4, 7] |
| opinion | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 3] | 2 [2, 2] | 3 [2, 3] | 2 [2, 3] |
| topic | 1.00 | 3 [2, 3] | 6 [5, 7] | 1639 [1359, 2088] | 6 [5, 7] | 4 [3, 4] | 8 [7, 9] |

## Headline (SSM state, linear probe, median over layers)

- **fact_number**: 2 tokens
- **fact_binding**: 4 tokens
- **fact_city**: 5 tokens
- **opinion**: 8 tokens
- **sentiment**: 24 tokens
- **topic**: 93 tokens
