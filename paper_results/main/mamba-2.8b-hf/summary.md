# Memory half-life summary: `mamba-2.8b-hf`

Half-life = tokens of distractor after which decodability falls to half its d=0 level (chance-corrected accuracy). 95% bootstrap CI over examples in brackets. `>4096` = never fell below half within the tested range; `n/d` = not decodable even at d=0.

## behavioral_cal | feature=- | probe=- | metric=acc

| concept | acc@d0 (best layer) | L-1 |
|---|---|---|
| fact_city | 0.99 | 1395 [1246, 1564] |
| fact_binding | 0.73 | 1321 [1128, 1501] |
| fact_number | 1.00 | 2597 [2538, 2651] |
| sentiment | 1.00 | 827 [633, 1096] |
| opinion | 0.80 | 627 [233, 1161] |
| topic | 0.27 | n/d |

## behavioral_raw | feature=- | probe=- | metric=acc

| concept | acc@d0 (best layer) | L-1 |
|---|---|---|
| fact_city | 1.00 | 852 [721, 1017] |
| fact_binding | 0.89 | 577 [475, 735] |
| fact_number | 1.00 | 2281 [2199, 2372] |
| sentiment | 0.99 | 378 [229, 660] |
| opinion | 0.51 | n/d |
| topic | 0.22 | n/d |

## per_distance | feature=resid | probe=linear | metric=acc

| concept | acc@d0 (best layer) | L0 | L13 | L25 | L38 | L50 | L63 |
|---|---|---|---|---|---|---|---|
| fact_city | 0.98 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 3 [2, 3] | 3 [3, 4] |
| fact_binding | 0.52 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 3] | 2 [2, 3] | 2 [2, 3] |
| fact_number | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] |
| sentiment | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 3] | 2 [2, 3] | 2 [2, 3] | 3 [2, 3] |
| opinion | 1.00 | 2 [2, 3] | 3 [2, 3] | 2 [2, 3] | 2 [2, 3] | 2 [2, 3] | 2 [2, 3] |
| topic | 1.00 | 2 [2, 2] | 3 [3, 3] | 3 [3, 4] | 4 [3, 4] | 3 [3, 4] | 6 [5, 7] |

## transfer | feature=resid | probe=linear | metric=acc

| concept | acc@d0 (best layer) | L0 | L13 | L25 | L38 | L50 | L63 |
|---|---|---|---|---|---|---|---|
| fact_city | 0.98 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 3] | 4 [4, 5] | 5 [4, 6] |
| fact_binding | 0.52 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [1, 3] | 3 [2, 3] | 3 [3, 4] |
| fact_number | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 3 [3, 4] | 3 [2, 3] |
| sentiment | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 3] | 3 [3, 4] |
| opinion | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 3] | 3 [2, 3] |
| topic | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 3 [3, 3] | 4 [4, 5] |

## per_distance | feature=resid | probe=mlp | metric=acc

| concept | acc@d0 (best layer) | L0 | L13 | L25 | L38 | L50 | L63 |
|---|---|---|---|---|---|---|---|
| fact_city | 0.95 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 3 [3, 3] |
| fact_binding | 0.52 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [1, 3] | 2 [2, 2] | 2 [2, 2] |
| fact_number | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] |
| sentiment | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] |
| opinion | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] |
| topic | 1.00 | 2 [2, 2] | 3 [3, 3] | 3 [3, 4] | 4 [3, 4] | 4 [3, 4] | 6 [5, 7] |

## transfer | feature=resid | probe=mlp | metric=acc

| concept | acc@d0 (best layer) | L0 | L13 | L25 | L38 | L50 | L63 |
|---|---|---|---|---|---|---|---|
| fact_city | 0.95 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 3] | 4 [4, 5] | 5 [4, 6] |
| fact_binding | 0.52 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [1, 3] | 3 [2, 3] | 3 [3, 4] |
| fact_number | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 3 [3, 4] | 3 [2, 3] |
| sentiment | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 3 [2, 3] | 3 [3, 3] |
| opinion | 1.00 | 2 [2, 3] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 3] | 2 [2, 3] |
| topic | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 3 [3, 3] | 4 [4, 5] |

## per_distance | feature=ssm | probe=linear | metric=acc

| concept | acc@d0 (best layer) | L0 | L13 | L25 | L38 | L50 | L63 |
|---|---|---|---|---|---|---|---|
| fact_city | 1.00 | 3 [3, 4] | 6 [5, 8] | 4 [3, 4] | 2 [2, 3] | 3 [3, 4] | 4 [3, 4] |
| fact_binding | 0.55 | 4 [3, 5] | 5 [4, 7] | 2 [2, 3] | 2 [2, 3] | 3 [2, 3] | 3 [2, 3] |
| fact_number | 1.00 | 2 [2, 3] | 6 [5, 8] | 3 [2, 3] | 2 [2, 2] | 2 [2, 3] | 2 [2, 2] |
| sentiment | 1.00 | 13 [12, 15] | 10 [9, 12] | 29 [27, 33] | 42 [37, 47] | 21 [19, 25] | 11 [11, 12] |
| opinion | 1.00 | 3 [2, 3] | 3 [3, 4] | 16 [14, 18] | 31 [28, 37] | 9 [8, 10] | 3 [3, 4] |
| topic | 1.00 | 48 [45, 52] | 45 [43, 47] | 92 [86, 97] | 114 [104, 128] | 49 [47, 52] | 31 [29, 33] |

## transfer | feature=ssm | probe=linear | metric=acc

| concept | acc@d0 (best layer) | L0 | L13 | L25 | L38 | L50 | L63 |
|---|---|---|---|---|---|---|---|
| fact_city | 1.00 | 2 [2, 2] | 4 [3, 4] | 2 [2, 2] | 2 [2, 3] | 5 [4, 6] | 3 [3, 3] |
| fact_binding | 0.55 | 3 [2, 3] | 3 [2, 3] | 2 [2, 3] | 2 [2, 3] | 3 [3, 4] | 3 [2, 3] |
| fact_number | 1.00 | 2 [2, 2] | 2 [2, 3] | 3 [2, 3] | 2 [2, 2] | 2 [2, 3] | 2 [2, 2] |
| sentiment | 1.00 | 2 [2, 2] | 5 [4, 6] | 7 [5, 9] | 6 [5, 8] | 5 [4, 7] | 4 [3, 5] |
| opinion | 1.00 | 2 [2, 2] | 3 [2, 3] | 3 [3, 4] | 4 [3, 5] | 3 [3, 4] | 2 [2, 3] |
| topic | 1.00 | 2 [2, 2] | 8 [7, 9] | 4 [4, 5] | 4 [4, 5] | 4 [4, 5] | 4 [4, 5] |

## per_distance | feature=ssm | probe=mlp | metric=acc

| concept | acc@d0 (best layer) | L0 | L13 | L25 | L38 | L50 | L63 |
|---|---|---|---|---|---|---|---|
| fact_city | 1.00 | 3 [3, 3] | 5 [5, 6] | 3 [3, 4] | 2 [2, 3] | 3 [3, 4] | 4 [3, 4] |
| fact_binding | 0.89 | 2 [2, 3] | 3 [3, 3] | 2 [2, 3] | 2 [2, 3] | 2 [2, 3] | 2 [2, 3] |
| fact_number | 1.00 | 2 [2, 2] | 5 [4, 5] | 2 [2, 3] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] |
| sentiment | 1.00 | 8 [6, 9] | 9 [7, 10] | 24 [22, 26] | 33 [29, 37] | 16 [15, 18] | 9 [8, 10] |
| opinion | 1.00 | 3 [2, 3] | 3 [2, 3] | 11 [10, 13] | 24 [22, 27] | 6 [5, 8] | 3 [2, 3] |
| topic | 1.00 | 39 [37, 43] | 42 [40, 44] | 81 [76, 85] | 93 [85, 103] | 43 [40, 45] | 27 [25, 28] |

## transfer | feature=ssm | probe=mlp | metric=acc

| concept | acc@d0 (best layer) | L0 | L13 | L25 | L38 | L50 | L63 |
|---|---|---|---|---|---|---|---|
| fact_city | 1.00 | 2 [2, 2] | 4 [3, 4] | 2 [2, 3] | 3 [2, 3] | 5 [4, 6] | 3 [3, 3] |
| fact_binding | 0.89 | 2 [2, 2] | 3 [2, 3] | 2 [2, 3] | 2 [2, 3] | 3 [3, 4] | 3 [2, 3] |
| fact_number | 1.00 | 2 [2, 2] | 2 [2, 3] | 2 [2, 3] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] |
| sentiment | 1.00 | 2 [2, 2] | 4 [3, 5] | 8 [6, 10] | 5 [4, 6] | 5 [4, 6] | 3 [2, 3] |
| opinion | 1.00 | 2 [2, 2] | 2 [2, 3] | 2 [2, 3] | 4 [3, 4] | 4 [3, 5] | 2 [2, 3] |
| topic | 1.00 | 2 [2, 3] | 9 [8, 10] | 4 [4, 5] | 4 [3, 5] | 4 [4, 5] | 4 [3, 4] |

## Headline (SSM state, linear probe, median over layers)

- **fact_number**: 2 tokens
- **fact_binding**: 3 tokens
- **fact_city**: 3 tokens
- **opinion**: 6 tokens
- **sentiment**: 17 tokens
- **topic**: 48 tokens
