# Memory half-life summary: `mamba-370m-hf`

Half-life = tokens of distractor after which decodability falls to half its d=0 level (chance-corrected accuracy). 95% bootstrap CI over examples in brackets. `>4096` = never fell below half within the tested range; `n/d` = not decodable even at d=0.

## behavioral_cal | feature=- | probe=- | metric=acc

| concept | acc@d0 (best layer) | L-1 |
|---|---|---|
| fact_city | 0.98 | 582 [492, 664] |
| fact_binding | 0.60 | 379 [260, 531] |
| fact_number | 1.00 | 1201 [1122, 1270] |
| sentiment | 0.99 | 478 [382, 591] |
| opinion | 0.68 | 64 [7, 314] |
| topic | 0.56 | 51 [42, 60] |

## behavioral_raw | feature=- | probe=- | metric=acc

| concept | acc@d0 (best layer) | L-1 |
|---|---|---|
| fact_city | 0.99 | 294 [252, 337] |
| fact_binding | 0.70 | 117 [80, 161] |
| fact_number | 1.00 | 825 [762, 893] |
| sentiment | 0.75 | 384 [221, 647] |
| opinion | 0.51 | n/d |
| topic | 0.25 | n/d |

## per_distance | feature=resid | probe=linear | metric=acc

| concept | acc@d0 (best layer) | L0 | L9 | L19 | L28 | L38 | L47 |
|---|---|---|---|---|---|---|---|
| fact_city | 0.95 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 3] | 3 [2, 3] |
| fact_binding | 0.47 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [1, 3] | 2 [2, 2] | 2 [2, 2] |
| fact_number | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] |
| sentiment | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 3] | 3 [2, 3] | 3 [3, 4] |
| opinion | 1.00 | 2 [2, 2] | 3 [2, 4] | 2 [2, 3] | 2 [2, 3] | 2 [2, 3] | 3 [2, 3] |
| topic | 1.00 | 2 [2, 2] | 2 [2, 3] | 3 [3, 3] | 3 [3, 4] | 4 [3, 4] | 9 [7, 10] |

## transfer | feature=resid | probe=linear | metric=acc

| concept | acc@d0 (best layer) | L0 | L9 | L19 | L28 | L38 | L47 |
|---|---|---|---|---|---|---|---|
| fact_city | 0.95 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 3 [3, 3] | 4 [3, 5] |
| fact_binding | 0.47 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [1, 2] | 3 [2, 3] | 4 [3, 6] |
| fact_number | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 3 [2, 3] |
| sentiment | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 3 [3, 4] | 3 [3, 4] |
| opinion | 1.00 | 2 [2, 2] | 2 [2, 3] | 2 [2, 2] | 2 [2, 2] | 3 [2, 3] | 2 [2, 3] |
| topic | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 3 [3, 3] | 6 [5, 7] |

## per_distance | feature=resid | probe=mlp | metric=acc

| concept | acc@d0 (best layer) | L0 | L9 | L19 | L28 | L38 | L47 |
|---|---|---|---|---|---|---|---|
| fact_city | 0.88 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 3] |
| fact_binding | 0.46 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | n/d | 2 [2, 2] | 2 [2, 2] |
| fact_number | 0.98 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] |
| sentiment | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 3] |
| opinion | 0.99 | 2 [2, 3] | 2 [2, 3] | 2 [2, 3] | 2 [2, 2] | 2 [2, 2] | 2 [2, 3] |
| topic | 1.00 | 2 [2, 2] | 2 [2, 3] | 3 [3, 3] | 4 [3, 4] | 4 [3, 4] | 9 [7, 10] |

## transfer | feature=resid | probe=mlp | metric=acc

| concept | acc@d0 (best layer) | L0 | L9 | L19 | L28 | L38 | L47 |
|---|---|---|---|---|---|---|---|
| fact_city | 0.88 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 3 [3, 3] | 4 [4, 5] |
| fact_binding | 0.46 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | n/d | 3 [2, 4] | 3 [3, 5] |
| fact_number | 0.98 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 3] | 3 [2, 3] |
| sentiment | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 3 [3, 4] | 3 [3, 4] |
| opinion | 0.99 | 2 [1, 2] | 2 [2, 4] | 2 [2, 3] | 2 [2, 2] | 3 [2, 3] | 2 [2, 3] |
| topic | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 3 [3, 3] | 6 [5, 8] |

## per_distance | feature=ssm | probe=linear | metric=acc

| concept | acc@d0 (best layer) | L0 | L9 | L19 | L28 | L38 | L47 |
|---|---|---|---|---|---|---|---|
| fact_city | 1.00 | 8 [7, 9] | 3 [3, 3] | 24 [21, 27] | 17 [15, 19] | 3 [3, 3] | 3 [3, 3] |
| fact_binding | 0.67 | 6 [4, 8] | 3 [2, 3] | 13 [10, 19] | 8 [6, 10] | 2 [2, 3] | 3 [3, 4] |
| fact_number | 1.00 | 3 [3, 3] | 2 [2, 3] | 20 [17, 22] | 25 [22, 29] | 2 [2, 2] | 2 [2, 2] |
| sentiment | 1.00 | 11 [9, 13] | 8 [6, 9] | 25 [22, 29] | 436 [389, 503] | 24 [22, 27] | 11 [10, 13] |
| opinion | 1.00 | 3 [2, 3] | 2 [2, 3] | 5 [4, 7] | 363 [334, 396] | 10 [9, 11] | 3 [3, 4] |
| topic | 1.00 | 32 [30, 35] | 77 [72, 81] | 253 [225, 275] | 441 [412, 474] | 79 [71, 86] | 40 [37, 42] |

## transfer | feature=ssm | probe=linear | metric=acc

| concept | acc@d0 (best layer) | L0 | L9 | L19 | L28 | L38 | L47 |
|---|---|---|---|---|---|---|---|
| fact_city | 1.00 | 2 [2, 2] | 2 [2, 3] | 3 [3, 4] | 8 [7, 9] | 3 [3, 3] | 4 [3, 4] |
| fact_binding | 0.67 | 2 [2, 3] | 2 [2, 3] | 3 [2, 3] | 4 [4, 5] | 2 [2, 3] | 3 [3, 4] |
| fact_number | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 5 [4, 5] | 2 [2, 2] | 2 [2, 3] |
| sentiment | 1.00 | 2 [2, 2] | 2 [2, 2] | 3 [3, 4] | 27 [24, 35] | 3 [2, 3] | 5 [4, 6] |
| opinion | 1.00 | 2 [2, 2] | 2 [2, 2] | 3 [2, 3] | 21 [14, 33] | 3 [2, 3] | 2 [2, 3] |
| topic | 1.00 | 2 [2, 2] | 8 [7, 9] | 13 [12, 16] | 67 [59, 76] | 6 [5, 7] | 9 [8, 11] |

## per_distance | feature=ssm | probe=mlp | metric=acc

| concept | acc@d0 (best layer) | L0 | L9 | L19 | L28 | L38 | L47 |
|---|---|---|---|---|---|---|---|
| fact_city | 1.00 | 5 [4, 6] | 3 [3, 3] | 24 [21, 27] | 16 [14, 18] | 3 [2, 3] | 3 [2, 3] |
| fact_binding | 0.91 | 2 [2, 3] | 3 [2, 3] | 12 [8, 18] | 5 [4, 6] | 2 [2, 2] | 2 [2, 3] |
| fact_number | 1.00 | 2 [2, 3] | 2 [2, 2] | 18 [15, 20] | 25 [22, 28] | 2 [2, 2] | 2 [2, 2] |
| sentiment | 1.00 | 5 [4, 7] | 5 [4, 6] | 23 [20, 27] | 351 [319, 395] | 21 [19, 22] | 9 [8, 10] |
| opinion | 1.00 | 2 [2, 2] | 2 [2, 3] | 4 [3, 5] | 305 [282, 330] | 8 [6, 9] | 3 [2, 3] |
| topic | 1.00 | 26 [25, 28] | 69 [63, 74] | 226 [197, 265] | 404 [376, 435] | 69 [61, 76] | 36 [33, 38] |

## transfer | feature=ssm | probe=mlp | metric=acc

| concept | acc@d0 (best layer) | L0 | L9 | L19 | L28 | L38 | L47 |
|---|---|---|---|---|---|---|---|
| fact_city | 1.00 | 2 [2, 2] | 2 [2, 3] | 4 [4, 5] | 7 [6, 8] | 3 [3, 3] | 4 [3, 4] |
| fact_binding | 0.91 | 2 [2, 2] | 2 [2, 3] | 3 [2, 3] | 4 [3, 4] | 2 [2, 3] | 3 [3, 4] |
| fact_number | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 4 [4, 5] | 2 [2, 2] | 2 [2, 3] |
| sentiment | 1.00 | 2 [2, 3] | 2 [2, 2] | 3 [3, 4] | 50 [40, 65] | 2 [2, 2] | 5 [4, 6] |
| opinion | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 3] | 15 [11, 23] | 3 [2, 3] | 2 [2, 3] |
| topic | 1.00 | 2 [2, 2] | 10 [9, 11] | 11 [10, 12] | 59 [52, 68] | 5 [5, 7] | 9 [8, 10] |

## Headline (SSM state, linear probe, median over layers)

- **fact_number**: 3 tokens
- **opinion**: 4 tokens
- **fact_binding**: 4 tokens
- **fact_city**: 6 tokens
- **sentiment**: 18 tokens
- **topic**: 78 tokens
