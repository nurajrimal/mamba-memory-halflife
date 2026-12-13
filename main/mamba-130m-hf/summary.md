# Memory half-life summary: `mamba-130m-hf`

Half-life = tokens of distractor after which decodability falls to half its d=0 level (chance-corrected accuracy). 95% bootstrap CI over examples in brackets. `>4096` = never fell below half within the tested range; `n/d` = not decodable even at d=0.

## behavioral_cal | feature=- | probe=- | metric=acc

| concept | acc@d0 (best layer) | L-1 |
|---|---|---|
| fact_city | 0.99 | 492 [433, 554] |
| fact_binding | 0.50 | 512 [384, 724] |
| fact_number | 0.99 | 383 [337, 440] |
| sentiment | 0.78 | 215 [87, 446] |
| opinion | 0.56 | 100 [4, 724] |
| topic | 0.39 | 106 [49, 1286] |

## behavioral_raw | feature=- | probe=- | metric=acc

| concept | acc@d0 (best layer) | L-1 |
|---|---|---|
| fact_city | 0.99 | 223 [193, 257] |
| fact_binding | 0.50 | 308 [215, 450] |
| fact_number | 0.92 | 127 [110, 155] |
| sentiment | 0.60 | 5 [2, 14] |
| opinion | 0.53 | n/d |
| topic | 0.25 | n/d |

## per_distance | feature=resid | probe=linear | metric=acc

| concept | acc@d0 (best layer) | L0 | L5 | L9 | L14 | L18 | L23 |
|---|---|---|---|---|---|---|---|
| fact_city | 0.94 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 3 [3, 3] |
| fact_binding | 0.47 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 3] | 2 [1, 3] | 2 [2, 4] |
| fact_number | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] |
| sentiment | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 3] | 3 [2, 3] | 3 [3, 4] |
| opinion | 0.99 | 2 [2, 3] | 3 [2, 3] | 2 [2, 3] | 2 [2, 3] | 3 [2, 3] | 3 [2, 4] |
| topic | 1.00 | 2 [2, 2] | 3 [2, 3] | 3 [2, 3] | 4 [3, 4] | 5 [4, 6] | 12 [11, 13] |

## transfer | feature=resid | probe=linear | metric=acc

| concept | acc@d0 (best layer) | L0 | L5 | L9 | L14 | L18 | L23 |
|---|---|---|---|---|---|---|---|
| fact_city | 0.94 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 3] | 4 [3, 4] |
| fact_binding | 0.47 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [1, 2] | 2 [1, 3] | 4 [3, 6] |
| fact_number | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 3] |
| sentiment | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 3] | 2 [2, 2] | 3 [3, 4] |
| opinion | 0.99 | 2 [2, 2] | 2 [2, 3] | 2 [2, 3] | 2 [2, 2] | 2 [2, 2] | 3 [2, 3] |
| topic | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 3 [3, 3] | 4 [3, 4] | 6 [5, 8] |

## per_distance | feature=resid | probe=mlp | metric=acc

| concept | acc@d0 (best layer) | L0 | L5 | L9 | L14 | L18 | L23 |
|---|---|---|---|---|---|---|---|
| fact_city | 0.87 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 3 [3, 3] |
| fact_binding | 0.43 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [1, 3] | n/d | 2 [2, 3] |
| fact_number | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] |
| sentiment | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 3 [3, 4] |
| opinion | 0.98 | 2 [1, 3] | 2 [2, 3] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 3] |
| topic | 1.00 | 2 [2, 2] | 2 [2, 3] | 2 [2, 3] | 4 [3, 4] | 5 [4, 6] | 11 [10, 13] |

## transfer | feature=resid | probe=mlp | metric=acc

| concept | acc@d0 (best layer) | L0 | L5 | L9 | L14 | L18 | L23 |
|---|---|---|---|---|---|---|---|
| fact_city | 0.87 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 3] | 4 [4, 5] |
| fact_binding | 0.43 | 2 [2, 2] | 2 [2, 2] | 2 [2, 3] | 2 [1, 2] | n/d | 3 [2, 5] |
| fact_number | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 3 [2, 3] |
| sentiment | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 3] | 2 [2, 2] | 2 [2, 2] | 3 [3, 4] |
| opinion | 0.98 | 2 [1, 3] | 2 [2, 3] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 3 [2, 3] |
| topic | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 3 [3, 3] | 4 [4, 5] | 6 [5, 7] |

## per_distance | feature=ssm | probe=linear | metric=acc

| concept | acc@d0 (best layer) | L0 | L5 | L9 | L14 | L18 | L23 |
|---|---|---|---|---|---|---|---|
| fact_city | 1.00 | 3 [3, 3] | 3 [3, 3] | 2 [2, 2] | 16 [14, 18] | 3 [3, 4] | 3 [3, 4] |
| fact_binding | 0.54 | 3 [2, 4] | 3 [3, 4] | 2 [2, 2] | 6 [5, 9] | 3 [3, 4] | 2 [2, 3] |
| fact_number | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 7 [6, 9] | 10 [8, 11] | 2 [2, 2] |
| sentiment | 1.00 | 9 [7, 10] | 11 [10, 13] | 34 [29, 39] | 177 [149, 209] | 44 [38, 50] | 13 [12, 15] |
| opinion | 1.00 | 2 [2, 3] | 3 [2, 3] | 9 [7, 10] | 81 [72, 91] | 12 [10, 14] | 3 [3, 4] |
| topic | 1.00 | 34 [32, 37] | 76 [69, 81] | 66 [61, 71] | 263 [241, 280] | 160 [145, 175] | 34 [31, 37] |

## transfer | feature=ssm | probe=linear | metric=acc

| concept | acc@d0 (best layer) | L0 | L5 | L9 | L14 | L18 | L23 |
|---|---|---|---|---|---|---|---|
| fact_city | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 4 [3, 4] | 3 [3, 3] | 3 [3, 3] |
| fact_binding | 0.54 | 2 [2, 2] | 2 [2, 2] | 2 [2, 3] | 3 [2, 3] | 2 [2, 3] | 3 [2, 3] |
| fact_number | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 3] | 2 [2, 2] |
| sentiment | 1.00 | 2 [2, 2] | 3 [3, 4] | 4 [3, 5] | 3 [2, 3] | 3 [3, 4] | 4 [3, 4] |
| opinion | 1.00 | 2 [2, 2] | 2 [2, 3] | 2 [2, 3] | 2 [2, 2] | 2 [2, 3] | 2 [2, 3] |
| topic | 1.00 | 2 [2, 2] | 15 [13, 17] | 5 [4, 6] | 14 [12, 16] | 3 [3, 3] | 11 [10, 13] |

## per_distance | feature=ssm | probe=mlp | metric=acc

| concept | acc@d0 (best layer) | L0 | L5 | L9 | L14 | L18 | L23 |
|---|---|---|---|---|---|---|---|
| fact_city | 1.00 | 2 [2, 2] | 3 [3, 3] | 2 [2, 2] | 15 [13, 17] | 3 [3, 4] | 3 [3, 3] |
| fact_binding | 0.79 | 2 [2, 2] | 2 [2, 3] | 2 [2, 2] | 6 [4, 8] | 3 [2, 3] | 2 [2, 3] |
| fact_number | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 7 [6, 8] | 9 [7, 10] | 2 [2, 2] |
| sentiment | 1.00 | 5 [4, 6] | 9 [8, 11] | 25 [22, 30] | 152 [127, 173] | 39 [33, 44] | 10 [9, 11] |
| opinion | 1.00 | 2 [2, 2] | 3 [2, 3] | 6 [5, 7] | 73 [65, 82] | 10 [8, 11] | 3 [2, 3] |
| topic | 1.00 | 29 [27, 32] | 73 [67, 78] | 64 [58, 69] | 250 [227, 270] | 158 [142, 174] | 32 [29, 35] |

## transfer | feature=ssm | probe=mlp | metric=acc

| concept | acc@d0 (best layer) | L0 | L5 | L9 | L14 | L18 | L23 |
|---|---|---|---|---|---|---|---|
| fact_city | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 3 [3, 4] | 3 [3, 3] | 3 [3, 3] |
| fact_binding | 0.79 | 2 [2, 2] | 2 [2, 3] | 2 [2, 3] | 3 [2, 3] | 2 [2, 3] | 3 [2, 3] |
| fact_number | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 3] | 2 [2, 3] |
| sentiment | 1.00 | 2 [2, 2] | 4 [3, 4] | 4 [3, 5] | 2 [2, 3] | 3 [3, 4] | 4 [3, 4] |
| opinion | 1.00 | 2 [2, 2] | 3 [2, 3] | 3 [3, 4] | 2 [2, 2] | 2 [2, 2] | 2 [2, 3] |
| topic | 1.00 | 2 [2, 2] | 13 [11, 16] | 6 [5, 8] | 15 [13, 18] | 3 [2, 3] | 12 [10, 13] |

## Headline (SSM state, linear probe, median over layers)

- **fact_number**: 2 tokens
- **fact_binding**: 3 tokens
- **fact_city**: 3 tokens
- **opinion**: 6 tokens
- **sentiment**: 23 tokens
- **topic**: 71 tokens
