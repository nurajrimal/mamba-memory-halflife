# Memory half-life summary: `mamba-1.4b-hf`

Half-life = tokens of distractor after which decodability falls to half its d=0 level (chance-corrected accuracy). 95% bootstrap CI over examples in brackets. `>4096` = never fell below half within the tested range; `n/d` = not decodable even at d=0.

## behavioral_cal | feature=- | probe=- | metric=acc

| concept | acc@d0 (best layer) | L-1 |
|---|---|---|
| fact_city | 0.99 | 563 [481, 634] |
| fact_number | 1.00 | 1543 [1448, 1650] |
| topic | 0.54 | 59 [42, 84] |

## behavioral_raw | feature=- | probe=- | metric=acc

| concept | acc@d0 (best layer) | L-1 |
|---|---|---|
| fact_city | 0.99 | 233 [200, 280] |
| fact_number | 1.00 | 995 [930, 1083] |
| topic | 0.38 | 154 [74, 281] |

## per_distance | feature=ssm | probe=linear | metric=acc

| concept | acc@d0 (best layer) | L14 | L17 | L19 | L22 | L25 | L28 | L31 | L34 |
|---|---|---|---|---|---|---|---|---|---|
| fact_city | 1.00 | 3 [3, 3] | 7 [6, 9] | 2 [2, 2] | 3 [2, 3] | 2 [2, 3] | 26 [24, 29] | 9 [8, 11] | 3 [2, 3] |
| fact_number | 1.00 | 3 [2, 3] | 5 [4, 5] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 155 [136, 173] | 80 [72, 90] | 2 [2, 2] |
| topic | 1.00 | 53 [50, 57] | 139 [124, 157] | 90 [85, 96] | 338 [308, 366] | 117 [107, 131] | 1771 [1570, 2048] | 1264 [1120, 1421] | 68 [62, 73] |

## transfer | feature=ssm | probe=linear | metric=acc

| concept | acc@d0 (best layer) | L14 | L17 | L19 | L22 | L25 | L28 | L31 | L34 |
|---|---|---|---|---|---|---|---|---|---|
| fact_city | 1.00 | 2 [2, 3] | 3 [3, 3] | 2 [2, 2] | 2 [2, 3] | 2 [2, 3] | 27 [24, 30] | 8 [7, 10] | 2 [2, 3] |
| fact_number | 1.00 | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 2 [2, 2] | 121 [108, 141] | 45 [36, 55] | 3 [2, 3] |
| topic | 1.00 | 9 [8, 10] | 11 [10, 12] | 5 [5, 7] | 6 [5, 7] | 7 [6, 9] | 200 [175, 235] | 68 [59, 86] | 8 [7, 9] |

## Headline (SSM state, linear probe, median over layers)

- **fact_number**: 2 tokens
- **fact_city**: 3 tokens
- **topic**: 128 tokens
