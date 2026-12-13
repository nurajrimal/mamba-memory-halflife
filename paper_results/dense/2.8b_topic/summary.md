# Memory half-life summary: `mamba-2.8b-hf`

Half-life = tokens of distractor after which decodability falls to half its d=0 level (chance-corrected accuracy). 95% bootstrap CI over examples in brackets. `>4096` = never fell below half within the tested range; `n/d` = not decodable even at d=0.

## behavioral_cal | feature=- | probe=- | metric=acc

| concept | acc@d0 (best layer) | L-1 |
|---|---|---|
| topic | 0.27 | n/d |

## behavioral_raw | feature=- | probe=- | metric=acc

| concept | acc@d0 (best layer) | L-1 |
|---|---|---|
| topic | 0.22 | n/d |

## per_distance | feature=ssm | probe=linear | metric=acc

| concept | acc@d0 (best layer) | L19 | L22 | L25 | L28 | L31 | L35 | L38 | L41 | L44 |
|---|---|---|---|---|---|---|---|---|---|---|
| topic | 1.00 | 50 [48, 52] | 553 [492, 620] | 90 [85, 95] | >4096 | 900 [764, 1071] | 1208 [1053, 1362] | 114 [104, 128] | 3980 [3413, >4096] | 1582 [1442, 1758] |

## transfer | feature=ssm | probe=linear | metric=acc

| concept | acc@d0 (best layer) | L19 | L22 | L25 | L28 | L31 | L35 | L38 | L41 | L44 |
|---|---|---|---|---|---|---|---|---|---|---|
| topic | 1.00 | 8 [7, 9] | 35 [31, 39] | 4 [4, 5] | 285 [240, 342] | 15 [14, 17] | 63 [56, 74] | 4 [4, 5] | 972 [810, 1198] | 109 [94, 129] |

## Headline (SSM state, linear probe, median over layers)

- **topic**: 900 tokens
