# Memory half-life summary: `mamba-2.8b-hf`

Half-life = tokens of distractor after which decodability falls to half its d=0 level (chance-corrected accuracy). 95% bootstrap CI over examples in brackets. `>4096` = never fell below half within the tested range; `n/d` = not decodable even at d=0.

## behavioral_cal | feature=- | probe=- | metric=acc

| concept | acc@d0 (best layer) | L-1 |
|---|---|---|
| sentiment | 1.00 | 823 [624, 1096] |
| opinion | 0.80 | 627 [233, 1161] |

## behavioral_raw | feature=- | probe=- | metric=acc

| concept | acc@d0 (best layer) | L-1 |
|---|---|---|
| sentiment | 0.99 | 378 [229, 660] |
| opinion | 0.51 | n/d |

## per_distance | feature=ssm | probe=linear | metric=acc

| concept | acc@d0 (best layer) | L19 | L22 | L25 | L28 | L31 | L35 | L38 | L41 | L44 |
|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 1.00 | 21 [19, 23] | 135 [115, 152] | 29 [27, 33] | 350 [294, 426] | 285 [249, 323] | 309 [276, 343] | 42 [37, 47] | 1151 [940, 1378] | 189 [149, 257] |
| opinion | 1.00 | 3 [3, 4] | 69 [57, 79] | 16 [14, 18] | 329 [252, 417] | 257 [226, 296] | 556 [474, 653] | 31 [28, 37] | 1828 [1506, 2436] | 240 [203, 292] |

## transfer | feature=ssm | probe=linear | metric=acc

| concept | acc@d0 (best layer) | L19 | L22 | L25 | L28 | L31 | L35 | L38 | L41 | L44 |
|---|---|---|---|---|---|---|---|---|---|---|
| sentiment | 1.00 | 2 [2, 3] | 13 [11, 17] | 7 [5, 9] | 75 [67, 85] | 12 [10, 14] | 33 [30, 41] | 6 [5, 8] | 459 [241, 730] | 48 [41, 57] |
| opinion | 1.00 | 3 [3, 4] | 11 [9, 13] | 3 [3, 4] | 31 [26, 40] | 15 [13, 18] | 22 [20, 25] | 4 [3, 5] | 537 [431, 736] | 44 [39, 50] |

## Headline (SSM state, linear probe, median over layers)

- **sentiment**: 189 tokens
- **opinion**: 240 tokens
