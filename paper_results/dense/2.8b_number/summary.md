# Memory half-life summary: `mamba-2.8b-hf`

Half-life = tokens of distractor after which decodability falls to half its d=0 level (chance-corrected accuracy). 95% bootstrap CI over examples in brackets. `>4096` = never fell below half within the tested range; `n/d` = not decodable even at d=0.

## behavioral_cal | feature=- | probe=- | metric=acc

| concept | acc@d0 (best layer) | L-1 |
|---|---|---|
| fact_number | 1.00 | 2597 [2538, 2651] |

## behavioral_raw | feature=- | probe=- | metric=acc

| concept | acc@d0 (best layer) | L-1 |
|---|---|---|
| fact_number | 1.00 | 2281 [2199, 2372] |

## per_distance | feature=ssm | probe=linear | metric=acc

| concept | acc@d0 (best layer) | L19 | L22 | L25 | L28 | L31 | L35 | L38 | L41 | L44 |
|---|---|---|---|---|---|---|---|---|---|---|
| fact_number | 1.00 | 2 [2, 3] | 3 [3, 3] | 3 [2, 3] | 53 [48, 59] | 3 [3, 4] | 6 [5, 7] | 2 [2, 2] | 284 [245, 332] | 55 [48, 65] |

## transfer | feature=ssm | probe=linear | metric=acc

| concept | acc@d0 (best layer) | L19 | L22 | L25 | L28 | L31 | L35 | L38 | L41 | L44 |
|---|---|---|---|---|---|---|---|---|---|---|
| fact_number | 1.00 | 2 [2, 2] | 2 [2, 2] | 3 [2, 3] | 28 [24, 31] | 3 [3, 4] | 8 [6, 9] | 2 [2, 2] | 158 [138, 176] | 47 [41, 54] |

## Headline (SSM state, linear probe, median over layers)

- **fact_number**: 3 tokens
