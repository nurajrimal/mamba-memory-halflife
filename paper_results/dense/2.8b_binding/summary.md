# Memory half-life summary: `mamba-2.8b-hf`

Half-life = tokens of distractor after which decodability falls to half its d=0 level (chance-corrected accuracy). 95% bootstrap CI over examples in brackets. `>4096` = never fell below half within the tested range; `n/d` = not decodable even at d=0.

## behavioral_cal | feature=- | probe=- | metric=acc

| concept | acc@d0 (best layer) | L-1 |
|---|---|---|
| fact_binding | 0.73 | 1321 [1128, 1501] |

## behavioral_raw | feature=- | probe=- | metric=acc

| concept | acc@d0 (best layer) | L-1 |
|---|---|---|
| fact_binding | 0.89 | 577 [475, 735] |

## per_distance | feature=ssm | probe=linear | metric=acc

| concept | acc@d0 (best layer) | L19 | L22 | L25 | L28 | L31 | L35 | L38 | L41 | L44 |
|---|---|---|---|---|---|---|---|---|---|---|
| fact_binding | 0.54 | 2 [2, 3] | 4 [3, 5] | 2 [2, 3] | 24 [18, 32] | 4 [3, 5] | 9 [7, 13] | 2 [2, 3] | 84 [58, 134] | 21 [15, 29] |

## transfer | feature=ssm | probe=linear | metric=acc

| concept | acc@d0 (best layer) | L19 | L22 | L25 | L28 | L31 | L35 | L38 | L41 | L44 |
|---|---|---|---|---|---|---|---|---|---|---|
| fact_binding | 0.54 | 2 [2, 3] | 3 [3, 4] | 2 [2, 3] | 17 [12, 22] | 2 [2, 3] | 6 [5, 9] | 2 [2, 3] | 140 [95, 182] | 14 [11, 18] |

## Headline (SSM state, linear probe, median over layers)

- **fact_binding**: 4 tokens
