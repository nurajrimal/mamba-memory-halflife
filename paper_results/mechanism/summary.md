# Mechanism tests: `mamba-130m-hf`

Half-lives in tokens. `>4096` = never fell to half; `n/d` = not decodable at d=0.

How to read it:
- **probe 25% → 50% → 100% keeps growing** → the concept is *buried*: more data reads it longer.
- **probe flat across data sizes, amplitude half-life about the same** → the signal has really *faded*.
- **amplitude half-life >> probe half-life** → the signal is still physically there but drowned by filler (low SNR).
- **query >> probe** → reading the question makes the concept readable again (question acts as a key).
- **behavioral >> everything** → the model retrieves it in a way none of these readouts see.

## Layer 9

| concept | probe 25% | probe 50% | probe 100% | amplitude | query | behavioral | SNR d=0 → d=1024 |
|---|---|---|---|---|---|---|---|
| fact_city | 3 | 5 | 5 | 7 | 49 | 479 | 1.8e-02 → 2.3e-06 |
| fact_binding | 3 | 3 | 5 | 8 | 28 | 663 | 1.2e-02 → 9.2e-07 |
| fact_number | 3 | 5 | 6 | 3 | 13 | 414 | 6.2e-02 → 6.6e-07 |
| sentiment | 49 | 69 | 102 | 11 | 145 | 152 | 5.6e-02 → 3.4e-06 |
| opinion | 18 | 31 | 47 | 27 | 43 | 54 | 1.5e-02 → 1.3e-06 |
| topic | 104 | 142 | 171 | 11 | 644 | 163 | 3.9e-01 → 2.7e-05 |

## Layer 14

| concept | probe 25% | probe 50% | probe 100% | amplitude | query | behavioral | SNR d=0 → d=1024 |
|---|---|---|---|---|---|---|---|
| fact_city | 121 | 140 | 160 | 11 | 42 | 479 | 6.2e-02 → 2.7e-05 |
| fact_binding | 62 | 89 | 126 | 16 | 37 | 663 | 2.1e-02 → 9.1e-06 |
| fact_number | 82 | 110 | 131 | 5 | 10 | 414 | 1.6e-01 → 1.3e-05 |
| sentiment | 262 | 410 | 575 | 12 | 1407 | 152 | 1.3e-01 → 9.0e-05 |
| opinion | 164 | 298 | 436 | 26 | 1027 | 54 | 2.6e-02 → 2.4e-05 |
| topic | 358 | 565 | 668 | 15 | 1020 | 163 | 3.1e-01 → 3.5e-04 |

## Layer 18

| concept | probe 25% | probe 50% | probe 100% | amplitude | query | behavioral | SNR d=0 → d=1024 |
|---|---|---|---|---|---|---|---|
| fact_city | 15 | 19 | 24 | 9 | 229 | 479 | 2.6e-02 → 1.7e-05 |
| fact_binding | 12 | 21 | 39 | 12 | 303 | 663 | 1.1e-02 → 8.7e-06 |
| fact_number | 98 | 118 | 142 | 7 | 382 | 414 | 1.3e-01 → 1.3e-04 |
| sentiment | 70 | 112 | 185 | 6 | 1018 | 152 | 5.1e-02 → 3.0e-05 |
| opinion | 33 | 54 | 86 | 10 | 513 | 54 | 6.5e-03 → 7.9e-06 |
| topic | 322 | 561 | 809 | 8 | 865 | 163 | 3.2e-01 → 1.7e-04 |
