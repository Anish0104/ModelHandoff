# Banking77 carry-over test

**Verdict: fail.** The blend never reached random's best score.

- Reference: random at 1400 examples, 83.31%
- The blend did not reach it at any size
- Random's own saving under the same rule: 0% (reaches the target at 1400; larger sizes that miss it: none)

## Accuracy

Mean ± standard deviation, with each seed in brackets.

| Training examples | Random | 25% failures |
|---|---|---|
| 336 | 52.44 ± 2.71 (49.64, 52.60, 55.06) | 47.75 ± 2.69 (44.64, 49.35, 49.25) |
| 480 | 64.58 ± 2.50 (63.70, 62.63, 67.40) | 60.15 ± 2.42 (57.69, 60.23, 62.53) |
| 686 | 72.03 ± 0.93 (72.05, 71.10, 72.95) | 69.29 ± 2.01 (67.73, 68.57, 71.56) |
| 980 | 79.10 ± 0.55 (79.32, 78.47, 79.51) | 75.98 ± 0.84 (75.55, 75.45, 76.95) |
| 1400 | 83.31 ± 0.68 (83.80, 83.60, 82.53) | 81.33 ± 0.93 (80.42, 81.30, 82.27) |

Model A: 81.40 ± 0.27 (81.46, 81.62, 81.10)

## Labels used

- Random at its best size: 1400
- Blend: all 7274 pool 2 labels, because finding A's failures needs them
- Pool 1, to train A: 770. Tuning, for both arms: 770

A saving in training examples is not a saving in labeling.
