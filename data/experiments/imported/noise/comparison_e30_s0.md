# Noise augmentation comparison

Noise std: baseline=0.008; candidate=0.004

Protocol and OOF identities matched. Differences are percentage points.

| Metric | Baseline | Candidate | Difference (pp) |
|---|---:|---:|---:|
| accuracy | 80.61% | 80.79% | +0.18 |
| macro_f1 | 76.78% | 77.21% | +0.44 |

| Fold | Baseline | Candidate | Difference (pp) |
|---|---:|---:|---:|
| 1 | 83.99% | 82.44% | -1.54 |
| 2 | 71.71% | 71.74% | +0.03 |
| 3 | 77.77% | 77.65% | -0.12 |
| 4 | 86.99% | 87.31% | +0.33 |
| 5 | 82.92% | 85.20% | +2.28 |

Wrong -> correct: 474; correct -> wrong: 445.

Development recording-session CV, not an unseen-signer test. Confirm with additional matched seeds and reserved new recordings.
