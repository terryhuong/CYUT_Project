# Noise augmentation comparison

Noise std: baseline=0.008; candidate=0.004

Protocol and OOF identities matched. Differences are percentage points.

| Metric | Baseline | Candidate | Difference (pp) |
|---|---:|---:|---:|
| accuracy | 81.18% | 80.94% | -0.24 |
| macro_f1 | 77.80% | 77.18% | -0.62 |

| Fold | Baseline | Candidate | Difference (pp) |
|---|---:|---:|---:|
| 1 | 84.02% | 84.82% | +0.80 |
| 2 | 73.35% | 72.95% | -0.39 |
| 3 | 78.30% | 78.06% | -0.24 |
| 4 | 85.94% | 85.59% | -0.36 |
| 5 | 84.70% | 83.68% | -1.02 |

Wrong -> correct: 510; correct -> wrong: 549.

Development recording-session CV, not an unseen-signer test. Confirm with additional matched seeds and reserved new recordings.
