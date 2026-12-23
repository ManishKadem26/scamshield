| System | Precision | Recall | F1 | False-positive rate | Recall at 1% FPR |
|---|---|---|---|---|---|
| Rules only | 97.8% | 59.8% (51.1%–66.9%) | 0.742 | 0.6% | 61.9% |
| ML only (TF-IDF + LR) | 92.5% | 94.6% (91.7%–96.9%) | 0.935 | 3.5% | 86.9% |
| **Combined** | 93.5% | 93.9% (90.9%–96.4%) | 0.937 | 3.0% | 86.0% |

Where each system is strong and weak:

| System | Indian scams caught | UK spam caught | Everyday chat flagged | Genuine Indian service SMS flagged | Genuine bank alerts flagged (separate probe) |
|---|---|---|---|---|---|
| Rules only | 79.5% | 17.7% | 0.0% | 5.7% | 7.7% |
| ML only (TF-IDF + LR) | 96.7% | 90.1% | 0.5% | 28.3% | 40.4% |
| **Combined** | 96.4% | 88.7% | 0.4% | 24.5% | 32.7% |

Combined confusion matrix: 416 scams caught, 27 missed, 29 genuine messages flagged, 934 passed.

Test set: 1406 messages (443 scam). Probe: 52 masked genuine bank and wallet alerts from a source never used in training. Brackets show the 95% bootstrap interval over near-duplicate groups.
