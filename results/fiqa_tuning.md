# FiQA Fusion Weight Sweep & Generalization Analysis

To prevent data leakage, fusion weights were swept across `[0.0, 0.5]` on the **FiQA DEV split**.
The optimal hyperparameter was selected based on dev nDCG@10, and evaluated strictly once on the **TEST split**.

## 1. DEV Split Sweep Results
| BM25 Weight | Dense Weight | nDCG@10 | Recall@10 | MRR@10 |
|---|---|---|---|---|
| 0.00 | 1.00 | 0.4094 | 0.4767 | 0.4880 |
| 0.05 | 0.95 | 0.4113 | 0.4757 | 0.4902 |
| 0.10 | 0.90 | 0.4153 | 0.4785 | 0.4962 |
| 0.15 | 0.85 | 0.4174 | 0.4841 | 0.4955 |
| 0.20 | 0.80 | 0.4197 | 0.4850 | 0.4995 |
| 0.25 | 0.75 | 0.4212 🏆 (Best) | 0.4872 | 0.5004 |
| 0.30 | 0.70 | 0.4204 | 0.4878 | 0.4968 |
| 0.35 | 0.65 | 0.4088 | 0.4821 | 0.4816 |
| 0.40 | 0.60 | 0.4045 | 0.4835 | 0.4767 |
| 0.45 | 0.55 | 0.3898 | 0.4702 | 0.4594 |
| 0.50 | 0.50 | 0.3727 | 0.4554 | 0.4374 |

## 2. TEST Split Generalization (Optimal Weights: BM25 0.25 / Dense 0.75)
| Metric | Pure Dense (Baseline) | Tuned Hybrid | Delta (Gain) | 95% Confidence Interval | p-value (two-sided) | Statistically Significant (p < 0.05)? |
|---|---|---|---|---|---|---|
| ndcg@10 | 0.4035 | 0.4087 | +0.0052 | [-0.0022, +0.0126] | 0.1564 | No |
| recall@10 | 0.4639 | 0.4690 | +0.0052 | [-0.0059, +0.0165] | 0.3684 | No |
| mrr@10 | 0.4879 | 0.4891 | +0.0012 | [-0.0094, +0.0121] | 0.8228 | No |

## 3. Engineering Conclusion
- **Hyperparameter Selection:** On the dev set, the optimal balance was BM25 = 0.25 / Dense = 0.75.
- **Generalization to Test:** On the test set, the tuned hybrid yielded an nDCG delta of +0.0052 with p = 0.1564.
