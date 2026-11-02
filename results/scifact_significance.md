# SciFact Statistical Significance Analysis (10,000 Paired Bootstrap Resamples)

Non-parametric paired bootstrap test comparing retrieval systems across all 300 test queries.

### hybrid_weighted vs dense
| Metric | Baseline Mean | Candidate Mean | Delta (Gain) | 95% Confidence Interval | p-value (two-sided) | Significant (p<0.05)? |
|---|---|---|---|---|---|---|
| ndcg@10 | 0.7127 | 0.7248 | +0.0121 | [-0.0010, +0.0258] | 0.0676 | No |
| recall@10 | 0.8362 | 0.8412 | +0.0050 | [-0.0133, +0.0233] | 0.6620 | No |
| mrr@10 | 0.6822 | 0.6936 | +0.0114 | [-0.0055, +0.0289] | 0.1810 | No |

### hybrid_weighted vs hybrid_rrf
| Metric | Baseline Mean | Candidate Mean | Delta (Gain) | 95% Confidence Interval | p-value (two-sided) | Significant (p<0.05)? |
|---|---|---|---|---|---|---|
| ndcg@10 | 0.7085 | 0.7248 | +0.0163 | [-0.0063, +0.0394] | 0.1570 | No |
| recall@10 | 0.8149 | 0.8412 | +0.0263 | [-0.0050, +0.0580] | 0.1044 | No |
| mrr@10 | 0.6804 | 0.6936 | +0.0132 | [-0.0116, +0.0385] | 0.2974 | No |

### hybrid_weighted vs bm25
| Metric | Baseline Mean | Candidate Mean | Delta (Gain) | 95% Confidence Interval | p-value (two-sided) | Significant (p<0.05)? |
|---|---|---|---|---|---|---|
| ndcg@10 | 0.6519 | 0.7248 | +0.0729 | [+0.0417, +0.1047] | 0.0000 | Yes (p < 0.05) |
| recall@10 | 0.7740 | 0.8412 | +0.0672 | [+0.0287, +0.1061] | 0.0010 | Yes (p < 0.05) |
| mrr@10 | 0.6186 | 0.6936 | +0.0750 | [+0.0406, +0.1100] | 0.0000 | Yes (p < 0.05) |

