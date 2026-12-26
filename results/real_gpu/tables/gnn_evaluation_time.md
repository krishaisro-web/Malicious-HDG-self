# HeteroGNN Evaluation (TIME Split)
*Evaluated across 5 seeded runs (mean ± std)*

| Architecture | ROC-AUC | F1 Score | PR-AUC | TPR @ 0.1% FPR |
|---|---|---|---|---|
| `HeteroGNN (SAGE)` | 0.7066 ± 0.0585 | 0.0463 ± 0.0069 | 0.0290 ± 0.0050 | 0.2898 |
| `HeteroGNN (ATTN)` | 0.7494 ± 0.0380 | 0.0663 ± 0.0045 | 0.0348 ± 0.0055 | 0.0814 |

## Paired Hypothesis Testing (Across All Seeds)
### Comparison: `sage_vs_attn`
- **Pooled Exact McNemar Statistic (min(b,c))**: 43732.0 (p = 0.0)
- **Pooled Paired Bootstrap AUC Difference**: -0.0135 (95% CI: [-0.0173, -0.0093], p = 0.0)

