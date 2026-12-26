# HeteroGNN Evaluation (RANDOM Split)
*Evaluated across 5 seeded runs (mean ± std)*

| Architecture | ROC-AUC | F1 Score | PR-AUC | TPR @ 0.1% FPR |
|---|---|---|---|---|
| `HeteroGNN (SAGE)` | 0.9164 ± 0.0191 | 0.6239 ± 0.0385 | 0.6648 ± 0.0626 | 0.0681 |
| `HeteroGNN (ATTN)` | 0.9038 ± 0.0210 | 0.6054 ± 0.0213 | 0.6483 ± 0.0534 | 0.0834 |

## Paired Hypothesis Testing (Across All Seeds)
### Comparison: `sage_vs_attn`
- **Pooled Exact McNemar Statistic (min(b,c))**: 18936.0 (p = 3.880359989113424e-21)
- **Pooled Paired Bootstrap AUC Difference**: 0.0113 (95% CI: [0.0101, 0.0125], p = 0.0)

### Comparison: `sage_vs_xgboost`
- **Pooled Exact McNemar Statistic (min(b,c))**: 33001.0 (p = 2.9405380035804714e-170)
- **Pooled Paired Bootstrap AUC Difference**: -0.0661 (95% CI: [-0.0672, -0.065], p = 0.0)

