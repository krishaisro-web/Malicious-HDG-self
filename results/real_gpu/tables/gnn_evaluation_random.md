# HeteroGNN Evaluation (RANDOM Split)
*Evaluated across 5 seeded runs (mean ± std)*

| Architecture | ROC-AUC | F1 Score | PR-AUC | TPR @ 0.1% FPR |
|---|---|---|---|---|
| `HeteroGNN (SAGE)` | 0.9866 ± 0.0011 | 0.8374 ± 0.0079 | 0.9277 ± 0.0053 | 0.4946 |
| `HeteroGNN (ATTN)` | 0.9833 ± 0.0014 | 0.8247 ± 0.0090 | 0.9163 ± 0.0058 | 0.4907 |

## Paired Hypothesis Testing (Across All Seeds)
### Comparison: `sage_vs_attn`
- **Pooled Exact McNemar Statistic (min(b,c))**: 7023.0 (p = 1.472062335233891e-53)
- **Pooled Paired Bootstrap AUC Difference**: 0.0032 (95% CI: [0.003, 0.0034], p = 0.0)

### Comparison: `sage_vs_xgboost`
- **Pooled Exact McNemar Statistic (min(b,c))**: 10554.0 (p = 0.0)
- **Pooled Paired Bootstrap AUC Difference**: 0.0461 (95% CI: [0.0454, 0.0467], p = 0.0)

