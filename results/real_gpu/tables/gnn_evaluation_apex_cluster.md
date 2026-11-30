# HeteroGNN Evaluation (APEX_CLUSTER Split)
*Evaluated across 5 seeded runs (mean ± std)*

| Architecture | ROC-AUC | F1 Score | PR-AUC | TPR @ 0.1% FPR |
|---|---|---|---|---|
| `HeteroGNN (SAGE)` | 0.9060 ± 0.0270 | 0.6102 ± 0.0505 | 0.6375 ± 0.0787 | 0.0944 |
| `HeteroGNN (ATTN)` | 0.8828 ± 0.0362 | 0.5722 ± 0.0614 | 0.6046 ± 0.0890 | 0.1517 |

## Paired Hypothesis Testing (Across All Seeds)
### Comparison: `sage_vs_attn`
- **Pooled Exact McNemar Statistic (min(b,c))**: 17773.0 (p = 0.0)
- **Pooled Paired Bootstrap AUC Difference**: -0.0053 (95% CI: [-0.0065, -0.0041], p = 0.0)

