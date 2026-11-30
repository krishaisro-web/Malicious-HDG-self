# HeteroGNN Evaluation (GROUP Split)
*Evaluated across 5 seeded runs (mean ± std)*

| Architecture | ROC-AUC | F1 Score | PR-AUC | TPR @ 0.1% FPR |
|---|---|---|---|---|
| `HeteroGNN (SAGE)` | 0.9114 ± 0.0237 | 0.5060 ± 0.1134 | 0.7017 ± 0.0656 | 0.0310 |
| `HeteroGNN (ATTN)` | 0.8861 ± 0.0172 | 0.6157 ± 0.0762 | 0.6692 ± 0.0605 | 0.1281 |

## Paired Hypothesis Testing (Across All Seeds)
### Comparison: `sage_vs_attn`
- **Pooled Exact McNemar Statistic (min(b,c))**: 30988.0 (p = 0.0009944261555220712)
- **Pooled Paired Bootstrap AUC Difference**: 0.0238 (95% CI: [0.0226, 0.0249], p = 0.0)

