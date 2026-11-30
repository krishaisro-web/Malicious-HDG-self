# Baseline Model Evaluation (Identical Splits)
*Evaluated across 5 seeded splits (mean ± std)*

| Model | ROC-AUC | F1 Score | PR-AUC |
|---|---|---|---|
| `tfidf_logreg_e2ld` | 0.9144 ± 0.0022 | 0.5912 ± 0.0067 | 0.6692 ± 0.0062 |
| `xgboost_tabular` | 0.9402 ± 0.0004 | 0.6488 ± 0.0011 | 0.6975 ± 0.0029 |
| `xgboost_tabular_lexical` | 0.9657 ± 0.0003 | 0.7360 ± 0.0036 | 0.8289 ± 0.0014 |
| `single_feat_length` | 0.5176 ± 0.0021 | 0.2084 ± 0.0005 | 0.1078 ± 0.0005 |
| `single_feat_no_ip` | 0.5369 ± 0.0018 | 0.1982 ± 0.0000 | 0.1188 ± 0.0005 |
| `mlp_no_edges` | 0.8571 ± 0.0056 | 0.4799 ± 0.0124 | 0.4664 ± 0.0137 |

> **Note**: All metrics represent multi-seed evaluations. Never report single best seed.
