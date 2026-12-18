# Baseline Model Evaluation (Identical Splits)
*Evaluated across 5 seeded splits (mean ± std)*

| Model | ROC-AUC | F1 Score | PR-AUC |
|---|---|---|---|
| `tfidf_logreg_e2ld` | 0.9144 ± 0.0022 | 0.5912 ± 0.0067 | 0.6692 ± 0.0062 |
| `xgboost_tabular` | 0.9404 ± 0.0003 | 0.6494 ± 0.0013 | 0.6978 ± 0.0018 |
| `xgboost_tabular_lexical` | 0.9656 ± 0.0005 | 0.7376 ± 0.0029 | 0.8279 ± 0.0025 |
| `single_feat_length` | 0.5176 ± 0.0021 | 0.2084 ± 0.0005 | 0.1078 ± 0.0005 |
| `single_feat_no_ip` | 0.5369 ± 0.0018 | 0.1982 ± 0.0000 | 0.1188 ± 0.0005 |
| `1d_cnn_dga` | 0.9388 ± 0.0016 | 0.6371 ± 0.0029 | 0.7287 ± 0.0057 |
| `mlp_no_edges` | 0.8602 ± 0.0069 | 0.4797 ± 0.0183 | 0.4714 ± 0.0300 |
| `gba_label_prop` | 0.9193 ± 0.0009 | 0.5252 ± 0.0039 | 0.6424 ± 0.0032 |
| `svd_mf_embed` | 0.6672 ± 0.0073 | 0.2389 ± 0.0019 | 0.2193 ± 0.0040 |
| `mantis_bipartite` | 0.8983 ± 0.0050 | 0.5561 ± 0.0194 | 0.5344 ± 0.0133 |
| `hindom_metapath` | 0.9300 ± 0.0098 | 0.6363 ± 0.0315 | 0.6764 ± 0.0272 |

> **Note**: All metrics represent multi-seed evaluations. Never report single best seed.
