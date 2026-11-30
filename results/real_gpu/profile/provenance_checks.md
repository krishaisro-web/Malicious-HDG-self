# Provenance, Collection Shortcut, and Infrastructure Connectivity Audit

## 1. Benign Source Disparity (Umbrella vs CESNET)
- **ROC-AUC**: 0.9289
- **Interpretation**: High source divergence (AUC > 0.80)

## 2. Cross-Source Generalization Transfer
- **Primary Malware Feed**: ThreatFox
- **XGBoost Transfer ROC-AUC**: 0.7525
- **TF-IDF Transfer ROC-AUC**: 0.5883
- **HeteroGNN Transfer ROC-AUC**: 0.5366

## 3. Feature Sensitivity (Missingness / Null-rate Removal)
- **Full Model AUC**: 0.9467
- **No-Null-Rate AUC**: 0.9454
- **AUC Delta**: -0.0013 (Robust to missingness features)

## 4. Graph Infrastructure Reuse Connectivity Audit
| Relation | Overall Share Degree >= 2 | Malware Share Degree >= 2 | Benign Share Degree >= 2 | Shared Nodes |
|---|---|---|---|---|
| `resolves_to` | 40.9% | 49.8% | 39.8% | 137155 |
| `uses_ns` | 46.3% | 73.9% | 42.8% | 51941 |
| `registered_by` | 37.3% | 72.3% | 33.0% | 3282 |
| `uses_cert` | 44.9% | 20.9% | 47.9% | 55812 |

