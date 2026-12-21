# BIND Response Policy Zone (RPZ) Rule Emission Summary

## Policy Configuration
- **Generated At**: `2026-12-18T06:42:12.364239+00:00`
- **Model Checkpoint**: `gnn_sage_random_seed_42.pt` (sage)
- **Operational Target FPR**: `0.10%`
- **Calibrated Threshold**: `0.9806`
- **Calibration Negatives**: `61163`
- **Independent Certification Negatives**: `61164`
- **Observed False Positives on Holdout**: `44`
- **Realized Certification FPR**: `0.072%`
- **95% Confidence Upper Bound on Population FPR**: `0.10%`
- **Statistical Evidence Certification**: `CERTIFIED (Independent Verification Holdout)`
- **Total Evaluated Domains**: `137450`
- **Rules Emitted**: `7656`
- **Estimated Blocking Rate**: `5.57%`
- **RPZ Output File**: `malicious_domains.rpz`

## Statistical Assumptions & Operational Limitations
> [!IMPORTANT]
> **Assumptions Underlying 95% Confidence Guarantee**:
> 1. **Exchangeability & Independence**: The statistical upper bound assumes that queries within the certification holdout are independent, identically distributed Bernoulli observations drawn from the operational traffic distribution.
> 2. **Distributional Drift**: Graph topological shifts, registrar rotation campaigns, or sudden DNS fast-flux bursts may alter benign-negative scores over time. Regular rolling recalibration is required.
> 3. **Holdout Independence**: Certification was executed on an unseen 50% split of validation negatives distinct from the calibration set, ensuring the reported confidence interval accounts for threshold selection variance.

## Distribution by Malware Family
| Malware Family | Blocked Domains | Percentage |
|:---|:---:|:---:|
| unknown | 5122 | 66.9% |
| QakBot | 1106 | 14.4% |
| Cobalt Strike | 303 | 4.0% |
| Prometei | 206 | 2.7% |
| CryptBot | 177 | 2.3% |
| IcedID | 132 | 1.7% |
| Vidar | 121 | 1.6% |
| Chrysaor | 82 | 1.1% |
| Astaroth | 40 | 0.5% |
| Nanocore RAT | 29 | 0.4% |

## Distribution by Threat Feed Source
| Feed Source | Blocked Domains | Percentage |
|:---|:---:|:---:|
| ThreatFox | 2480 | 32.4% |
| Steven Black | 2313 | 30.2% |
| The Firebog | 1178 | 15.4% |
| Github | 1124 | 14.7% |
| MISP | 251 | 3.3% |
| URLhaus | 160 | 2.1% |
| Spam404 | 64 | 0.8% |
| data/cisco_umbrella_year_filtered_domains.csv | 61 | 0.8% |
| ../../virus-total/finished_collections/benign_groundtruth2312.txt | 13 | 0.2% |
| data/alexa.csv | 12 | 0.2% |
