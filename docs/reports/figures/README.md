# Figures Index — Malicious-HDG Technical Report

This directory holds all architecture diagrams and evaluation charts embedded in `Malicious_HDG_Final_Report_Revised.docx` / `.pdf` and `Malicious_HDG_1pager_PPT.pptx` / `.pdf`.

## Directory Layout

- `./` — Architecture and methodology diagram PNGs (Figures 1 to 7). Kept at the top level so links inside `Malicious_HDG_Final_Report.md` remain valid.
- `mermaid_sources/` — Editable Mermaid (`.mmd`) definitions corresponding to `fig1` through `fig7`. Note: `fig6` and `fig7` PNGs are rendered directly via high-resolution rounded-card plotting for readability at A4 width; their `.mmd` files remain as synced structural references.
- `results/` — Evaluation output charts (Figures 8 to 13) and the compact summary chart used in the 1-slide presentation.

## Architecture and Methodology Diagrams (Top Level)

| Report Figure | PNG File | Source Definition | Description |
| :--- | :--- | :--- | :--- |
| Figure 1 | `fig1_detection_paradigm.png` | `mermaid_sources/fig1_detection_paradigm.mmd` | Isolated single-view inspection vs Malicious-HDG relational infrastructure defence. |
| Figure 2 | `fig3_pipeline_lifecycle.png` | `mermaid_sources/fig3_pipeline_lifecycle.mmd` | Twelve-stage execution pipeline separating December 2026 production, CPU-only serving and November 2026 reference stages. |
| Figure 3 | `fig2_hin_schema.png` | `mermaid_sources/fig2_hin_schema.mmd` | Verified dual-tier Heterogeneous Information Network schema (`2,768,929` nodes, `11,642,748` edges, 16 relation types). |
| Figure 4 | `fig4_model_architecture.png` | `mermaid_sources/fig4_model_architecture.mmd` | End-to-end `HeteroGNN` architecture (character encoders, typed message passing, `CompletenessGate` and Stage 04e refinement). |
| Figure 5 | `fig7_architectural_evolution.png` | `mermaid_sources/fig7_architectural_evolution.mmd` | Progression by date and experiment stage from the 30k baseline through the December 2026 run and pending re-runs. |
| Figure 6 | `fig5_splits_and_leakage.png` | `mermaid_sources/fig5_splits_and_leakage.mmd` | Four disjoint partitioning protocols, isolation guards and parallel 50/50 calibration vs certification flow. |
| Figure 7 | `fig6_serving_attack_rpz.png` | `mermaid_sources/fig6_serving_attack_rpz.mmd` | Stage 06 MintA stress test, Stage 07 CPU ego-subgraph serving and Stage 10 fail-closed BIND RPZ emission. |

## Evaluation Output Charts (`results/`)

| Report Figure | PNG File | Source Run | Description |
| :--- | :--- | :--- | :--- |
| Figure 8 | `results/fig08_random_benchmarks.png` | December 2026 production | Random-split comparison across 11 key models (ROC-AUC and malware caught at <= 0.1% FPR, five-seed mean). |
| Figure 9 | `results/fig09_fpr_safety_check.png` | December 2026 production | Per-seed false-positive safety check showing observed FPR (dot) and 95% exact Clopper-Pearson upper bound (end cap) against the 0.10% limit. |
| Figure 10 | `results/fig10_temporal_and_splits.png` | November 2026 reference | Monthly class coverage (seven single-class months around December 2023) and cross-split ROC-AUC with per-split malware prevalence. |
| Figure 11 | `results/fig11_cpu_latency.png` | 21 December 2026 | Single-query CPU latency breakdown across all five bounded budgets (`[5, 2]` to `[30, 20]`) and log-scale comparison against unconstrained 2-hop traversal with P95 tail markers. |
| Figure 12 | `results/fig12_minta_attack.png` | November 2026 reference | Clean, attacked (no guard) and `GNNGuard` F1 scores across MintA perturbation budgets `k = 1, 2, 5, 10`. |
| Figure 13 | `results/fig13_ablation_impact.png` | November 2026 reference | Change in ROC-AUC relative to `full_sage` (`0.9788`, 30 epochs, five seeds) with Holm-Bonferroni significance highlighting. |
| 1-Slide PPT | `results/ppt_summary_benchmarks.png` | December 2026 production | Compact projection-friendly ROC-AUC and TPR@0.1% FPR bar chart used on the one-slide summary. |
