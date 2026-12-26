<div align="center">

# Malicious-HDG
### Heterogeneous Graph-Based Malicious Domain Detection & Certified DNS Firewall Output

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/PyG-2.5%2B-green.svg)](https://pyg.org/)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-lightgrey.svg)](LICENSE)
[![Dataset: CC--BY 4.0](https://img.shields.io/badge/Dataset-CC--BY%204.0-informational.svg)](https://creativecommons.org/licenses/by/4.0/)

<p>
  <a href="#problem-statement--motivation">Problem</a> •
  <a href="#dataset-information--provenance">Dataset</a> •
  <a href="#approach-graph-schema--architecture">Approach</a> •
  <a href="#experimental-results">Results</a> •
  <a href="#quick-start--reproduction">Quick Start</a> •
  <a href="#documentation--deliverables">Docs</a> •
  <a href="#citation">Citation</a>
</p>

</div>

---

## Abstract

**Malicious-HDG** is a leak-free, end-to-end heterogeneous graph neural network (GNN) framework for detecting malicious internet domains directly from **DNS, RDAP and X.509 TLS infrastructure** and emitting fail-closed **BIND Response Policy Zone (RPZ)** blocking rules. Using the full **Zenodo DomainRadar v2** dataset (`931,153` raw records deduplicated to **`916,326` unique FQDNs**, **`2,768,929` nodes** and **`11,642,748` edges** across **16 relation types**), our dual-tier `fqdn -> apex_domain` model (`SHetGCN`) achieves **`0.9866 ± 0.0011` ROC-AUC** and **`49.46%` recall at `0.063%` realised FPR** (`+0.0461` AUC over tabular XGBoost, `p < 0.001`). With cosine edge pruning (`SAGE_GUARD`), clean ROC-AUC reaches **`0.9872`** and recall reaches **`50.28%`**. On an independent certification holdout of `61,164` benign domains, Stage 10 emits **`7,656` BIND RPZ rules** with an exact 95% Clopper-Pearson upper bound of **`0.097%`**. Bounded `[5, 2]` single-query CPU ego-subgraph inference runs in **`7.65 ms` mean (`18.26 ms` P95)** without a GPU (`87×` faster than unconstrained 2-hop traversal).

<p align="center">
  <img src="docs/reports/figures/fig3_pipeline_lifecycle.png" alt="Malicious-HDG 12-stage pipeline lifecycle" width="92%">
</p>

---

## Table of Contents

1. [Problem Statement & Motivation](#problem-statement--motivation)
2. [Project Scope & Objectives (O1–O5)](#project-scope--objectives-o1o5)
3. [Dataset Information & Provenance](#dataset-information--provenance)
4. [Approach, Graph Schema & Architecture](#approach-graph-schema--architecture)
5. [Experimental Results](#experimental-results)
   - [Random-Split Benchmarks (All 14 Models)](#1-random-split-benchmarks-december-2026-5-seeds)
   - [O1 Low-FPR Safety Check & BIND RPZ Emission](#2-o1-low-fpr-safety-check--certified-bind-rpz-december-2026)
   - [O2 Cross-Split Generalisation & Temporal Validity](#3-o2-cross-split-generalisation--temporal-validity-november-2026)
   - [O4 CPU-Only Inference Latency & Pareto Frontier](#4-o4-cpu-only-inference-latency--pareto-frontier-21-december-2026)
   - [O5 Adversarial Structural Evasion (MintA)](#5-o5-adversarial-structural-evasion--minta-november-2026)
   - [Controlled Ablations](#6-controlled-ablations-november-2026-30-epochs-5-seeds)
6. [Limitations & Honest Negative Findings](#limitations--honest-negative-findings)
7. [Setup & Installation](#setup--installation)
8. [Quick Start & Reproduction](#quick-start--reproduction)
9. [Repository Structure](#repository-structure)
10. [Documentation & Deliverables](#documentation--deliverables)
11. [Future Work](#future-work)
12. [Citation](#citation)
13. [License & Attribution](#license--attribution)

---

## Problem Statement & Motivation

Every network connection begins with a **DNS lookup** before application traffic leaves a host, making a recursive DNS resolver an ideal chokepoint for early blocking. However, existing defences face three structural gaps:

1. **Static blocklists lag new attacks:** Newly registered malicious domains often stay active for 24–72 hours before feed ingestion and propagation.
2. **Isolated lexical classifiers miss infrastructure context:** String-only models inspect spelling alone, missing readable phishing lures and compromised subdomains on legitimate parents.
3. **Naive graph ML leaks and fails operational bounds:** Random splits leak sibling subdomains sharing a parent `apex_domain`, `0.50` probability thresholds generate excessive false blocks at enterprise scale and unbounded 2-hop lookups stall on high-degree mega-hubs (e.g., CDN IPs and shared registrars).

<p align="center">
  <img src="docs/reports/figures/fig1_detection_paradigm.png" alt="Isolated inspection vs relational infrastructure defence" width="95%">
</p>

**Malicious-HDG** addresses all three gaps by linking domains through shared DNS, RDAP and TLS infrastructure while enforcing zero-leakage partitioning, strict FP32 numerical precision, exact Clopper-Pearson false-positive certification and bounded CPU-only serving.

---

## Project Scope & Objectives (O1–O5)

### Scope Boundaries

| In Scope | Out of Scope |
| :--- | :--- |
| Binary detection of real-world **malware infrastructure domains** vs benign domains using ThreatFox, URLhaus, Firebog, MISP, Umbrella and CESNET | **DGArchive** or synthetic algorithmic DGA wordlists |
| Dual-tier heterogeneous infrastructure graphs (`fqdn -> apex_domain -> infra`), multi-modal node features and character CNN encoding | Payload inspection, packet capture (PCAP), HTTP body scraping or active scanning |
| Strict leak-free evaluation across random, temporal, bipartite group and apex-cluster splits with multi-seed statistical testing | Unverified single-seed cherry-picked scores or mixed CPU/GPU paired tests |
| Commodity CPU-only bounded ego-subgraph inference and fail-closed BIND RPZ emission (`CNAME .`) | Live production DNS resolver cutover or shadow-DNS trial |

### Operational Objectives (O1–O5)

> **Cross-run provenance:** Training and evaluation code is identical between runs apart from pre-indexed tensor feature lookup in `src/hdg/eval/latency.py`. Objectives **O1, O3 and O4** report the **December 2026 production run**; **O2, O5**, ablations, stop rules and streaming audits report the complete **November 2026 reference run**. Exact file-level mapping is in [`results/real_gpu/README.md`](results/real_gpu/README.md).

| Objective | Success Criterion | Key Evidence | Status | Run |
| :--- | :--- | :--- | :---: | :---: |
| **O1: Low-FPR Operation** | Certified FPR ≤ `0.1%` with non-trivial TPR | `SAGE` `49.46%` TPR @ `0.063%` FPR; RPZ `44 / 61,164` (`0.072%`, 95% CP upper `0.097%`, `7,656` rules) | **MET** | Dec 2026 |
| **O2: Temporal Generalisation** | F1 drop ≤ `0.10` on `T -> T+1` | 7 of 8 months single-class; sole mixed month `2023-12` (`1.43%` prev.) drops AUC to `0.7066` | **NOT MET** | Nov 2026 |
| **O3: AUROC Superiority** | Significant gain over tabular XGBoost (`p < 0.05`) | `SAGE` `0.9866` vs `xgboost_tabular` `0.9404` (`+0.0461` AUC, `p < 0.001`) | **MET** | Dec 2026 |
| **O4: CPU Latency Budget** | Per-query CPU inference `< 50 ms` | `7.65 ms` mean / `18.26 ms` P95 (`[5, 2]`, `BS = 1`, `T = 1`, 50 queries; `87×` faster than full 2-hop) | **MET** | Dec 2026 |
| **O5: Adversarial Robustness** | ≥ `70%` recovery under MintA attack | Attack raised undefended F1 (`0.8025 -> 0.8499` at `k = 2`); `attack_results.json` logs `0.0` FPR | **INCONCLUSIVE** | Nov 2026 |

---

## Dataset Information & Provenance

**Malicious-HDG** operates on the real-world **Zenodo DomainRadar v2** dataset with **natural class balance preserved** (`benign_ratio: null`).

- **Publication:** Hranický, R., et al., *"DomainRadar: A Large-Scale Multi-Modal Dataset of Malicious and Benign Domains"*, *Data in Brief*, 2025. DOI: [10.1016/j.dib.2025.112062](https://doi.org/10.1016/j.dib.2025.112062)
- **Zenodo Record:** [10.5281/zenodo.14332167](https://doi.org/10.5281/zenodo.14332167) (License: [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/))
- **Raw Data Policy:** Raw JSON files are **not** redistributed in this repository; download them using `tools/download_dataset.py` or place them under `data/raw/zenodo/`.

### Corpus Breakdown

| Raw File | Role | Raw Rows | Notes |
| :--- | :--- | :---: | :--- |
| `malware.json` | Malicious (`label = 1`) | `100,809` | ThreatFox, Steven Black, The Firebog, MISP, URLhaus, Spam404 and community lists |
| `benign_umbrella.json` | Benign (`label = 0`) | `368,956` | Cisco Umbrella Top 1M |
| `benign_cesnet.json` | Benign (`label = 0`) | `461,388` | CESNET research network traffic *(paper cites `461,338`)* |
| **Deduplicated Total** | **Unique FQDNs** | **`916,326`** | **`100,809` malware / `815,517` benign (`11.00%` prevalence, `8.09:1` ratio)** |

*(Cross-class domain collisions and records without valid timestamps are dropped during streaming `ijson` ingestion.)*

### Monthly Class Coverage (`streaming_eval.json`)

Only **one** of eight calendar months contains both classes, which explains why multi-month rolling-origin continual learning is blocked (`BLOCKED_INSUFFICIENT_DATA`):

| Month | Total Records | Malware | Benign | Status |
| :---: | :---: | :---: | :---: | :---: |
| `2022-12` | `49,414` | `0` | `49,414` | Single-class only |
| `2023-02` | `319,542` | `0` | `319,542` | Single-class only |
| `2023-07` | `37,829` | `37,829` | `0` | Single-class only |
| `2023-11` | `25,998` | `25,998` | `0` | Single-class only |
| **`2023-12`** | **`453,032`** | **`6,471`** | **`446,561`** | **Sole mixed month (`1.43%` malware)** |
| `2024-01` | `132` | `132` | `0` | Single-class only |
| `2024-02` | `2,447` | `2,447` | `0` | Single-class only |
| `2024-03` | `27,932` | `27,932` | `0` | Single-class only |

---

## Approach, Graph Schema & Architecture

### 1. Dual-Tier Heterogeneous Information Network (HIN)

Collapsing subdomains to their `e2LD` discards ~428k hostnames and masks abused free-hosting subdomains. Malicious-HDG instead preserves full FQDNs as a **two-tier graph** (`fqdn -> apex_domain -> infrastructure`):

<p align="center">
  <img src="docs/reports/figures/fig2_hin_schema.png" alt="Verified dual-tier HIN schema" width="95%">
</p>

| Node Type | Verified Count | Key Attributes / Role |
| :--- | :---: | :--- |
| `fqdn` | `916,326` | Classified target nodes; DNS, RDAP, TLS, lexical stats + TLD-stripped `uint8` ASCII |
| `apex_domain` | `503,132` | Parent e2LD tier (`16D` features); prevents sibling subdomain leakage |
| `ip` | `789,958` | `A`/`AAAA` resolved IPs (glue IPs kept separate on `ns_ip`) |
| `certificate` | `383,565` | First non-root leaf X.509 certificate (`is_root == False`; CN or co-issuance hash) |
| `nameserver` | `154,978` | Authoritative NS delegations + hop-1 `NS -> ASN` shortcuts |
| `asn` | `15,486` | BGP autonomous system routing origins (`as_org`, `network_address`, `prefix_len`) |
| `registrar` | `5,484` | Domain registrar entities from RDAP |
| **Total** | **`2,768,929` nodes** | **`11,642,748` edges across `16` directed relation types** *(static VRAM: `0.6609 GiB`)* |

### 2. Model Variants & Training Architecture (`src/hdg/models/hetero_gnn.py`)

<p align="center">
  <img src="docs/reports/figures/fig4_model_architecture.png" alt="End-to-end HeteroGNN architecture" width="95%">
</p>

- **Encoders:** Node-type linear projections, `CharCNN` over TLD-stripped `uint8` domain strings and lexical projection (`Dom-BERT-Lite` character transformer exists as an optional disabled flag in `configs/default.yaml`).
- **Backbone Variants:**
  - **`sage` (`SHetGCN`):** 2-layer sigmoid-gated relational `GraphSAGE` with inverse-infrastructure-frequency (IIF) weighting and hub gating.
  - **`attn`:** 2-layer 4-head relational `HGTConv` attention.
  - **`sage_guard`:** Relational `GNNGuard` defence pruning low-similarity edges (`cos < 0.1`) with a learnable layer memory gate `beta`.
- **Fusion & Loss:** `CompletenessGate` handles missing RDAP/TLS/IP modalities; trained under **strict FP32** (`allow_tf32 = False`, zero BF16/FP16 AMP) using **Focal Loss** (`gamma = 2.0`, `alpha = 0.75`), temperature scaling and early stopping on validation ROC-AUC.
- **Stage 04e Refinement (Optional):** CVaR partial-AUC fine-tuning and `EmbeddingXGBStacker` evaluated against pre-committed stop rules in [`docs/analysis_plan.md`](docs/analysis_plan.md).

### 3. Zero-Leakage Validation & Fail-Closed Certification

<p align="center">
  <img src="docs/reports/figures/fig5_splits_and_leakage.png" alt="Four disjoint splits and 50/50 certification flow" width="95%">
</p>

- **Disjoint Partitioning (`DataSplits.assert_disjoint()`):**
  - `random` (70/15/15, 5 seeds; `137,450` test domains/seed) — optimistic upper bound.
  - `time` (chronological holdout masking future edges; supports `sourced_on` and RDAP `t_reg`).
  - `group` (hub-pruned bipartite connected components assigned by greedy bin packing).
  - `apex_cluster` (all `fqdn` subdomains sharing an `apex_domain` stay in the same split).
- **Isolation Guards:** Vectorized edge masking drops test-domain edges from message passing; `TrainOnlyStandardizer` fits mean/SD on train only; IIF weights and registrar entropy are train-only.
- **Fail-Closed RPZ Gate (Stage 10):** Validation negatives are split 50/50 into disjoint calibration (`cal_indices`, `61,163`) and certification (`cert_indices`, `61,164`) sets. Rules (`<domain> CNAME .`, `$TTL 300`) are emitted **only** if the exact 95% Clopper-Pearson upper bound stays ≤ `0.100%`; otherwise any stale RPZ file is removed and 0 rules are written.

---

## Experimental Results

### 1. Random-Split Benchmarks (December 2026, 5 Seeds)

<p align="center">
  <img src="docs/reports/figures/results/fig08_random_benchmarks.png" alt="December 2026 random-split benchmark comparison" width="95%">
</p>

| Category | Model | ROC-AUC | F1 Score | PR-AUC | TPR @ 0.1% FPR |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Defended GNN** | **`SAGE_GUARD`** | **`0.9872 ± 0.0009`** | **`0.8402`** | **`0.9301`** | **`50.28% ± 1.18%`** |
| **Proposed GNN** | **`HeteroGNN (SAGE / SHetGCN)`** | **`0.9866 ± 0.0011`** | **`0.8374 ± 0.0079`** | **`0.9277 ± 0.0053`** | **`49.46%`** |
| Attention GNN | `HeteroGNN (ATTN / HGTConv)` | `0.9833 ± 0.0014` | `0.8247 ± 0.0090` | `0.9163 ± 0.0058` | `49.07%` |
| Tabular + Lexical | `xgboost_tabular_lexical` | `0.9656 ± 0.0005` | `0.7376 ± 0.0029` | `0.8279 ± 0.0025` | `24.88%` |
| Tabular Only | `xgboost_tabular` | `0.9404 ± 0.0003` | `0.6494 ± 0.0013` | `0.6978 ± 0.0018` | `12.74%` |
| Deep Sequence | `1d_cnn_dga` | `0.9388 ± 0.0016` | `0.6371 ± 0.0029` | `0.7287 ± 0.0057` | `17.84%` |
| Graph Baseline | `hindom_metapath` | `0.9300 ± 0.0098` | `0.6363 ± 0.0315` | `0.6764 ± 0.0272` | `8.14%` |
| Label Prop. | `gba_label_prop` | `0.9193 ± 0.0009` | `0.5252 ± 0.0039` | `0.6424 ± 0.0032` | `22.75%` |
| Lexical Linear | `tfidf_logreg_e2ld` | `0.9144 ± 0.0022` | `0.5912 ± 0.0067` | `0.6692 ± 0.0062` | `13.67%` |
| Bipartite GNN | `mantis_bipartite` | `0.8983 ± 0.0050` | `0.5561 ± 0.0194` | `0.5344 ± 0.0133` | `2.56%` |
| Isolated Neural | `mlp_no_edges` | `0.8602 ± 0.0069` | `0.4797 ± 0.0183` | `0.4714 ± 0.0300` | `1.88%` |
| Matrix Factor. | `svd_mf_embed` | `0.6672 ± 0.0073` | `0.2389 ± 0.0019` | `0.2193 ± 0.0040` | — |
| Shortcut Probe | `single_feat_no_ip` | `0.5369 ± 0.0018` | `0.1982 ± 0.0000` | `0.1188 ± 0.0005` | — |
| Shortcut Probe | `single_feat_length` | `0.5176 ± 0.0021` | `0.2084 ± 0.0005` | `0.1078 ± 0.0005` | — |

- **Paired Hypothesis Tests (pooled across 5 seeds):**
  - `SAGE` vs `xgboost_tabular`: `ΔAUC = +0.0461` (95% CI `[0.0454, 0.0467]`, `p = 0.0`; exact McNemar `min(b,c) = 10,554`).
  - `SAGE` vs `ATTN`: `ΔAUC = +0.0032` (95% CI `[0.0030, 0.0034]`, `p = 0.0`; exact McNemar `min(b,c) = 7,023`).

### 2. O1 Low-FPR Safety Check & Certified BIND RPZ (December 2026)

<p align="center">
  <img src="docs/reports/figures/results/fig09_fpr_safety_check.png" alt="Per-seed exact Clopper-Pearson 95% upper bound check" width="95%">
</p>

- **All 5 `SAGE` seeds** pass (max 2-sided upper `0.093%`) and **all 5 `SAGE_GUARD` seeds** pass (max `0.092%`).
- **`ATTN` seed 777 fails** the exact 95% confidence bound (`0.090%` observed, **`0.108%` upper** > `0.100%`), illustrating why point estimates alone are insufficient.
- **Stage 10 RPZ Output (`gnn_sage_random_seed_42.pt`, `τ = 0.9806`):** `44` false positives on `61,164` untouched negatives (`0.0719%`; exact 2-sided 95% CI `[0.0523%, 0.0966%]`, rounded to `0.10%` in auto-generated `rpz_summary.md`), emitting **`7,656` rules (`5.57%` block rate)**. By contrast, the November 2026 run failed closed (`50 / 27,672 = 0.181%`, `0` rules emitted).

### 3. O2 Cross-Split Generalisation & Temporal Validity (November 2026)

<p align="center">
  <img src="docs/reports/figures/results/fig10_temporal_and_splits.png" alt="Monthly class coverage and cross-split ROC-AUC" width="95%">
</p>

| Split (Nov 2026, 5 Seeds) | Malware Prev. | `SAGE` ROC-AUC | `SAGE` F1 | `ATTN` ROC-AUC | `ATTN` F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `random` *(diverged Nov)* | `11.00%` | `0.9164 ± 0.0681` | `0.583` | `0.9038` | — |
| `group` (bipartite infra) | `15.84%` | `0.9114 ± 0.0237` | `0.5060 ± 0.1134` | `0.8861 ± 0.0172` | `0.6157 ± 0.0762` |
| `apex_cluster` (e2LD-disjoint) | `10.84%` | `0.9060 ± 0.0270` | `0.6102 ± 0.0505` | `0.8828 ± 0.0362` | `0.5722 ± 0.0614` |
| `time` (`2023-12` holdout) | `1.43%` | `0.7066 ± 0.0585` | `0.0463 ± 0.0069` | `0.7494 ± 0.0380` | `0.0663 ± 0.0045` |

- **Provenance checks:** Benign source separability (Cisco Umbrella vs CESNET) is **`0.9289` ROC-AUC**. Leave-One-Malware-Source-Out transfer on ThreatFox drops to **`0.5366`** (`HeteroGNN`) vs `0.7525` (`XGBoost`) and `0.5883` (`TF-IDF`).

### 4. O4 CPU-Only Inference Latency & Pareto Frontier (21 December 2026)

<p align="center">
  <img src="docs/reports/figures/results/fig11_cpu_latency.png" alt="CPU latency breakdown and log-scale Pareto comparison" width="95%">
</p>

Measured strictly on `--device cpu` (Dual-Socket Intel Xeon Gold 6430, `BS = 1`, `T = 1`, `50` queries after `5` warmup steps, `full_stack_shetgcn_only`):

| Sampling Budget | Mean (ms) | P95 (ms) | Cosine Sim. | Spearman ρ | Top-10% Overlap | Probe AUC (Δ) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`[5, 2]`** | **`7.65`** | **`18.26`** | `0.99756` | `0.99443` | `90.0%` | `0.9205 (−0.0038)` |
| `[5, 5]` | `7.80` | `19.19` | `0.99776` | `0.99549` | `90.0%` | `0.9205 (−0.0038)` |
| `[10, 5]` | `7.66` | `19.22` | `0.99777` | `0.99549` | `90.0%` | `0.9205 (−0.0038)` |
| `[15, 10]` | `8.11` | `20.33` | `0.99780` | `0.99529` | `90.0%` | `0.9205 (−0.0038)` |
| `[30, 20]` | `8.39` | `21.08` | `0.99781` | `0.99549` | `90.0%` | `0.9205 (−0.0038)` |
| `unconstrained` *(no cache)* | `665.79` | `3,875.43` | `1.00000` | `1.00000` | `100.0%` | `0.9242 (0.0000)` |

*(November 2026 larger `500`-query / `20`-warmup run measured `7.92 ms` mean and `20.93 ms` P95 at `[5, 2]` single thread. Note: `EmbeddingXGBStacker` is not timed in this benchmark.)*

### 5. O5 Adversarial Structural Evasion — MintA (November 2026)

<p align="center">
  <img src="docs/reports/figures/results/fig12_minta_attack.png" alt="MintA attack F1 scores across perturbation budgets" width="90%">
</p>

| Budget (`k`) | Clean `SAGE` F1 | Attacked (no guard) F1 | Attacked + `GNNGuard` F1 | `Δ_att` [95% CI] | Defended Gain [95% CI] | Status Note |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `k = 1` | `0.8025` | `0.8033` | `0.7668` | `+0.0008 [−0.0027, +0.0043]` | `−0.0365 [−0.0677, −0.0030]` | `FPR = 0.0` logged |
| `k = 2` | `0.8025` | `0.8499` | `0.8104` | `+0.0474 [+0.0440, +0.0503]` | `−0.0396 [−0.0683, −0.0169]` | Attack raised F1 |
| `k = 5` | `0.8025` | `0.8743` | `0.8587` | `+0.0718 [+0.0668, +0.0756]` | `−0.0156 [−0.0313, −0.0025]` | Attack raised F1 |
| `k = 10` | `0.8025` | `0.8741` | `0.8730` | `+0.0716 [+0.0655, +0.0757]` | `−0.0011 [−0.0075, +0.0053]` | Recovery confounded |

Because purity-ranked edge injection inadvertently **raised** undefended F1 (making the recovery ratio mathematically confounded) and `attack_results.json` recorded `0.0` FPR across all entries, **O5 is reported as INCONCLUSIVE**.

### 6. Controlled Ablations (November 2026, 30 Epochs, 5 Seeds)

<p align="center">
  <img src="docs/reports/figures/results/fig13_ablation_impact.png" alt="Ablation delta ROC-AUC relative to full_sage" width="90%">
</p>

Only three modifications produce statistically significant changes after Holm-Bonferroni correction relative to `full_sage` (`0.9788 ± 0.0005` ROC-AUC):
1. Removing all graph edges (`mlp_no_edges`): **`−0.0237`**
2. Removing lexical statistics (`graph_only_no_lexical`): **`−0.0081`**
3. Removing TLS certificates (`no_certificates`): **`−0.0020`**

All other single-relation removals (`no_nameservers` `−0.0009`, `cert_coissue_key` `−0.0005`, `no_asn` `−0.0003`, `no_registrars` `+0.0002`, `sage_guard_clean` `+0.0006`) lie within seed-to-seed variation.

---

## Limitations & Honest Negative Findings

- **Temporal coverage:** 7 of 8 months contain only a single class; `time` evaluates only `2023-12` (`1.43%` malware vs `11.00%` random). Rolling-origin `T -> T+1` continual learning is blocked until multi-month single-source telemetry is ingested.
- **Source confounding:** Cisco Umbrella vs CESNET benign traffic is separable at `0.9289` ROC-AUC; ThreatFox LOMSO transfer drops GNN AUC to `0.5366`.
- **Confounded adversarial metric (O5):** Injecting train-benign hub links raised undefended F1 and logged `0.0` FPR; the threat model and FPR logging must be revised before claiming recovery ≥ `70%`.
- **Partial December execution:** December 2026 ran random-split baselines, `SAGE`/`ATTN`/`SAGE_GUARD`, RPZ and 50-query CPU latency (`full_stack_shetgcn_only`), leaving `time` (`t_reg`), `group`, `apex_cluster`, ablations, MintA and `Dom-BERT-Lite` to be re-run when GPU capacity returns.
- **Version manifest note:** November logs report PyTorch `2.5.1+cu121`; December CPU latency logs report PyTorch `2.13.0+cu129` on the same Xeon Gold 6430 OS image.
- **Stage 04e stop rules (single seed 42):** Evaluated `gnn_attn_random_seed_42.pt`; realised FPRs (`0.113%`, `0.107%`) exceeded `0.1%`.

---

## Setup & Installation

### Requirements
- **Python:** `3.10+` (tested on `3.10.20` and `3.12`)
- **Hardware Profiles:**
  - **GPU Production (`configs/default.yaml`):** Linux x86_64, NVIDIA A100-80GB (strict FP32; ~`0.66 GiB` static graph VRAM)
  - **CPU Server (`docs/RUN_ON_REAL_DATA.md`):** Multi-core Linux server, ≥ `32 GB` RAM
  - **HP Thin Client (`configs/hp_thin_client.yaml`):** 2–4 cores, 4–16 GB RAM, auto-throttled (`HDG_THREADS=2`, `max_domains: 30,000`)

### Install
```bash
git clone https://github.com/krishaisro-web/Malicious-HDG.git
cd Malicious-HDG

# Option A: Conda + pip (recommended)
conda create -n malicious-hdg python=3.10 -y
conda activate malicious-hdg
pip install -r requirements-lock.txt

# Option B: Editable install
pip install -e ".[dev]"
```

### Download Dataset
```bash
python tools/download_dataset.py   # Places DomainRadar v2 JSON files under data/raw/zenodo/
```

---

## Quick Start & Reproduction

### 1. Local Verification via Synthetic Fixture (CPU, ~3 min)
```bash
# Run unit & integration test suite
pytest tests/ -v

# Execute full pipeline in fixture smoke mode
python -m pipeline.run_all --fixture --smoke
```

### 2. Full-Scale Execution
```bash
# Dedicated GPU server (strict FP32, isolated results/real_gpu/ outputs)
export CUDA_VISIBLE_DEVICES=0
export HDG_GPU_MEMORY_FRACTION=0.95
bash pipeline/run_real_gpu.sh --device cuda

# Enterprise CPU server
bash pipeline/run_real.sh

# Low-resource HP Thin Client profile
bash pipeline/run_real.sh --thin-client
```

### 3. Pipeline Stages

| Stage | Script | Purpose |
| :---: | :--- | :--- |
| `00` | `pipeline/00_profile_dataset.py`, `00b_audit_shortcuts.py`, `00c_preflight.py` | Dataset profiling, shortcut audit, hardware/VRAM/swap preflight |
| `01–02` | `pipeline/01_parse.py`, `02_build_graph.py` | Streaming `ijson` parse & vectorized dual-tier HIN build |
| `03` | `pipeline/03_run_baselines.py` | Multi-seed baselines (11 non-GNN & published graph models) |
| `04` | `pipeline/04_train_gnn.py`, `04b_stop_rules.py` | 5-seed GNN training (`random`, `time`, `group`, `apex_cluster`) & stop rules |
| `05–06` | `pipeline/05_ablation.py`, `06_attack_eval.py` | 11 controlled ablations & 4-surface MintA attacks + `GNNGuard` |
| `07` | `pipeline/07_latency_eval.py --device cpu` | Bounded CSR ego-subgraph CPU serving benchmark & Pareto frontier |
| `08–09` | `pipeline/08_provenance_checks.py`, `09_streaming_eval.py` | Source separability, LOMSO transfer & monthly streaming checks |
| `10–11` | `pipeline/10_emit_rpz.py --target-fpr 0.001`, `11_make_report.py` | Fail-closed Clopper-Pearson BIND RPZ output & dynamic report |

---

## Repository Structure

```text
Malicious-HDG/
├── README.md  AGENTS.md  CHANGELOG.md  LICENSE  NOTICE  pyproject.toml
├── requirements.txt  requirements-lock.txt
├── configs/
│   ├── default.yaml                  # Full-scale GPU/CPU configuration
│   └── hp_thin_client.yaml           # Low-RAM / 2-4 core thin-client profile
├── src/hdg/                          # Importable package
│   ├── config.py  device.py  cache.py  metrics.py
│   ├── data/                         # parse, features, fixture, profiler, audit, splits, graph, temporal
│   ├── models/                       # hetero_gnn.py (SHetGCN, HGTConv, GNNGuard)
│   ├── training/                     # train.py, baselines.py, stacker.py
│   └── eval/                         # attack.py, latency.py, streaming.py
├── pipeline/                         # Stages 00..11, run_all.py, run_real.sh, run_real_gpu.sh
├── tools/                            # check_system.sh, download_dataset.py, verify_gpu_graph.py, verify_device_parity.py
├── tests/                            # Pytest unit & integration suite
├── data/                             # raw/ (gitignored), fixture/ (committed), processed/
├── artifacts/checkpoints/            # Trained checkpoints (real/, real_gpu/, archive_100k_pilot/)
├── results/
│   ├── real_gpu/                     # Combined Dec 2026 + Nov 2026 results (see README.md)
│   │   ├── tables/                   # 22 active tables (Dec O1/O3/O4 + Nov O2/O5/ablations)
│   │   └── archive_nov2026_ref/      # Replaced Nov 2026 random logs, tables & failed-closed RPZ
│   └── real/                         # Frozen CPU reference outputs
├── docs/                             # Organized documentation (see docs/README.md)
│   ├── guides/                       # Scope, engineering decisions & executive system guide
│   ├── done/                         # Completed Phase 3 RFCs (RFC-001..003)
│   ├── figures/mermaid/              # Executive-guide Mermaid diagrams
│   └── reports/
│       ├── deliverables/             # Final revised report, handover guide & 1-slide PPT
│       ├── figures/                  # Report figs 1-7, mermaid_sources/ & results/ (figs 8-13)
│       └── reference/                # Reference templates (untouched)
└── archive/legacy_v1/                # Frozen legacy v1 scripts, models & results
```

---

## Documentation & Deliverables

| Resource | Path |
| :--- | :--- |
| **Final Technical Report** (31 pp., DOCX & PDF) | [`docs/reports/deliverables/Malicious_HDG_Final_Report_Revised.pdf`](docs/reports/deliverables/Malicious_HDG_Final_Report_Revised.pdf) |
| **Handover Guide** (6 pp., DOCX & PDF) | [`docs/reports/deliverables/Malicious_HDG_Handover_Guide_Revised.pdf`](docs/reports/deliverables/Malicious_HDG_Handover_Guide_Revised.pdf) |
| **One-Slide Executive Summary** (PPTX & PDF) | [`docs/reports/deliverables/Malicious_HDG_1pager_PPT.pdf`](docs/reports/deliverables/Malicious_HDG_1pager_PPT.pdf) |
| **All Figures Index (Fig 1–13)** | [`docs/reports/figures/README.md`](docs/reports/figures/README.md) |
| **Documentation Index** | [`docs/README.md`](docs/README.md) |
| **Results Provenance Map** | [`results/real_gpu/README.md`](results/real_gpu/README.md) |
| **Change History** | [`CHANGELOG.md`](CHANGELOG.md) |
| **Operational Guide for Agents** | [`AGENTS.md`](AGENTS.md) |

---

## Future Work

1. Re-run `time` (`t_reg`), `group`, `apex_cluster`, ablations, MintA and optional `Dom-BERT-Lite` on the A100 to bring all splits under one consistent December 2026 run and regenerate `env_manifest.json`.
2. Ingest multi-month, single-source passive DNS telemetry for valid `T -> T+1` continual learning (unblocking O2 and streaming drift audits).
3. Revise the MintA attack objective and fix `0.0` FPR logging in `src/hdg/eval/attack.py` for a valid O5 test.
4. Benchmark `EmbeddingXGBStacker` end-to-end on CPU over `500` queries and run a shadow-DNS trial before operational blocking.

---

## Citation

If you use this codebase or evaluate on the same benchmark, please cite **DomainRadar v2**:

```bibtex
@article{hranicky2025domainradar,
  title   = {DomainRadar: A Large-Scale Multi-Modal Dataset of Malicious and Benign Domains},
  author  = {Hranick{\'y}, Radek and others},
  journal = {Data in Brief},
  year    = {2025},
  doi     = {10.1016/j.dib.2025.112062},
  url     = {https://doi.org/10.5281/zenodo.14332167}
}
```

---

## License & Attribution

- **Source Code:** Licensed under the [MIT License](LICENSE) — original baseline `Copyright (c) 2026 ps-learner`; modifications and extensions `Copyright (c) 2026 Antala Krisha Bharatkumar`. See [`NOTICE`](NOTICE) for a full summary of modifications and third-party attributions.
- **Dataset:** **Zenodo DomainRadar v2** is distributed separately under [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/) and is not included in this repository.
