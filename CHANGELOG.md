# Changelog

All notable changes, fixes and architecture milestones for **Malicious-HDG**, ordered newest first. Active cluster instructions live in [`AGENTS.md`](AGENTS.md); documentation index lives in [`docs/README.md`](docs/README.md).

---

## [Phase 3 / Production & Reference Runs] — Nov–Dec 2026

### Added & Changed
- **Dual-Tier Subdomain Hierarchy (`docs/done/SUBDOMAIN_HIERARCHY_LEAK_FREE_DESIGN.md`)**: Preserved `fqdn -> apex_domain` hierarchy (`916,326` unique FQDNs, `503,132` apex nodes; `2,768,929` total nodes and `11,642,748` edges across 16 relation types) and added `apex_cluster` splitting.
- **Class Imbalance & Calibration (`docs/done/CLASS_IMBALANCE_AND_F1_OPTIMIZATION.md`)**: Added Focal Loss (`gamma=2.0`, `alpha=0.75`), effective-sample weighting, temperature scaling, FPR-constrained calibration, CVaR pAUC fine-tuning and `EmbeddingXGBStacker`.
- **Feature Engineering & Generalisation (`docs/done/FEATURE_ENGINEERING_AND_GENERALIZATION_ARCHITECTURE.md`)**: Added multi-modal per-node schemas, IIF + sigmoid hub gating, hop-1 `NS -> ASN` shortcuts, GRL + Deep CORAL feed invariance, `t_reg` / `evaluated_on` temporal axes and TLD-stripped `uint8` CharCNN.
- **CPU Serving Optimisation (`src/hdg/eval/latency.py`)**: Replaced Pandas DataFrame row slicing with pre-indexed tensor lookup (`x_table[batch_domains]`), yielding `7.65 ms` mean / `18.26 ms` P95 single-query CPU latency (`[5, 2]`, `BS=1`, `T=1`, 50 queries).
- **End-of-Internship Deliverables (`docs/reports/deliverables/`, `docs/reports/figures/`)**: Produced revised report (31 pages), handover guide (6 pages), 1-slide PPT and organized Figures 1–13 (`mermaid_sources/` + `results/`).

---

## [Phase 2 / Dedicated A100 GPU Adaptation] — Mid-Nov 2026

### Added
- **Device & Precision Hardening (`src/hdg/device.py`, `docs/GPU_ADAPTATION_PLAN.md`)**: Strict `--device cpu` default, explicit `--device cuda`, strict FP32 (`allow_tf32 = False`, zero BF16/FP16 AMP), isolated `results/real_gpu/` outputs and dedicated `HDG_GPU_MEMORY_FRACTION=0.95` (~75.29 GiB on A100-80GB).
- **Phase-1 Pilot Archival**: Moved 100k pilot datasets, runs and checkpoints to `archive_100k_pilot/`.

### Fixed
- **PyG Scatter Allocation Spike (1.33 GiB)**: Patched fallback `scatter()` in `src/hdg/device.py` with native `index_add_` and `index_reduce_`.
- **HGTConv Checkpointing OOM (7.52 → 4.43 GiB on 100k)**: Removed redundant `checkpoint()` in 2-layer `HeteroGNN.forward` and enabled `optimizer.zero_grad(set_to_none=True)`.
- **9.3L-Scale Graph Build & Split Vectorization (`src/hdg/data/graph.py`, `splits.py`)**: Replaced `iterrows()` with flat column-list indexing (~30× speedup), vectorized `apply_split_scaling` via `np.bincount` and masks, vectorized topology isolation masking and sped up bipartite group splits (~50×).
- **Training Memory & Resume Hygiene (`src/hdg/training/train.py`, `pipeline/04_train_gnn.py`)**: Precomputed `val_true`, added periodic `torch.cuda.empty_cache()`, set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, added explicit tensor deallocations and skipped completed JSON runs across commits.
- **Cross-Split Paired Comparisons (`src/hdg/metrics.py`, `pipeline/04_train_gnn.py`)**: Guarded tabular paired tests to `split_type == "random"` and added array length checks.
- **Preflight Profiling (`tools/verify_gpu_graph.py`)**: Fixed `real_data_dev` binding and status guard (`PASS`/`SKIP`/`WARNING`).
- **Static Analysis Audit**: Cleared all `pyflakes` undefined-name, missing-import and unused-variable issues across `pipeline/`, `src/`, `tools/` and `tests/`.

---

## [v2.0 Refactor & Evaluation Suite] — Oct 2026

### Architecture & Tooling
- **Modular Package (`src/hdg/`)**: Organized into `data/` (`parse`, `fixture`, `profiler`, `audit`, `splits`, `graph`), `models/` (`hetero_gnn`), `training/` (`train`, `baselines`) and `eval/` (`attack`, `latency`, `streaming`).
- **Standardized Pipeline (`pipeline/`)**: Consolidated numbered stages `00c_preflight.py`–`11_make_report.py` plus runners `run_all.py`, `run_real.sh` and `run_real_gpu.sh`.
- **Data & Legacy Segregation**: Separated `data/raw/zenodo/`, `data/fixture/zenodo/`, `data/processed/{fixture,real}/`, `artifacts/checkpoints/{fixture,real}/`, `results/{fixture,real,chrmor}/` and quarantined legacy v1 scripts/results under `archive/legacy_v1/`.
- **HP Thin Client Profile (`configs/hp_thin_client.yaml`, `docs/HP_THIN_CLIENT_GUIDE.md`)**: Low-RAM/CPU preset (`max_domains: 30000`, `hidden_dim: 32`, `batch_size: 256`, auto thread-cap `HDG_THREADS=2`, RAM/swap audit in `00c_preflight.py` and `--thin-client` CLI flag).

### Governance & Bug Fixes
- **Dataset Scope Corrected**: Replaced incorrect DGArchive/wordlist-DGA references with **Zenodo DomainRadar v2** (CC-BY 4.0; Hranický et al., *Data in Brief* 2025) and rewrote `docs/guides/problem_scope.md`.
- **Tooling Fixes**: Fixed `nodes_edges_count.py` `- 1` row undercount; separated merged `.gitignore` rule (`*.pt` / `results_paper_ready.zip`); pinned `requirements.txt`.

### Data, Graph & Splitting (`src/hdg/data/`)
- Removed 15,000-record cap; streamed JSON with `ijson` (`use_float=True`).
- Resolved malware family keys (`malware_type` / `malware`), ASN/registrar candidate keys and BGP prefix extraction.
- Filtered `domain-ip` edges strictly to `A`/`AAAA` records; selected first non-root leaf cert (`is_root == False`); added dual cert keys (`leaf_cert_key_cn`, `leaf_cert_key_coissue`).
- Dropped cross-class domain collisions and excluded records lacking timestamps (no min-date padding).
- Replaced snapshot graphs with cumulative graphs + `TrainOnlyStandardizer` (`scaler_stats.json`).
- Implemented disjoint `random`, `time` (rolling-origin/holdout), `group` (bipartite hub-pruned connected components with ASN fallback) and `assert_disjoint()`.

### Models, Baselines & Evaluation (`src/hdg/models/`, `training/`, `eval/`)
- Built `HeteroGNN` (`sage` via `HeteroConv`+`SAGEConv`, `attn` via `HGTConv`) plus baselines: TF-IDF LogReg, XGBoost (tabular & tabular+lexical), single-feature probes and isolated MLP (`use_edges=False`).
- Unified leak-free training engine with LR grid search, early stopping on val ROC-AUC, 1,000-resample bootstrap CIs, exact McNemar (`min(b,c)`), paired bootstrap AUC difference tests and subgroup breakdowns.
- Added preflight checks, provenance audit (`08_provenance_checks.py`), MintA structural attacks + `GNNGuardLayer` (`06_attack_eval.py`), bounded CPU ego-subgraph latency benchmark (`07_latency_eval.py`), streaming evaluation (`09_streaming_eval.py`), BIND RPZ emission (`10_emit_rpz.py`) and report compiler (`11_make_report.py`).
- Added schema-faithful fixture generator (`tools/make_schema_fixture.py`) with fixture-vs-production write guards and unit test suite (`tests/`).
