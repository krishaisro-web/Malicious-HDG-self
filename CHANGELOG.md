# Changelog

All notable changes to **Malicious-HDG** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

> **Versioning note:** `pyproject.toml` declares `2.0.0`, and no Git release tags have been cut yet. Entries below `Unreleased` group completed milestones by verified ISO 8601 (`YYYY-MM-DD`) commit dates.

---

## [Unreleased]

### Added
- Root [`MEMORY.md`](MEMORY.md) separating dynamic project memory, empirical gotchas and `[TO CONFIRM]` items from static rules in [`AGENTS.md`](AGENTS.md).

### Changed
- Rewrote [`README.md`](README.md) with problem statement, scope, DomainRadar v2 monthly coverage, dual-tier HIN schema, complete verified results tables, embedded report figures, reproduction steps and BibTeX citation.
- Slimmed [`AGENTS.md`](AGENTS.md) to executable commands, three-tier boundaries (`Always` / `Ask First` / `Never`), non-obvious architecture gotchas and progressive-disclosure links.
- Upgraded [`NOTICE`](NOTICE) with SPDX header, derivative summary, non-endorsement statement, DomainRadar CC-BY 4.0 attribution and core dependency list.

---

## [2.3.0] - 2026-12-26

### Added
- `results/real_gpu/README.md` documenting file-level provenance across December 2026 production and November 2026 reference runs.
- `results/real_gpu/archive_nov2026_ref/` preserving 18 replaced November 2026 files (summary report, failed-closed RPZ summary, 6 tables and 10 diverged random-split logs).
- `NOTICE` file and updated `LICENSE` retaining `Copyright (c) 2026 ps-learner` alongside derivative copyright `Copyright (c) 2026 Antala Krisha Bharatkumar` (MIT).
- Organized `docs/README.md`, `docs/guides/` and `docs/reports/figures/` (`mermaid_sources/`, `results/` with Figures 8–13 and PPT summary chart, plus `README.md`).
- End-of-internship deliverables under `docs/reports/deliverables/`: revised final report (31 pp., DOCX/PDF), handover guide (6 pp., DOCX/PDF), one-slide summary (PPTX/PDF) and internal-only `REVIEW_NOTES.md`.

### Changed
- Consolidated all branches onto `main` while restoring 14 missing November 2026 reference tables into `results/real_gpu/tables/` (22 active files total) without overwriting December 2026 production outputs.
- Moved `docs/ENGINEERING_DECISIONS.md`, `MALICIOUS_HDG_EXECUTIVE_SYSTEM_GUIDE.{md,pdf}` and `problem_scope.md` into `docs/guides/` and repaired the companion link inside `docs/GPU_ADAPTATION_PLAN.md`.

### Removed
- Superseded documentation (`GPU_ADAPTATION_CHECKLIST.md`, `GPU_ADAPTATION_SUMMARY.md`, `ISRO_REPRODUCIBILITY.md`, `PIPELINE_ROOT_CAUSE.md`) and unused `hdg_graph_diagram.png`.
- Omitted the undownloaded 260 MB Git-LFS pointer stub for November `baselines_results.json` from active `results/real_gpu/tables/` (recoverable from commit `3562a82`).

---

## [2.2.0] - 2026-12-21

### Added
- December 2026 full-scale random-split production results on `916,326` unique FQDNs: 11-model baselines (`baselines_results.md`), converged 5-seed `SAGE` (`0.9866 ± 0.0011` AUC), `ATTN` (`0.9833 ± 0.0014` AUC) and `SAGE_GUARD` (`0.9872` AUC, `0.8402` F1, `0.9301` PR-AUC, `50.28%` TPR @ 0.1% FPR).
- Stage 10 fail-closed BIND RPZ emission certified via exact 95% Clopper-Pearson upper bound on a 50/50 disjoint validation/certification split (`44 / 61,164 = 0.0719%`, 2-sided upper `0.0966%`, `7,656` rules emitted).
- Full-stack CPU latency evaluation, 4-surface MintA attack harness, unlabeled target alignment, TrafficStream EWC+Replay streaming, `Dom-BERT-Lite` chunk checkpointing, GPU baseline support and dynamic VRAM / OOM auto-restart handling in `pipeline/run_real_gpu.sh`.

### Changed
- Replaced Pandas DataFrame row slicing inside timed CPU inference (`src/hdg/eval/latency.py`) with pre-indexed tensor lookup (`x_table[batch_domains]`), achieving `7.65 ms` mean / `18.26 ms` P95 single-query CPU latency (`[5, 2]`, `BS = 1`, `T = 1`, 50 queries).
- Aligned pipeline stages 1–11 and fixed `/data` symlink ordering before `mkdir`.

### Security
- Enforced fail-closed Stage 10 RPZ gating so uncertified runs delete stale outputs and emit 0 blocking rules.

---

## [2.1.0] - 2026-11-30

### Added
- **Phase 3 Specifications (`docs/done/`):**
  - `RFC-001` dual-tier `fqdn -> apex_domain` HIN (`2,768,929` nodes, `11,642,748` edges, 16 relation types) and `apex_cluster` splitting.
  - `RFC-002` Focal Loss (`gamma = 2.0`, `alpha = 0.75`), effective-sample weighting, temperature scaling, CVaR partial-AUC fine-tuning and `EmbeddingXGBStacker`.
  - `RFC-003` multi-modal per-node schemas, IIF and sigmoid hub gates, hop-1 `NS -> ASN` shortcuts, GRL + Deep CORAL feed invariance, `t_reg` / `evaluated_on` temporal axes and TLD-stripped `uint8` `CharCNN`.
- Dedicated A100 GPU adaptation (`src/hdg/device.py`, `docs/GPU_ADAPTATION_PLAN.md`): explicit `--device cuda` opt-in, strict FP32 (`allow_tf32 = False`, zero BF16/FP16 AMP), isolated `results/real_gpu/` outputs and `HDG_GPU_MEMORY_FRACTION=0.95`.
- Complete November 2026 A100 reference run tables (`time`, `group`, `apex_cluster`, 11 ablations, MintA attack, stop rules, provenance, streaming and 129 per-run JSONs).

### Changed
- Archived 100k Phase-1 pilot datasets, checkpoints and outputs under `archive_100k_pilot/`.
- Vectorized graph build (`iterrows()` → flat column-list indexing, ~30× faster), `apply_split_scaling` (`np.bincount` / masks), topology isolation masking and bipartite group splitting (~50× faster).

### Fixed
- **PyG scatter spike (`1.33 GiB`):** Patched fallback `scatter()` in `src/hdg/device.py` with native `index_add_` and `index_reduce_`.
- **`HGTConv` checkpointing OOM (`7.52 -> 4.43 GiB` on 100k):** Removed redundant `checkpoint()` in 2-layer `HeteroGNN.forward` and enabled `zero_grad(set_to_none=True)`.
- **Training memory & resume:** Precomputed `val_true`, added periodic `empty_cache()`, set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and skipped completed JSON runs.
- **Cross-split paired-test crash:** Guarded tabular paired tests to `split_type == "random"` with length checks in `src/hdg/metrics.py`.
- **Preflight & lint:** Bound `real_data_dev` in `tools/verify_gpu_graph.py`, removed pilot fallback from `tools/verify_device_parity.py` and resolved all `pyflakes` warnings.

---

## [2.0.0] - 2026-10-17

### Added
- Modular `src/hdg/` package (`data/`, `models/`, `training/`, `eval/`, `config.py`, `metrics.py`) and numbered `pipeline/` scripts (`00`–`11`, `run_all.py`, `run_real.sh`).
- HP Thin Client CPU profile (`configs/hp_thin_client.yaml`, `docs/HP_THIN_CLIENT_GUIDE.md`, `--thin-client` flag, auto `HDG_THREADS=2` cap and RAM/swap preflight audit).
- Streaming `ijson` parser (`use_float=True`) for full Zenodo DomainRadar v2 ingestion with cross-class collision removal, `A`/`AAAA` filtering, leaf TLS certificate selection (`is_root == False`), dual cert keys and BGP prefix extraction.
- Cumulative unscaled base graph cache, `TrainOnlyStandardizer`, disjoint `random`, `time` and `group` splits with `assert_disjoint()`.
- `HeteroGNN` (`sage`, `attn`, `sage_guard`), baselines (`tfidf_logreg_e2ld`, `xgboost_tabular`, `xgboost_tabular_lexical`, single-feature probes, `mlp_no_edges`), 1,000-resample bootstrap CIs, exact McNemar (`min(b,c)`), provenance checks, CPU latency benchmark, streaming prototype, BIND RPZ emitter and report compiler.
- Schema-faithful synthetic fixture generator (`tools/make_schema_fixture.py`) with production write guards and pytest unit/integration suite (`tests/`).

### Changed
- Corrected project scope from DGArchive/algorithmic DGA to **Zenodo DomainRadar v2** real-world malware infrastructure detection (`docs/guides/problem_scope.md`).
- Segregated `data/`, `artifacts/` and `results/` by environment (`fixture`, `real`) and quarantined legacy v1 scripts, models and results under `archive/legacy_v1/`.

### Fixed
- `nodes_edges_count.py` `- 1` row undercount, concatenated `.gitignore` rule (`*.pt` / `results_paper_ready.zip`) and unpinned dependencies in `requirements.txt`.
- Removed arbitrary 15,000-record subsampling cap and min-date timestamp padding.
