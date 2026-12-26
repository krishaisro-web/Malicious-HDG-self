# AGENTS.md — Malicious-HDG

Canonical operational rulebook for AI coding agents working in this repository. Keep this file lean; historical context, empirical facts and open issues live in [`MEMORY.md`](MEMORY.md).

## Setup & Verification Commands

```bash
# Tests (CPU, fast)
pytest tests/ -v

# End-to-end fixture smoke run (CPU, ~3 min)
python -m pipeline.run_all --fixture --smoke

# Full GPU production run (dedicated A100, strict FP32)
export CUDA_VISIBLE_DEVICES=0
export HDG_GPU_MEMORY_FRACTION=0.95
bash pipeline/run_real_gpu.sh --device cuda

# CPU server / low-RAM thin client profiles
bash pipeline/run_real.sh
bash pipeline/run_real.sh --thin-client

# Stage 00 preflight checks
bash tools/check_system.sh
python tools/verify_gpu_graph.py
python tools/verify_device_parity.py
```

## Boundaries

### Always
- Enforce **strict FP32** on GPU (`allow_tf32 = False` for matmul and cuDNN; no BF16/FP16 AMP) to protect low-FPR tail logits and `GNNGuard` cosine pruning (`eps = 1e-8`).
- Run Stage 07 (`pipeline/07_latency_eval.py`) strictly with `--device cpu`.
- Write GPU outputs exclusively to `results/real_gpu/` and `artifacts/checkpoints/real_gpu/`.
- Use `TrainOnlyStandardizer` and `DataSplits.assert_disjoint()` on every new split or feature pipeline.
- Verify changes with `pytest tests/ -v` (or the narrowest relevant test module).
- Preserve original `Copyright (c) 2026 ps-learner` attribution in `LICENSE`.

### Ask First
- Modifying `configs/default.yaml`, split logic, calibration gates or RPZ emission thresholds.
- Adding new Python dependencies or altering `requirements-lock.txt` / `pyproject.toml`.
- Running full-scale GPU training, pushing commits to remote or deleting remote branches.
- Editing or removing anything inside `docs/reports/` top-level originals or `docs/reports/reference/`.

### Never
- Default CLI `--device` to `auto` or silently fall back between CPU and GPU; never mix CPU and GPU runs inside paired statistical tests.
- Overwrite or modify frozen reference outputs in `results/real/`.
- Commit raw datasets (`data/raw/`), secrets, credentials, tokens or local scratch artifacts.
- Mention `git`, `GitHub`, branches, commits, hashes, PRs, merges, server hostnames, OS usernames, absolute paths, credentials or AI tools inside any ISRO submission deliverable under `docs/reports/deliverables/`.

## Non-Obvious Architecture & Environment Rules

- **Execution node:** Dual-Socket Xeon Gold 6430 (64 cores / 128 threads, 503.57 GB RAM, 64 GB swap), RHEL 9.4, Conda env `zeekGNN` (Python `3.10.20`). GPU 0 = A100-80GB PCIe (`CUDA_VISIBLE_DEVICES=0`, `HDG_GPU_MEMORY_FRACTION=0.95`); GPU 1 = T400-4GB (bypass).
- **Storage split:** `/home` (~24 GB free — code, checkpoints, lightweight results); `/data/rohit-Malicious-HDG` (~17.6 TB free — raw datasets and large artifacts).
- **Graph architecture:** Dual-tier HIN (`fqdn -> apex_domain -> infra`), **7 node types** and **16 directed relation types** (not 6/12). Do not collapse FQDNs to `e2LD`.
- **Permanent patches (do not revert):** native `index_add_`/`index_reduce_` scatter fallback in `src/hdg/device.py`; no gradient `checkpoint()` in 2-layer `HeteroGNN.forward` + `zero_grad(set_to_none=True)`; vectorized graph build/scaling in `src/hdg/data/{graph,splits}.py`; random-split guard in `src/hdg/metrics.py`; pre-indexed `x_table` lookup in `src/hdg/eval/latency.py`.
- **RPZ safety gate:** Stage 10 (`pipeline/10_emit_rpz.py --target-fpr 0.001`) splits validation negatives 50/50 into disjoint calibration and certification sets; if the exact 95% Clopper-Pearson upper bound exceeds `0.100%`, it fails closed with 0 rules emitted.

## Pipeline Stage Map

| Stage | Script | Purpose |
| :--- | :--- | :--- |
| 00a–00c | `tools/check_system.sh`, `verify_gpu_graph.py`, `verify_device_parity.py` | Hardware audit, VRAM check, CPU/GPU parity (`|Δ| <= 0.005`) |
| 01–02 | `pipeline/01_parse.py`, `02_build_graph.py` | Stream DomainRadar v2 JSON & build dual-tier HIN |
| 03 | `pipeline/03_run_baselines.py` | 11 non-GNN & published graph baselines (5 seeds) |
| 04a–04b | `pipeline/04_train_gnn.py`, `04b_stop_rules.py` | 5-seed GNN training (4 splits), calibration & stop rules |
| 05–06 | `pipeline/05_ablation.py`, `06_attack_eval.py` | 11 ablations & 4-surface MintA attacks + `GNNGuard` |
| 07–09 | `pipeline/07_latency_eval.py`, `08_provenance_checks.py`, `09_streaming_eval.py` | CPU serving latency, provenance & streaming audits |
| 10–11 | `pipeline/10_emit_rpz.py`, `11_make_report.py` | Certified BIND RPZ output & dynamic report |

## Progressive Disclosure

- **Learned facts, discrepancies & pending work:** [`MEMORY.md`](MEMORY.md)
- **Active results provenance map:** [`results/real_gpu/README.md`](results/real_gpu/README.md)
- **Documentation & RFC specs:** [`docs/README.md`](docs/README.md)
- **Report figures index (Fig 1–13):** [`docs/reports/figures/README.md`](docs/reports/figures/README.md)
- **Historical changelog:** [`CHANGELOG.md`](CHANGELOG.md)
