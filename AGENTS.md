# Malicious-HDG Agent Operational Instructions

> **MANDATE**: Read this file first before inspecting code, diagnosing issues or running pipeline commands. For historical release details and root-cause logs, see [`CHANGELOG.md`](CHANGELOG.md) and [`docs/README.md`](docs/README.md).

---

## 1. Execution Cluster & Environment

- **Node**: ISRO Thin Client Server `odpd-lcws-a100-2024-01` (RHEL 9.4, Kernel `5.14.0-427.13.1.el9_4.x86_64`).
- **CPU / RAM**: Dual-Socket Intel Xeon Gold 6430 (64 cores / 128 threads), 503.57 GB RAM, 64 GB swap.
- **Active Path / Env**: `/home/rohit/Malicious-HDG-self`, Conda env `zeekGNN` (Python `3.10.20`).
  - *Version note*: `env_manifest.json` & Nov latency log report PyTorch `2.5.1+cu121`; Dec latency logs report PyTorch `2.13.0+cu129`.
- **Storage**: `/home` (~24 GB free — code, checkpoints, lightweight results); `/data/rohit-Malicious-HDG` (~17.6 TB free — raw datasets/large artifacts).
- **GPUs**: GPU 0 = NVIDIA A100-80GB PCIe (79.25 GiB, dedicated); GPU 1 = NVIDIA T400-4GB (bypassed via `CUDA_VISIBLE_DEVICES=0`).

---

## 2. Hardware Boundaries & Protocol Rules

1. **Dedicated A100 Cap**: Background vLLM daemon (PID 57310) stopped; `export HDG_GPU_MEMORY_FRACTION=0.95` (~75.29 GiB usable). Old 6 GB / 35% co-tenant caps are obsolete.
2. **Strict FP32**: `allow_tf32 = False` for matmul and cuDNN. No BF16 or FP16 AMP (preserves tail logits near threshold and GNNGuard cosine pruning $\varepsilon = 10^{-8}$).
3. **Output Isolation**: GPU outputs write exclusively to `results/real_gpu/` and `artifacts/checkpoints/real_gpu/`. `results/real/` is frozen reference data.
4. **CPU-Only Latency**: Stage 07 (`pipeline/07_latency_eval.py`) runs strictly on `--device cpu` to reflect commodity DNS resolver serving.
5. **Phase-1 Pilot Archive**: 100k pilot artifacts live under `data/processed/archive_100k_pilot/`, `results/archive_100k_pilot/` and `artifacts/checkpoints/archive_100k_pilot/`.

---

## 3. Verified Full-Scale Dataset & Graph Footprint

Source: Zenodo DomainRadar v2 (natural class balance preserved, `benign_ratio: null`).

- **Records**: `931,153` raw JSON rows → **`916,326` unique FQDNs** (`100,809` malware / `815,517` benign; `11.00%`, `8.09:1`).
- **Dual-Tier HIN (`preflight_verification.json`)**:
  - Nodes (**`2,768,929` total**): `fqdn` `916,326`, `apex_domain` `503,132`, `ip` `789,958`, `nameserver` `154,978`, `registrar` `5,484`, `asn` `15,486`, `certificate` `383,565`.
  - Edges (**`11,642,748` total**): across **16 relation types**.
  - Static GPU VRAM: `0.6609 GiB` (`78.0208 GiB` headroom on A100).

---

## 4. Key Permanent Patches (See `CHANGELOG.md` for Full History)

- `src/hdg/device.py`: Native `index_add_`/`index_reduce_` scatter fallback patch (eliminates 1.33 GiB PyG broadcast spike).
- `src/hdg/models/hetero_gnn.py`: Removed `checkpoint()` in 2-layer forward pass + `zero_grad(set_to_none=True)` (cut 100k peak VRAM 7.52 → 4.43 GiB).
- `src/hdg/data/graph.py` & `splits.py`: Column-list indexing (~30× faster build), NumPy `np.bincount`/mask scaling and vectorized bipartite group splitting.
- `src/hdg/training/train.py` & `pipeline/04_train_gnn.py`: Precomputed `val_true`, periodic `empty_cache()`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and JSON-based multi-seed resume.
- `src/hdg/metrics.py` & `pipeline/04_train_gnn.py`: Random-split guard and length checks preventing cross-split paired-test crashes.
- `src/hdg/eval/latency.py`: Pre-indexed tensor lookup (`x_table[batch_domains]`) replacing Pandas DataFrame row slicing (`7.65 ms` mean `[5,2]` single-thread CPU).
- `tools/verify_gpu_graph.py`: Fixed `real_data_dev` binding and status check.

---

## 5. End-to-End Pipeline Commands

```bash
cd /home/rohit/Malicious-HDG-self
export CUDA_VISIBLE_DEVICES=0
export HDG_GPU_MEMORY_FRACTION=0.95

# Full orchestrated run:
bash pipeline/run_real_gpu.sh --device cuda
```

| Stage | Script | Purpose |
| :--- | :--- | :--- |
| 0a–0c | `tools/check_system.sh`, `verify_gpu_graph.py`, `verify_device_parity.py` | Hardware audit, VRAM check, CPU/GPU parity ($\lvert\Delta\rvert \le 0.005$) |
| 1–2 | `pipeline.01_parse`, `02_build_graph` | Parse DomainRadar v2 JSON & build dual-tier HIN |
| 5 | `pipeline.03_run_baselines` | Multi-seed baselines (11 non-GNN / published graph models) |
| 6a–6d | `pipeline.04_train_gnn` (`random`/`time`/`group`/`apex_cluster`), `04b_stop_rules` | 5-seed GNN training, calibration & stop rules |
| 7–8 | `pipeline.05_ablation`, `06_attack_eval` | Controlled ablations & MintA structural attacks + GNNGuard |
| 9–11 | `pipeline.07_latency_eval` (`--device cpu`), `08_provenance_checks`, `09_streaming_eval` | CPU serving latency, provenance audits & streaming checks |
| 12–13 | `pipeline.10_emit_rpz` (`--target-fpr 0.001`), `11_make_report` | Certified BIND RPZ output & dynamic summary report |

---

## 6. Report Deliverables & Compliance Rules

- **Submission Package**: `docs/reports/deliverables/` (`Malicious_HDG_Final_Report_Revised.{docx,pdf}`, `Malicious_HDG_Handover_Guide_Revised.{docx,pdf}`, `Malicious_HDG_1pager_PPT.{pptx,pdf}`, internal-only `REVIEW_NOTES.md`).
- **Organized Figures**: `docs/reports/figures/` (see `docs/reports/figures/README.md` for full Figure 1–13 index, `mermaid_sources/` and `results/`).
- **Originals Preserved**: Top-level files in `docs/reports/` and `docs/reports/reference/` stay untouched.
- **ISRO Compliance Rule**: No submission deliverable may mention `git`, `GitHub`, branches, commits, commit hashes, PRs, merges, server hostnames, OS usernames, absolute paths, credentials or AI tools.
