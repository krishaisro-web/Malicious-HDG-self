# Combined GPU Results Provenance (`results/real_gpu/`)

This directory combines the **December 2026 production run** (primary source for Objectives O1, O3 and O4) with the **November 2026 reference run** (source for Objectives O2, O5, ablations, stop rules and streaming), matching the exact provenance reported in `docs/reports/deliverables/Malicious_HDG_Final_Report_Revised.pdf`.

No December 2026 result was overwritten. Superseded November 2026 versions of files replaced in December are preserved under `archive_nov2026_ref/`.

## Active Files by Source Run

### December 2026 Production Run (18–21 Dec 2026)
- `REPORT.md` — Summary report generated on 21 Dec 2026.
- `tables/baselines_results.md` — 11-model random-split baseline table (5 seeds).
- `tables/gnn_evaluation_random.{json,md}` — Converged 5-seed `SAGE` & `ATTN` random-split results.
- `tables/sage_guard_summary.json` — 5-seed `SAGE_GUARD` random-split results.
- `tables/latency_results.{json,md}`, `tables/latency_pareto.json` — 21 Dec 2026 CPU latency (50 queries / 5 warmup, tensor lookup, `full_stack_shetgcn_only`).
- `rpz/rpz_summary.json`, `tables/rpz_summary.md` — Certified BIND RPZ output (`44 / 61,164`, exact 95% Clopper-Pearson upper `0.097%`, `7,656` rules).
- `logs/gnn_{sage,attn,sage_guard}_random_seed_*.jsonl` — 15 December random-split epoch logs.

### November 2026 Reference Run (26–30 Nov 2026)
- `tables/gnn_evaluation_time.{json,md}` — Chronological temporal holdout (5 seeds; sole mixed month `2023-12`).
- `tables/gnn_evaluation_group.{json,md}` — Bipartite infrastructure group split (5 seeds).
- `tables/gnn_evaluation_apex_cluster.{json,md}` — Apex-domain cluster split (5 seeds).
- `tables/ablation_results.{json,md}` — 11 controlled ablations (30 epochs, 5 seeds).
- `tables/attack_results.{json,md}` — 4-surface MintA structural evasion evaluation (5 seeds).
- `tables/pauc_finetune_results.json`, `tables/stacker_results.json` — Stage 04e stop-rule outputs (seed 42).
- `tables/streaming_eval.{json,md}` — Monthly class coverage and streaming checks (`2022-12` to `2024-03`).
- `env_manifest.json`, `device_parity.json`, `master_system_audit.json`, `preflight_verification.json`, `profile/`, `runs/` (129 JSONs), `supplementary/`.

## Archived Superseded November 2026 Versions (`archive_nov2026_ref/`)
- `REPORT.md`, `rpz/rpz_summary.json` (Nov failed-closed `BLOCKED_UNCERTIFIED_FPR`: `50/27,672 = 0.181%`, 0 rules).
- `tables/baselines_results.md` (6-model table), `tables/gnn_evaluation_random.{json,md}` (diverged Nov random-split runs), `tables/latency_results.{json,md}` & `latency_pareto.json` (500-query / 20-warmup Nov CPU run, `7.92 ms` mean).
- `logs/gnn_{sage,attn}_random_seed_*.jsonl` (10 November random-split training logs).
- *Note*: The 260 MB `tables/baselines_results.json` Git-LFS pointer from the November commit is intentionally omitted from active `tables/` (still accessible in git history at commit `3562a82` if LFS objects are fetched).
