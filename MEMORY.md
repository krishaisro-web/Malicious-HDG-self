# MEMORY.md — Malicious-HDG Project Memory

Persistent, curated project memory for agents: verified empirical facts, settled decisions, resolved roadblocks, open discrepancies and pending work. Static commands and rules belong in [`AGENTS.md`](AGENTS.md). **Never store secrets, credentials or tokens here.**

---

## 1. Verified Dataset & Graph Footprint

- **Dataset:** Zenodo DomainRadar v2 (natural class balance, `benign_ratio: null`).
- **Records:** `931,153` raw JSON rows (`100,809` malware, `368,956` Umbrella, `461,388` CESNET; paper cites `461,338`) → **`916,326` unique FQDNs** (`100,809` malware / `815,517` benign; `11.00%`, `8.09:1`).
- **Dual-tier HIN (`results/real_gpu/preflight_verification.json`):**
  - **Nodes (`2,768,929`):** `fqdn` `916,326`, `apex_domain` `503,132`, `ip` `789,958`, `nameserver` `154,978`, `registrar` `5,484`, `asn` `15,486`, `certificate` `383,565`.
  - **Edges (`11,642,748`):** across **16 directed relation types**.
  - **Static GPU VRAM:** `0.6609 GiB` (`78.0208 GiB` headroom on A100-80GB).
- **Monthly class coverage (`streaming_eval.json`):** 8 months starting **`2022-12`** (not `2023-01`); 7 of 8 are single-class. Sole mixed month is **`2023-12`** (`453,032`: `6,471` malware / `446,561` benign, `1.43%` prevalence).

---

## 2. Settled Decisions & Repository State

- **Branch consolidation:** `results-dec21-final` and `results-dec18-partial` were merged into local `main`; only `src/hdg/eval/latency.py` differed in code between Nov 30 and Dec 21 (`configs/default.yaml` identical).
- **Combined `results/real_gpu/` layout:** Active `tables/` holds **22 files** (Dec 2026 production for O1/O3/O4 + Nov 2026 reference for O2/O5/ablations/stop rules/streaming). Replaced Nov 2026 versions (18 files incl. failed-closed RPZ and 10 diverged random logs) live in `results/real_gpu/archive_nov2026_ref/`. See `results/real_gpu/README.md`.
- **Omitted LFS pointer:** Old `results/real_gpu/tables/baselines_results.json` (260 MB Git-LFS stub) was left out of active `tables/`; recoverable from history commit `3562a82` if LFS blobs are fetched.
- **License:** Kept MIT in `LICENSE` (retaining `Copyright (c) 2026 ps-learner` + adding `Copyright (c) 2026 Antala Krisha Bharatkumar`) with structured `NOTICE` covering modifications, ISRO non-endorsement, DomainRadar CC-BY 4.0 and core dependencies.
- **Docs & deliverables:** Superseded docs (`docs/archive/`) removed; `docs/guides/` holds active supplemental guides; `docs/reports/deliverables/` holds revised report (31 pp.), handover guide (6 pp.), 1-slide PPT and internal-only `REVIEW_NOTES.md`. All report figures (`fig1–7`, `mermaid_sources/`, `results/fig08–13` + PPT chart) are organized in `docs/reports/figures/`.
- **Reporting preference:** Do **not** spotlight the intermediate `18 Dec` `df.iloc` `61.27 ms` error in submission deliverables or charts; report the final `21 Dec` `7.65 ms` benchmark directly. Keep `REVIEW_NOTES.md` out of any submission package or public release.

---

## 3. Verified Empirical Facts & Known Gotchas

- **Random-split divergence (Nov vs Dec):** Nov `SAGE` random diverged (`0.2393 -> 0.4618` seed 42; `0.9164` AUC, lost to XGB `0.9402`). Dec `SAGE` converged cleanly (`0.0536 -> 0.0102`; **`0.9866 ± 0.0011` AUC**, beat XGB `0.9404` by `+0.0461`, `p = 0.0`).
- **O1 Clopper-Pearson 95% exact bounds (Dec 2026):**
  - `SAGE` (all 5 seeds ≤ `0.0931%`) and `SAGE_GUARD` (≤ `0.0922%`) pass.
  - `ATTN` **seed 777 fails** (`110/122,328 = 0.0899%`, 2-sided CI `[0.0739%, 0.1084%]`, 1-sided upper `0.1053%`).
  - RPZ holdout: `44/61,164 = 0.0719%`, exact 2-sided upper **`0.0966%`** (`0.097%`; auto-generated `rpz_summary.md` rounds to `0.10%`), **`7,656` rules emitted** (contains 86 domains appearing on benign lists: 61 Umbrella, 13 `benign_groundtruth2312`, 12 Alexa).
  - Nov Stage 10 RPZ failed closed (`BLOCKED_UNCERTIFIED_FPR`, `50/27,672 = 0.181%`, 0 rules).
- **O2 temporal / provenance (Nov 2026):** Umbrella-vs-CESNET benign separability is `0.9289` AUC; ThreatFox LOMSO drops GNN to `0.5366` vs XGB `0.7525`. `time` evaluates only `2023-12` (`1.43%` prev.).
- **O4 CPU latency protocol:** Dec 21 ran `50` queries / `5` warmup (`7.65 ms` mean, `18.26 ms` P95; `unconstrained` `665.79 ms` / `3,875.43 ms` P95). Nov ran `500` queries / `20` warmup (`7.92 ms` mean, `20.93 ms` P95). Mode `full_stack_shetgcn_only` excludes `EmbeddingXGBStacker`.
- **O5 MintA attack (Nov 2026, INCONCLUSIVE):** Purity-ranked injection **raised** undefended F1 (`0.8025 -> 0.8499` at `k=2`, `0.8743` at `k=5`), confounding the recovery ratio, and `attack_results.json` logs `0.0` FPR everywhere.
- **Ablations (Nov 2026, 30 ep, Holm-Bonferroni):** Only `mlp_no_edges` (`−0.0237`), `graph_only_no_lexical` (`−0.0081`) and `no_certificates` (`−0.0020`) are significant vs `full_sage` (`0.9788`).
- **Stop rules (single seed 42):** Actually evaluated `gnn_attn_random_seed_42.pt`; realised FPRs (`0.113%`, `0.107%`) exceeded `0.1%`.

---

## 4. Resolved Engineering Roadblocks (Details in `CHANGELOG.md`)

1. PyG fallback `scatter()` broadcast spike (`1.33 GiB`) → native `index_add_`/`index_reduce_`.
2. `HGTConv` layer checkpointing OOM (`7.52 -> 4.43 GiB` on 100k) → removed `checkpoint()` + `set_to_none=True`.
3. Slow `iterrows()` graph build (`~30 min`) → column-list indexing & vectorized NumPy scaling (`~30×` faster).
4. Silent ASN/BGP loss → updated `resolve_asn()` to check `as_org`, `network_address`, `prefix_len`.
5. Cross-split paired-test crash → guarded tabular paired tests to `random` split + length checks.
6. Slow `df.iloc` CPU feature lookup → replaced with `x_table[batch_domains]` tensor lookup (`0.007 ms`).

---

## 5. Open Discrepancies (`[TO CONFIRM]`)

- **PyTorch version:** `env_manifest.json`, parity record and Nov latency log report `2.5.1+cu121`; Dec 18/21 latency JSONs report `2.13.0+cu129` on the same Xeon Gold 6430 OS image.
- **Zenodo DOI:** `docs/guides/ENGINEERING_DECISIONS.md` cites `10.5281/zenodo.10629548`, while `README.md`, `NOTICE`, `CHANGELOG.md` and report cite `10.5281/zenodo.14332167`.
- **Report cover end date:** Certificate uses `31 December 2026` (adopted in deliverables); uploaded frontpage PDF lists `31 October 2026`.
- **External citations & timestamps:** Report references 2–29 were not verified online (offline compliance); Dec GPU interruption/reboot timestamps are outside repo logs.
- **Untracked local file:** `tests/test_oom_retry.py` sits untracked in the working tree.

---

## 6. Pending Work Queue

- Re-run `time` (`t_reg`), `group`, `apex_cluster`, ablations, MintA and optional `Dom-BERT-Lite` on A100; regenerate `env_manifest.json` so one consistent run covers all splits.
- Ingest multi-month, single-source DNS telemetry to unblock valid `T -> T+1` continual learning (O2).
- Redesign MintA objective and fix `0.0` FPR logging in `src/hdg/eval/attack.py` (O5).
- Benchmark `EmbeddingXGBStacker` end-to-end on CPU over `500` queries and run a shadow-DNS trial.

---

*Maintenance: Keep under ~150 lines. Prune resolved items periodically, promote enduring rules into `AGENTS.md` and never commit secrets.*
