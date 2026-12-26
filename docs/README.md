# Documentation Index

Single index for all project documentation. Root-level files stay in place because `README.md`, `src/`, `pipeline/` and `tools/` reference them directly.

## Core Operational Docs (Root)

| File | Purpose | Referenced By |
| :--- | :--- | :--- |
| `ASSUMPTIONS.md` | Dataset assumptions and verification fields | `README.md` |
| `GPU_ADAPTATION_PLAN.md` | Mandatory GPU constraints, strict FP32 rules and phase gates | `src/hdg/device.py`, `pipeline/run_real_gpu.sh`, `tools/` |
| `HP_THIN_CLIENT_GUIDE.md` | CPU-constrained thin-client tuning guide | `README.md`, `RUN_ON_REAL_DATA.md` |
| `RUN_ON_REAL_DATA.md` | End-to-end runbook for real DomainRadar v2 runs | `README.md` |
| `analysis_plan.md` | Pre-committed statistical endpoints and stop rules | `pipeline/04b_stop_rules.py`, `pipeline/11_make_report.py` |
| `latency.md` | Bounded ego-subgraph CPU inference methodology | `pipeline/07_latency_eval.py` |

## Active Subfolders

- **`guides/`** — Active background, scope and design guides:
  - `ENGINEERING_DECISIONS.md` — Dataset semantics, citations and methodology decisions *(note: cites Zenodo `10.5281/zenodo.10629548`, whereas `AGENTS.md`/`CHANGELOG.md` and report cite `10.5281/zenodo.14332167` — verify canonical record if cited externally)*.
  - `MALICIOUS_HDG_EXECUTIVE_SYSTEM_GUIDE.md` & `.pdf` — High-level system walkthrough (uses `docs/figures/mermaid/`).
  - `problem_scope.md` — Formal binary classification task definition (DomainRadar v2, not DGArchive).
- **`done/`** — Completed Phase 3 architectural RFCs (`RFC-001` dual-tier subdomain hierarchy, `RFC-002` class imbalance & F1, `RFC-003` feature engineering & generalisation) with its own `README.md`.
- **`figures/mermaid/`** — Mermaid sources/renders linked by `guides/MALICIOUS_HDG_EXECUTIVE_SYSTEM_GUIDE.md`.
- **`reports/`** — Internship report workspace:
  - `deliverables/` — Final revised report (`.docx`/`.pdf`), handover guide (`.docx`/`.pdf`), 1-slide PPT (`.pptx`/`.pdf`) and internal `REVIEW_NOTES.md`.
  - `figures/` — Report diagrams (`fig1`–`fig7`), `mermaid_sources/`, `results/` (Figures 8–13 and PPT summary chart) and `README.md`.
  - `reference/` — Past intern's reference files (untouched).
  - Original report drafts, certificate and frontpage PDF (preserved untouched).

## Repository Root Files

- `AGENTS.md` — Current operational instructions, cluster boundaries and verified graph/run specs for agents.
- `CHANGELOG.md` — Chronological release and phase history (no longer duplicated inside `AGENTS.md`).
- `LICENSE` — MIT License retaining original `ps-learner` copyright plus derivative copyright notice.
- `NOTICE` — Attribution, modification summary and third-party dataset notice.
