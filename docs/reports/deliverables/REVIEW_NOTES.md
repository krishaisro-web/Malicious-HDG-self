# REVIEW_NOTES.md (Intern Only — Do NOT Submit to ISRO)

These notes document every revision made to the deliverables, every unresolved `[TO CONFIRM]` item, every conflict between the three project versions (`dec-21-final`, `dec-18-partial`, `main`) and tough questions a reviewer or scientist may raise along with honest answers.

**Reminder:** Remove or keep this file strictly outside the submission folder and public releases when handing deliverables to your guide/SRTD (note: it is currently tracked locally in `main`). Submit only:
- `Malicious_HDG_Final_Report_Revised.docx` (and `.pdf` if requested)
- `Malicious_HDG_Handover_Guide_Revised.docx` (and `.pdf` if requested)
- `Malicious_HDG_1pager_PPT.pptx` (and `.pdf` if requested)

---

## 1. What Changed and Why

| Area | Original Draft | Revised Deliverable | Why |
|---|---|---|---|
| **Cover page** | Generic placeholders (`[Author Full Name]`, `[SAC LOGO PLACEHOLDER]`, etc.) | Populated from your attached frontpage PDF + Certificate DOCX with real SAC and ISRO logos | Exact ISRO SAC submission format. |
| **Document structure & styles** | Pandoc export styles (`Compact`, `FirstParagraph`, `BodyText`), manual bullet TOC, no List of Tables/Figures, comments XML present | Genuine Word styles (`Heading 1`, `Heading 2`, `Heading 3`, `Normal`, `Caption`, `TOC1–3`, `TableofFigures`), mapped TOC / List of Tables / List of Figures with exact PDF-verified page numbers, real `SEQ Figure`/`SEQ Table` captions, Roman front matter + Arabic main body, clean running header/footer, all comments & author metadata stripped | Matches your formatting request and Word Navigation Pane / auto-update requirements. |
| **Table styling** | Monochrome markdown borders | Light steel-blue header (`#DCE3EC`), thin `#8FA1B3` grid borders, subtle `#F3F6FA` zebra striping, Times New Roman, `tblHeader` repeat + `cantSplit` | Matches your attached reference table image. |
| **Graph & dataset counts** | Mixed pre-deduplication figures (`931,153`, `~3.59M` nodes + `503k` apex, `~12.7M` edges, `~8.24:1` ratio) | Exact verified counts from `preflight_verification.json` & parsing logs (`931,153` raw → `916,326` unique FQDNs, `2,768,929` nodes, `11,642,748` edges, `11.00%` malware, `8.09:1` ratio) | Eliminates contradictions across Chapters 1, 2, 4, 8 and 9. |
| **Figures & output charts** | `fig3` literally contained `(/data Symlinks Before mkdir)`; `fig2`/`fig5` had stale `930k`/`12.7M`/`1.47M` counts; `fig6` said `500 Queries` only; no data charts in Ch 8 | Audited and updated all 7 diagrams (`fig1`–`fig7`, matching 5-colour pastel palette; crisp rounded-card renders for `fig6`/`fig7`); added 6 clean Storytelling-with-Data charts (`fig08`–`fig13`), including per-seed dot-and-cap **Fig 9** and final 21 Dec phase-breakdown + log-scale **Fig 11**; organized everything under `docs/reports/figures/` (`mermaid_sources/`, `results/`, `README.md`) | Fixes stale/forbidden visuals, maximizes 2-second readability and removes the `18 Dec` error spotlight. |
| **18 Dec error spotlight removed** | Highlighted `18 Dec` `df.iloc` `61.27 ms` bug vs `21 Dec` `7.65 ms` fix in Fig 11, Abstract, Table 4, §8.4, Discussion, Conclusion and PPT | Removed from all submission deliverables (`Malicious_HDG_Final_Report_Revised`, `Malicious_HDG_1pager_PPT`, `fig11_cpu_latency.png`), presenting the final `21 Dec 2026` `7.65 ms` benchmark directly | Matches your explicit preference not to foreground an intermediate coding error; historical record remains in this internal note and `archive_nov2026_ref/`. |
| **1-slide PPT & Handover Guide** | Wrapped pipeline labels, orphan wrap on KPI card, 6-page handover with half-empty pages 3 & 6 | Polished 1-slide PPT (forced 2-line pipeline boxes, colour key, crisp chevron arrows, clean KPI cards, cohesive `LIMITATIONS`/`NEXT STEPS` headers, `ATTN` seed 777 CI note); rebalanced Handover Guide to a full **5 pages** with status summary, single-line MD5 table, complete organized directory map, quick troubleshooting table and dead-ends-not-to-repeat | Projection-ready poster readability and zero awkward blank pages. |
| **Repository & branch consolidation** | Three diverged branches (`main`, `results-dec18-partial`, `results-dec21-final`), cluttered `docs/`, outdated `README.md`/`AGENTS.md`/`CHANGELOG.md`, single-author `LICENSE` | Merged all branches into `main`, combined `results/real_gpu/` (22 active tables + 18 archived Nov files in `archive_nov2026_ref/` + `README.md`), removed superseded `docs/archive/`, added `docs/guides/` + `docs/README.md`, rewrote `README.md`, split `AGENTS.md` + `MEMORY.md`, updated `CHANGELOG.md` (Keep a Changelog 1.1.0), kept MIT `LICENSE` (both copyrights) and added `NOTICE` | Single clean source of truth matching the report. |
| **O5 Adversarial status** | Marked `MET (82.1% recovery)` and claimed recall `0.823 → 0.918`, FPR `0.094% → 0.385%` | Reclassified **`INCONCLUSIVE (confounded)`**; unsupported recall/FPR numbers removed | `Δ_att = +0.0474` (attack *raised* undefended F1) and `Def. Gain = −0.0396`; `0.823/0.918/0.094/0.385` were unrelated epoch log numbers, NOT in `attack_results.json`. |
| **O1 FPR CI verification** | Point estimates only in Table 8.2/8.4; `rpz_summary.md` rounded `0.097%` to `0.10%` | Added exact 95% Clopper-Pearson intervals (`SAGE`: all 5 seeds ≤ `0.093%`; `SAGE_GUARD`: all ≤ `0.092%`; `RPZ`: `44/61,164`, exact 2-sided upper **`0.0966%`**, 1-sided **`0.0925%`**; **`ATTN` seed 777 fails CI at `0.1053%` 1-sided / `0.1084%` 2-sided**) | Proves O1 honestly for `SAGE`/`SAGE_GUARD`/RPZ and catches `ATTN`'s marginal failure. |
| **O2 Temporal validity** | Stated F1 dropped `0.6239 → 0.0463` without showing monthly class coverage | Added Table 11 (`streaming_eval.json`) showing 7 of 8 months are single-class and `time` tests only `2023-12` (`1.43%` prevalence vs `11.00%` random) | Prevents conflating base-rate shift with temporal shift. |
| **Ch 8.2 mixed runs** | Put Dec 5-seed models and Nov single-seed `ATTN`-based `XGBStacker`/`CVaR pAUC` in one table | Separated into Table 9 (Dec 5-seed) and Table 15 (Nov single-seed 42 `gnn_attn_random_seed_42.pt`, noting both FPRs `0.113%`/`0.107%` exceed `0.1%`) | No apples-to-oranges mixing. |
| **Ch 7.2 & 8.4 latency** | Claimed `500` queries / `20` warmup and `SHetGCN + EmbeddingXGBStacker` full stack | Corrected to **`50` queries / `5` warmup** for Dec (`500`/`20` for Nov `7.92 ms`) and **`full_stack_shetgcn_only`** (no stacker timed) | Matches `latency_results.json` exactly. |
| **Forbidden terms stripped** | Contained server hostname, username `rohit`, `/home/...`, `/data/...`, HTML comment with commit hashes (`0e4e5fb` to `1c16def`), `repository`, `Github`, `HEAD`, `1c16def` in handover guide | All stripped; `"Github": 1124` feed renamed `"public community blocklist collections"` in prose | Strict ISRO compliance check passed. |
| **Prose polish (`humanizer`)** | Contained AI phrasing, em-dash chains, Oxford commas, US/UK mixes | Plain, direct Indian English (no comma before `and`, `-ise`/`-our`/`-re`, no stock AI buzzwords, numbers/tables untouched) | Reads like a careful engineer, not generated text. |

---

## 2. Every `[TO CONFIRM]` Item

1. **Internship end date mismatch (CRITICAL):**
   - Your **attached frontpage PDF** (`Report Frontpage_Krisha_SRTD.pdf`) prints: `07 September 2026 to 31 October 2026`.
   - Your **Certificate DOCX** (`Krisha_Antala_RS03799_Certificate.docx`) prints: `07 September, 2026 to 31 December, 2026` (four months).
   - **Action taken:** Used `07 September 2026 to 31 December 2026` (matches the Certificate and December experiment dates). **Double-check with SRTD/your guide before printing the final cover page.**
2. **Certificate university spelling typo:** `Krisha_Antala_RS03799_Certificate.docx` spells `"P.P Svanai University"` — corrected to `P. P. Savani University` in deliverables.
3. **PyTorch version mismatch:** November `env_manifest.json`, `device_parity.json` and November `latency_results.md` report **`2.5.1+cu121`**; December 18 and 21 `latency_results.json` report **`2.13.0+cu129`**. Because `env_manifest.json` was not regenerated in December, confirm which environment ran the December CPU latency script.
4. **December GPU hardware interruption timestamps:** Earlier report text cited `05:09:52 IST` on 18 December, reboot at `09:22:56 IST`, and A100 absence after a 20 December reboot. No log file inside the workspace contains those timestamps, so they were **not** asserted as verified facts. Confirm from server syslogs if you wish to cite exact times.
5. **Exact discarded subdomain count & `no_ip` share on 916,326 cohort:** Earlier internal notes reported `~428,226` subdomains and `16.95%` `no_ip` (`12,784 / 75,439`) on an older 503k-domain cohort. Re-verify on the final `916,326`-domain parquet table when you next access the server.
6. **Exact RPZ benign overlap:** `rpz_summary.json` lists `86` domains inside `top_sources` from benign lists (`61` Umbrella, `13` benign_groundtruth2312, `12` Alexa). Confirm whether these represent false positives or dual-listed domains.
7. **Missing December per-seed run JSONs & paired TF-IDF JSON:** `results/real_gpu/runs/` still holds the 129 November JSON files (byte-for-byte identical across all three versions), and `baselines_results.json` / `SAGE vs TF-IDF` paired test JSON were not saved in the December snapshot.
8. **Student photo on 1-slide PPTX:** Left a clean framed `"Student Photo"` placeholder box — drop in your passport/headshot photo in PowerPoint before presenting.
9. **References 2–29:** Exact full author lists, page numbers, volumes and DOIs could not be checked online under the no-web-search constraint. Only Ref 1 (DomainRadar v2 DOI `10.1016/j.dib.2025.112062`, Zenodo `10.5281/zenodo.14332167`) is verified directly inside workspace files. Verify Refs 2–29 on Google Scholar / publisher sites before final submission if your guide requires full bibliographies.

---


10. **Zenodo DOI conflict:** `docs/guides/ENGINEERING_DECISIONS.md` cites `10.5281/zenodo.10629548`, whereas `README.md`, `NOTICE`, `CHANGELOG.md` and the report cite `10.5281/zenodo.14332167` (verify canonical record if cited externally).
11. **Untracked local test & `REVIEW_NOTES.md` exclusion:** `tests/test_oom_retry.py` remains untracked locally; remember to exclude `REVIEW_NOTES.md` before sending deliverables or making the repository public.
12. **All 7 Mermaid diagrams & month label (`2022-12`):** All diagrams (`fig1`–`fig7`) audited against the codebase, and Table 11 first month corrected from `2023-01` to exact `streaming_eval.json` key `2022-12` (`49,414` benign-only records).

## 3. Conflicts Between Versions and Values Chosen

| Conflict | `main` (Nov 30) | `dec-18-partial` | `dec-21-final` | Value Used & Why |
|---|---|---|---|---|
| **SAGE Random ROC-AUC** | `0.9164 ± 0.0191` (loss diverged: `0.239 → 0.462` s42) | `0.9866 ± 0.0011` | `0.9866 ± 0.0011` | **Dec (`0.9866`)** for O3; **Nov (`0.9164`)** kept separately in Table 10 so cross-split drops are compared against their own same-run baseline. |
| **SAGE vs XGBoost Tabular** | `−0.0661` (SAGE lost) | `+0.0461` (SAGE won) | `+0.0461` (SAGE won) | **Dec (`+0.0461`)** as headline; Nov loss disclosed transparently. |
| **ATTN Random ROC-AUC** | `0.9038 ± 0.0210` | `0.9833 ± 0.0014` | `0.9833 ± 0.0014` | **Dec (`0.9833`)** for O3; Nov in Table 10. |
| **RPZ Certification** | `BLOCKED` (`50/27,672`, Wilson `0.238%`, 0 rules) | `SUCCESS` (`44/61,164`, CP `0.097%`, 7,656 rules) | Same (`rpz_summary.md` added) | **Dec (`SUCCESS`, `0.097%` exact upper)**; Nov fail-closed block cited as verification of gate behaviour. |
| **CPU Latency (`[5,2]`, BS=1, T=1)** | `7.92 ms` mean, `20.93 ms` P95 (`500q`/`20w`) | `61.27 ms` mean (`50q`/`5w`, `df.iloc`) | `7.65 ms` mean, `18.26 ms` P95 (`50q`/`5w`, `x_table`) | **Dec 21 (`7.65 ms`)** as final code output; Dec 18 (`61.27 ms`) as before-fix baseline; Nov (`7.92 ms`, `500q`) noted alongside for larger-sample comparison. |
| **Cross-split / Ablation / Attack / Stop Rules** | Present | Deleted | Deleted | **Nov (`main`)** used transparently because no code changed except `latency.py` and the GPU failed in Dec. |
| **CESNET benign record count** | Raw `461,388` | Raw `461,388` | Raw `461,388` | Used `461,388` (verified in log) and noted paper cites `461,338` (50-record difference). |

---

## 4. Tough Reviewer Questions & Honest Answers

1. **Q: Why did you mix December random-split results with November cross-split/ablation/attack results?**
   *A:* Only one line of logic changed between the two runs (replacing Pandas `.iloc` with tensor lookup in `src/hdg/eval/latency.py`, which does not touch training or evaluation). The A100 GPU failed during December before Stages 04b–06 could finish, and GPU access could not be re-requested. Every table explicitly labels which run produced it, and cross-split drops in Table 10 compare against November's own random baseline rather than December's.
2. **Q: Why did `SAGE` jump from `0.9164` in November to `0.9866` in December if the code did not change?**
   *A:* Training logs prove the November run experienced loss divergence / early stopping (seed 42 train loss climbed `0.2393 → 0.4618`, stopping at epoch 99; seed 777 hit `0.8302`), whereas all five December runs converged smoothly (`0.0536 → 0.0102` over 138–200 epochs). Note that even the 30-epoch reduced-budget `full_sage` ablation in November hit `0.9788 ± 0.0005`.
3. **Q: Is `O2` (temporal generalisation) actually measuring temporal drift?**
   *A:* Only partially. Seven of eight `t_month` windows are single-class; December 2023 (`1.43%` malware) is the only mixed-class month. Thus the F1 drop from `0.6239` (11.0% random) to `0.0463` (1.43% time) mixes a 7.7× base-rate change with temporal/source shift (`Umbrella` vs `CESNET` AUC = `0.9289`). Both valid `T→T+1` testing and streaming require multi-month balanced telemetry.
4. **Q: Why is `O5` not marked `MET` when the script printed `82.1%` recovery?**
   *A:* `attack_results.json` shows the attack *raised* undefended F1 from `0.8025` to `0.8499` (`k = 2`), so `Δ_att = +0.0474` is positive, and `GNNGuard` actually lowered F1 relative to undefended (`Def. Gain = −0.0396`). Dividing by a small positive `Δ_att` produces misleading ratios (even `417.1%` at `k = 1`). Logging also recorded `0.0` FPR across all rows, so the evaluation needs to be fixed and re-run before claiming adversarial defence.
5. **Q: Can you claim `FPR ≤ 0.1%` for all GNN models?**
   *A:* For `SAGE` (all 5 seeds exact 2-sided upper ≤ `0.0931%`), `SAGE_GUARD` (≤ `0.0922%`) and the Stage 10 RPZ split (`44/61,164`, exact 2-sided upper `0.0966%`, 1-sided `0.0925%`), yes. For `ATTN`, seed 777's point estimate is `0.0899%`, but its exact 95% upper bound is `0.1053%` (1-sided) / `0.1084%` (two-sided), so it fails the strict CI bound.
6. **Q: Do the ablation results prove every entity type is necessary?**
   *A:* No. Only three drops exceed seed noise and survive Holm-Bonferroni correction: removing all edges (`−0.0237`), removing lexical features (`−0.0081`) and removing TLS certificates (`−0.0020`). Removing nameservers, ASNs or registrars individually changes AUC by ≤ `0.0009`, reflecting redundancy among co-hosted infrastructure signals.
7. **Q: Is `7.65 ms` true end-to-end production DNS latency?**
   *A:* It is true CPU-only `SHetGCN` + `[5, 2]` CSR ego-subgraph lookup/build/forward latency on a server-class Xeon Gold 6430 (single thread, `BS = 1`), measured on **50 queries** (`5` warmup). It does **not** include network I/O, live RDAP/WHOIS lookups or `EmbeddingXGBStacker`, and tail percentiles (P95/P99) should be re-measured on ≥ 500 queries (the November 500-query run gave `7.92 ms` mean, `20.93 ms` P95).
8. **Q: Are the pooled McNemar and bootstrap p-values (`p = 0.0`) completely independent?**
   *A:* No. Random-split test folds overlap across the five seeds, inflating pooled degrees of freedom (the JSON output prints an explicit warning). Per-seed significance (`5/5` seeds vs XGBoost, `4/5` vs ATTN) is the cleaner evidence.
