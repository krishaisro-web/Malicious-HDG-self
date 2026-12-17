#!/usr/bin/env python3
"""
Malicious-HDG: Multi-Seed Baseline Benchmarking Suite.

Scientific Purpose & Baseline Architectures:
--------------------------------------------
Evaluates 6 classical and deep learning baselines across identical evaluation splits and random seeds
to establish comparative performance benchmarks and quantify the marginal gain of heterogeneous graphs (Objective O3):
1. `tfidf_logreg_e2ld`:
   - Character n-gram (2-5) TF-IDF vectorization on effective second-level domains (e2LDs)
     coupled with L2-regularized Logistic Regression.
   - Tests pure lexical lexical patterns (e.g., character perplexity, typosquatting).
2. `xgboost_tabular`:
   - Gradient boosted trees trained on tabular network and DNS features (no lexical stats).
   - Tests classical non-relational cyber telemetry.
3. `xgboost_tabular_lexical`:
   - State-of-the-art tabular baseline combining network flags, TTLs, certificates, and lexical features.
   - Primary reference model for Objective O3 statistical superiority tests (paired McNemar & bootstrap Delta AUC).
4. `single_feat_length`:
   - Univariate domain character length baseline (tests if length alone explains malicious clustering).
5. `single_feat_no_ip`:
   - Univariate DNS resolution failure indicator (tests whether inactive/parked domains dominate).
6. `mlp_no_edges`:
   - Multi-layer perceptron using identical node feature projections as HeteroGNN, but with
     zero message passing (edges dropped), strictly isolating the value of relational cyber topology.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd

from src.hdg.training.baselines import (
    run_tfidf_lexical_baseline,
    run_xgboost_baseline,
    run_single_feature_baseline,
    run_mlp_no_edges_baseline,
    run_1d_cnn_dga_baseline,
    run_gba_label_prop_baseline,
    run_svd_mf_baseline,
    run_mantis_bipartite_baseline,
    run_hindom_metapath_baseline,
)
from src.hdg.config import (
    load_config,
    get_resolved_paths,
    init_thread_pool,
    should_skip_run,
    save_run_result
)
from src.hdg.data.graph import apply_split_scaling
from src.hdg.data.splits import random_stratified_split


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Baselines on identical splits.")
    parser.add_argument("--fixture", action="store_true", help="Run against data_fixture/")
    parser.add_argument("--smoke", action="store_true", help="Run in smoke test mode")
    parser.add_argument("--thin-client", action="store_true", help="Run with HP Thin Client profile")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML")
    parser.add_argument("--device", type=str, default="cpu", help="Device for neural/graph baselines ('cpu', 'cuda', 'cuda:N')")
    parser.add_argument("--single-seed", type=int, default=None, help="Run single seed only")
    parser.add_argument("--max-domains", type=int, default=None, help="Cap total domains")
    parser.add_argument("--out-dir", type=str, default=None, help="Directory to save output tables and runs")
    parser.add_argument("--force", action="store_true", help="Overwrite existing cached runs")
    args = parser.parse_args()

    init_thread_pool()
    cfg = load_config(args.config)
    paths = get_resolved_paths(cfg, is_fixture=args.fixture, is_smoke=args.smoke, root_dir=REPO_ROOT)

    from src.hdg.device import resolve_device, setup_shared_gpu_environment
    device = resolve_device(args.device)
    if device.type == "cuda":
        dev_idx = device.index if device.index is not None else 0
        mem_frac = os.environ.get("HDG_GPU_MEMORY_FRACTION", "auto")
        min_vram = float(os.environ.get("MIN_FREE_VRAM", "15.0"))
        setup_shared_gpu_environment(dev_idx=dev_idx, memory_fraction=mem_frac, min_free_vram_gb=min_vram)

    if args.out_dir is not None:
        paths.results_dir = Path(args.out_dir)

    out_dir = paths.results_dir / "tables"
    paths.check_write_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from src.hdg.data.graph import load_aligned_graph_cohort
    from src.hdg.cache import compute_experiment_fingerprint

    pfx = "[SMOKE] " if args.smoke else ("[FIXTURE] " if args.fixture else "[REAL] ")
    graph_file = paths.processed_dir / "heterodata.pt"
    if graph_file.exists():
        print(f"{pfx}Loading aligned graph-cohort bundle from {paths.processed_dir}...")
        base_graph, df, manifest = load_aligned_graph_cohort(paths.processed_dir)
    else:
        parquet_file = paths.processed_dir / "domains.parquet"
        if not parquet_file.exists():
            raise FileNotFoundError(f"Domains file not found: {parquet_file}")
        print(f"{pfx}Loading {parquet_file}...")
        df = pd.read_parquet(parquet_file)
        max_d = args.max_domains or (5000 if args.smoke else cfg.get("graph", {}).get("max_domains"))
        if max_d is not None and len(df) > max_d:
            df = df.sample(n=max_d, random_state=42).reset_index(drop=True)
        base_graph = None

    if args.single_seed is not None:
        seeds = [args.single_seed]
    elif args.smoke:
        seeds = [42]
    else:
        seeds = cfg.get("randomness", {}).get("evaluation_seeds", [42, 1337, 2024, 777, 999])

    print(f"{pfx}Running baselines across {len(seeds)} seed(s): {seeds}...")

    models = [
        "tfidf_logreg_e2ld",
        "xgboost_tabular",
        "xgboost_tabular_lexical",
        "single_feat_length",
        "single_feat_no_ip",
        "1d_cnn_dga",
        "mlp_no_edges",
        "gba_label_prop",
        "svd_mf_embed",
        "mantis_bipartite",
        "hindom_metapath",
    ]
    results_by_model: Dict[str, List[Dict[str, Any]]] = {m: [] for m in models}

    for s in seeds:
        print(f"\n--- Evaluating Seed {s} ---")
        splits = random_stratified_split(df["label"].to_numpy(), seed=s)
        pq_inputs = [paths.processed_dir / "domains.parquet"] if (paths.processed_dir / "domains.parquet").exists() else []

        # 1. TF-IDF + Logistic Regression
        r_name = f"baseline_tfidf_logreg_seed_{s}"
        exp_fp = compute_experiment_fingerprint(
            cfg,
            stage="baseline_tfidf_logreg",
            input_files=pq_inputs,
            extra_dict={"seed": s}
        )
        need_rerun = args.force or not should_skip_run(paths.results_dir, r_name, force=args.force, expected_fingerprint=exp_fp)
        if not need_rerun:
            try:
                with open(paths.results_dir / "runs" / f"{r_name}.json", "r", encoding="utf-8") as f:
                    res_tfidf = json.load(f)
                if "predictions" not in res_tfidf:
                    need_rerun = True
            except Exception:
                need_rerun = True

        if need_rerun:
            res_tfidf, y_test, test_probs = run_tfidf_lexical_baseline(df, splits, cfg, seed=s)
            y_pred = (test_probs >= res_tfidf["threshold"]).astype(int)
            res_tfidf["experiment_fingerprint"] = exp_fp
            res_tfidf["predictions"] = {
                "y_true": y_test.tolist(),
                "y_prob": test_probs.tolist(),
                "y_pred": y_pred.tolist()
            }
            save_run_result(paths.results_dir, r_name, res_tfidf)

        results_by_model["tfidf_logreg_e2ld"].append(res_tfidf)
        print(f"  [TF-IDF LogReg] ROC-AUC: {res_tfidf['roc_auc']:.4f}, F1: {res_tfidf['f1']:.4f}")

        # 2. XGBoost Tabular
        r_name = f"baseline_xgboost_tabular_seed_{s}"
        exp_fp = compute_experiment_fingerprint(
            cfg,
            stage="baseline_xgboost_tabular",
            input_files=pq_inputs,
            extra_dict={"seed": s, "use_lexical": False}
        )
        need_rerun = args.force or not should_skip_run(paths.results_dir, r_name, force=args.force, expected_fingerprint=exp_fp)
        if not need_rerun:
            try:
                with open(paths.results_dir / "runs" / f"{r_name}.json", "r", encoding="utf-8") as f:
                    res_xgb_tab = json.load(f)
                if "predictions" not in res_xgb_tab:
                    need_rerun = True
            except Exception:
                need_rerun = True

        if need_rerun:
            res_xgb_tab, y_test, test_probs = run_xgboost_baseline(df, splits, cfg, use_lexical=False, seed=s)
            y_pred = (test_probs >= res_xgb_tab["threshold"]).astype(int)
            res_xgb_tab["experiment_fingerprint"] = exp_fp
            res_xgb_tab["predictions"] = {
                "y_true": y_test.tolist(),
                "y_prob": test_probs.tolist(),
                "y_pred": y_pred.tolist()
            }
            save_run_result(paths.results_dir, r_name, res_xgb_tab)

        results_by_model["xgboost_tabular"].append(res_xgb_tab)
        print(f"  [XGBoost Tabular] ROC-AUC: {res_xgb_tab['roc_auc']:.4f}, F1: {res_xgb_tab['f1']:.4f}")

        # 3. XGBoost Tabular + Lexical
        r_name = f"baseline_xgboost_lexical_seed_{s}"
        exp_fp = compute_experiment_fingerprint(
            cfg,
            stage="baseline_xgboost_lexical",
            input_files=pq_inputs,
            extra_dict={"seed": s, "use_lexical": True}
        )
        need_rerun = args.force or not should_skip_run(paths.results_dir, r_name, force=args.force, expected_fingerprint=exp_fp)
        if not need_rerun:
            try:
                with open(paths.results_dir / "runs" / f"{r_name}.json", "r", encoding="utf-8") as f:
                    res_xgb_all = json.load(f)
                if "predictions" not in res_xgb_all:
                    need_rerun = True
            except Exception:
                need_rerun = True

        if need_rerun:
            res_xgb_all, y_test, test_probs = run_xgboost_baseline(df, splits, cfg, use_lexical=True, seed=s)
            y_pred = (test_probs >= res_xgb_all["threshold"]).astype(int)
            res_xgb_all["experiment_fingerprint"] = exp_fp
            res_xgb_all["predictions"] = {
                "y_true": y_test.tolist(),
                "y_prob": test_probs.tolist(),
                "y_pred": y_pred.tolist()
            }
            save_run_result(paths.results_dir, r_name, res_xgb_all)

        results_by_model["xgboost_tabular_lexical"].append(res_xgb_all)
        print(f"  [XGBoost Tabular+Lexical] ROC-AUC: {res_xgb_all['roc_auc']:.4f}, F1: {res_xgb_all['f1']:.4f}")

        # 4. Single-feature length
        r_name = f"baseline_single_length_seed_{s}"
        exp_fp = compute_experiment_fingerprint(
            cfg,
            stage="baseline_single_length",
            input_files=pq_inputs,
            extra_dict={"seed": s, "feature": "length"}
        )
        need_rerun = args.force or not should_skip_run(paths.results_dir, r_name, force=args.force, expected_fingerprint=exp_fp)
        if not need_rerun:
            try:
                with open(paths.results_dir / "runs" / f"{r_name}.json", "r", encoding="utf-8") as f:
                    res_len = json.load(f)
                if "predictions" not in res_len:
                    need_rerun = True
            except Exception:
                need_rerun = True

        if need_rerun:
            res_len, y_test, test_probs = run_single_feature_baseline(df, splits, feature_name="length", seed=s)
            y_pred = (test_probs >= res_len["threshold"]).astype(int)
            res_len["experiment_fingerprint"] = exp_fp
            res_len["predictions"] = {
                "y_true": y_test.tolist(),
                "y_prob": test_probs.tolist(),
                "y_pred": y_pred.tolist()
            }
            save_run_result(paths.results_dir, r_name, res_len)

        results_by_model["single_feat_length"].append(res_len)
        print(f"  [Single-Feat Length] ROC-AUC: {res_len['roc_auc']:.4f}, F1: {res_len['f1']:.4f}")

        # 5. Single-feature no_ip
        r_name = f"baseline_single_no_ip_seed_{s}"
        exp_fp = compute_experiment_fingerprint(
            cfg,
            stage="baseline_single_no_ip",
            input_files=pq_inputs,
            extra_dict={"seed": s, "feature": "no_ip"}
        )
        need_rerun = args.force or not should_skip_run(paths.results_dir, r_name, force=args.force, expected_fingerprint=exp_fp)
        if not need_rerun:
            try:
                with open(paths.results_dir / "runs" / f"{r_name}.json", "r", encoding="utf-8") as f:
                    res_noip = json.load(f)
                if "predictions" not in res_noip:
                    need_rerun = True
            except Exception:
                need_rerun = True

        if need_rerun:
            res_noip, y_test, test_probs = run_single_feature_baseline(df, splits, feature_name="no_ip", seed=s)
            y_pred = (test_probs >= res_noip["threshold"]).astype(int)
            res_noip["experiment_fingerprint"] = exp_fp
            res_noip["predictions"] = {
                "y_true": y_test.tolist(),
                "y_prob": test_probs.tolist(),
                "y_pred": y_pred.tolist()
            }
            save_run_result(paths.results_dir, r_name, res_noip)

        results_by_model["single_feat_no_ip"].append(res_noip)
        print(f"  [Single-Feat No-IP] ROC-AUC: {res_noip['roc_auc']:.4f}, F1: {res_noip['f1']:.4f}")

        # 5b. 1D-CNN DGA Detector (PPT Slide 7 Prior Work)
        r_name = f"baseline_1d_cnn_dga_seed_{s}"
        exp_fp = compute_experiment_fingerprint(
            cfg,
            stage="baseline_1d_cnn_dga",
            input_files=pq_inputs,
            extra_dict={"seed": s},
        )
        need_rerun = args.force or not should_skip_run(paths.results_dir, r_name, force=args.force, expected_fingerprint=exp_fp)
        if not need_rerun:
            try:
                with open(paths.results_dir / "runs" / f"{r_name}.json", "r", encoding="utf-8") as f:
                    res_cnn = json.load(f)
                if "predictions" not in res_cnn:
                    need_rerun = True
            except Exception:
                need_rerun = True
        if need_rerun:
            epochs_cnn = 2 if (args.smoke or args.fixture) else 15
            res_cnn, y_test, test_probs = run_1d_cnn_dga_baseline(df, splits, cfg, epochs=epochs_cnn, seed=s, device=device)
            y_pred = (test_probs >= res_cnn["threshold"]).astype(int)
            res_cnn["experiment_fingerprint"] = exp_fp
            res_cnn["predictions"] = {
                "y_true": y_test.tolist(),
                "y_prob": test_probs.tolist(),
                "y_pred": y_pred.tolist(),
            }
            save_run_result(paths.results_dir, r_name, res_cnn)
        results_by_model["1d_cnn_dga"].append(res_cnn)
        print(f"  [1D-CNN DGA] ROC-AUC: {res_cnn['roc_auc']:.4f}, F1: {res_cnn['f1']:.4f}")

        # 6-10. Graph-dependent Baselines (MLP, GBA, Qin SVD-MF, MANTIS Bipartite, HinDom Metapath)
        if base_graph is not None:
            epochs_graph_base = 3 if (args.smoke or args.fixture) else 30
            graph_specs = [
                ("mlp_no_edges", "baseline_mlp_no_edges", lambda sg: run_mlp_no_edges_baseline(sg, splits, df, cfg, epochs=epochs_graph_base, seed=s, device=device)),
                ("gba_label_prop", "baseline_gba_label_prop", lambda sg: run_gba_label_prop_baseline(sg, splits, df, seed=s)),
                ("svd_mf_embed", "baseline_svd_mf_embed", lambda sg: run_svd_mf_baseline(sg, splits, df, seed=s)),
                ("mantis_bipartite", "baseline_mantis_bipartite", lambda sg: run_mantis_bipartite_baseline(sg, splits, df, cfg, epochs=epochs_graph_base, seed=s, device=device)),
                ("hindom_metapath", "baseline_hindom_metapath", lambda sg: run_hindom_metapath_baseline(sg, splits, df, cfg, epochs=epochs_graph_base, seed=s, device=device)),
            ]
            scaled_g = None
            for m_key, stg_name, fn_run in graph_specs:
                r_name = f"{stg_name}_seed_{s}"
                exp_fp = compute_experiment_fingerprint(
                    cfg,
                    stage=stg_name,
                    input_files=[paths.processed_dir / "heterodata.pt"],
                    extra_dict={"seed": s},
                )
                need_rerun = args.force or not should_skip_run(paths.results_dir, r_name, force=args.force, expected_fingerprint=exp_fp)
                if not need_rerun:
                    try:
                        with open(paths.results_dir / "runs" / f"{r_name}.json", "r", encoding="utf-8") as f:
                            res_g = json.load(f)
                        if "predictions" not in res_g:
                            need_rerun = True
                    except Exception:
                        need_rerun = True
                if need_rerun:
                    if scaled_g is None:
                        scaled_g, _ = apply_split_scaling(base_graph, splits.train_indices)
                    res_g, y_test, test_probs = fn_run(scaled_g)
                    y_pred = (test_probs >= res_g["threshold"]).astype(int)
                    res_g["experiment_fingerprint"] = exp_fp
                    res_g["predictions"] = {
                        "y_true": y_test.tolist(),
                        "y_prob": test_probs.tolist(),
                        "y_pred": y_pred.tolist(),
                    }
                    save_run_result(paths.results_dir, r_name, res_g)
                results_by_model[m_key].append(res_g)
                print(f"  [{m_key}] ROC-AUC: {res_g['roc_auc']:.4f}, F1: {res_g['f1']:.4f}")
            if scaled_g is not None:
                del scaled_g

        import gc
        gc.collect()
        if device.type == "cuda":
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Aggregate mean +/- std across seeds
    aggregated: Dict[str, Any] = {}
    for m_name, runs in results_by_model.items():
        if not runs:
            continue
        aucs = [r["roc_auc"] for r in runs]
        f1s = [r["f1"] for r in runs]
        prs = [r["pr_auc"] for r in runs]
        aggregated[m_name] = {
            "num_seeds": len(runs),
            "roc_auc_mean": round(float(np.mean(aucs)), 4),
            "roc_auc_std": round(float(np.std(aucs)), 4),
            "f1_mean": round(float(np.mean(f1s)), 4),
            "f1_std": round(float(np.std(f1s)), 4),
            "pr_auc_mean": round(float(np.mean(prs)), 4),
            "pr_auc_std": round(float(np.std(prs)), 4),
            "runs": runs
        }

    # Save JSON
    json_path = out_dir / "baselines_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(aggregated, f, indent=2)

    # Markdown Summary
    pfx_title = "[FIXTURE - meaningless] " if args.fixture else ""
    md_lines = [
        f"# {pfx_title}Baseline Model Evaluation (Identical Splits)",
        f"*Evaluated across {len(seeds)} seeded splits (mean ± std)*",
        "",
        "| Model | ROC-AUC | F1 Score | PR-AUC |",
        "|---|---|---|---|"
    ]
    for m_name, stat in aggregated.items():
        md_lines.append(
            f"| `{m_name}` | {stat['roc_auc_mean']:.4f} ± {stat['roc_auc_std']:.4f} | {stat['f1_mean']:.4f} ± {stat['f1_std']:.4f} | {stat['pr_auc_mean']:.4f} ± {stat['pr_auc_std']:.4f} |"
        )
    md_lines.append("")
    md_lines.append("> **Note**: All metrics represent multi-seed evaluations. Never report single best seed.")

    md_path = out_dir / "baselines_results.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"\n{pfx}=== BASELINES COMPLETE ===")
    print(f"Results JSON: {json_path}")
    print(f"Results Markdown: {md_path}")


if __name__ == "__main__":
    main()
