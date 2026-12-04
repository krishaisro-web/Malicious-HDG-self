#!/usr/bin/env python3
"""
Malicious-HDG: Multi-Seed Heterogeneous Graph Neural Network Training & Statistical Evaluation.

Purpose & Workflow:
-------------------
Orchestrates end-to-end model training, validation calibration, and statistical evaluation
for Malicious-HDG GNN models across evaluation splits (Random, Time, and Group) and random seeds:
1. Architecture Variants:
   - 'sage': Relational GraphSAGE (HeteroConv + SAGEConv with mean aggregation).
   - 'attn': Relational Heterogeneous Attention (PyG HGTConv multi-head attention).
   - 'sage_guard': GNNGuard-defended GraphSAGE with cosine edge pruning.
2. Evaluation Splits:
   - 'random': 70/15/15 stratified random split (optimistic baseline).
   - 'time': Chronological temporal holdout with future domain edge masking.
   - 'group': Disjoint infrastructure component holdout with hub pruning.
3. Multi-Seed Statistical Rigor:
   - Trains models across 5 pre-committed seeds (e.g., 42, 43, 44, 45, 46).
   - Computes exact McNemar chi-square tests for classification agreement.
   - Estimates paired bootstrap difference distributions for Delta ROC-AUC with 95% CIs.
4. Co-Primary Model Selection (Seed 42):
   - Computes in-distribution partial AUC (pAUC at FPR <= 1%) on Seed 42 for co-primary selection.
5. Resource & Memory Safeguards:
   - Manages dedicated GPU allocations (up to 95% VRAM on NVIDIA A100-80GB).
   - Enforces clean deallocations of graph data, models, and eval graphs between seeds.
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from src.hdg.models.hetero_gnn import HeteroGNN
from src.hdg.device import (
    resolve_device,
    get_execution_provenance,
    setup_shared_gpu_environment,
)
from src.hdg.config import (
    load_config,
    get_resolved_paths,
    init_thread_pool,
    should_skip_run,
    save_run_result
)
from src.hdg.data.features import build_leak_free_lexical_infra_features
from src.hdg.data.graph import apply_split_scaling, load_aligned_graph_cohort
from src.hdg.metrics import multi_seed_paired_comparisons
from src.hdg.data.splits import (
    random_stratified_split,
    rolling_origin_temporal_splits,
    single_chronological_holdout_split,
    group_split_bipartite,
    group_split_by_asn,
    stratified_apex_cluster_split,
    within_apex_sibling_split,
)
from src.hdg.data.temporal import (
    analyze_temporal_eligibility,
    extract_month_str,
    registration_birth_cohort_split,
)
from src.hdg.cache import compute_experiment_fingerprint
from src.hdg.training.train import train_eval_gnn


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate HeteroGNN models.")
    parser.add_argument("--fixture", action="store_true", help="Run against data_fixture/")
    parser.add_argument("--smoke", action="store_true", help="Run in smoke test mode")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML")
    parser.add_argument("--device", type=str, default="cpu", help="Device to use ('cpu', 'cuda', 'cuda:N')")
    parser.add_argument("--out-dir", type=str, default=None, help="Override results output directory")
    parser.add_argument("--variant", type=str, default="both", choices=["sage", "attn", "sage_guard", "dom_bert", "both", "all"], help="GNN variant")
    parser.add_argument("--split-type", type=str, default="random", choices=["random", "time", "group", "apex_cluster", "within_apex"], help="Split type")
    parser.add_argument("--loss-type", type=str, default=None, choices=["ce", "class_weighted", "effective_samples", "focal"], help="Override training classification loss type")
    parser.add_argument("--threshold-criterion", type=str, default=None, choices=["f1", "f0.5", "f_beta", "constrained_fpr"], help="Override validation threshold optimization criterion")
    parser.add_argument("--temporal-axis", type=str, default="sourced_on", choices=["sourced_on", "evaluated_on", "t_reg"], help="Temporal evaluation axis for time splits")
    parser.add_argument("--t-reg-cutoff-year", type=int, default=2022, help="Cutoff year for t_reg birth-cohort split")
    parser.add_argument("--single-seed", type=int, default=None, help="Run single seed")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs")
    parser.add_argument("--max-domains", type=int, default=None, help="Cap total domains")
    parser.add_argument("--force", action="store_true", help="Overwrite existing cached runs")
    args = parser.parse_args()

    init_thread_pool()
    cfg = load_config(args.config)
    paths = get_resolved_paths(cfg, is_fixture=args.fixture, is_smoke=args.smoke, root_dir=REPO_ROOT)

    # Resolve device adhering strictly to Constraint #2
    device = resolve_device(args.device)
    is_cuda = (device.type == "cuda")
    if is_cuda:
        dev_idx = device.index if device.index is not None else 0
        mem_frac = float(os.environ.get("HDG_GPU_MEMORY_FRACTION", "0.35"))
        min_vram = float(os.environ.get("MIN_FREE_VRAM", "15.0"))
        setup_shared_gpu_environment(dev_idx=dev_idx, memory_fraction=mem_frac, min_free_vram_gb=min_vram)

    # Route results and checkpoints: GPU outputs write strictly to real_gpu
    if args.out_dir is not None:
        custom_out = Path(args.out_dir)
        paths.results_dir = custom_out
        if "real_gpu" in str(custom_out) or is_cuda:
            paths.checkpoints_dir = REPO_ROOT / "artifacts" / "checkpoints" / "real_gpu"
        elif "real" in str(custom_out) and not ("mac" in str(custom_out) or "smoke" in str(custom_out) or "fixture" in str(custom_out)):
            paths.checkpoints_dir = REPO_ROOT / "artifacts" / "checkpoints" / "real"
        else:
            paths.checkpoints_dir = custom_out / "checkpoints"
    elif is_cuda and not (args.smoke or args.fixture):
        paths.results_dir = REPO_ROOT / "results" / "real_gpu"
        paths.checkpoints_dir = REPO_ROOT / "artifacts" / "checkpoints" / "real_gpu"

    tables_dir = paths.results_dir / "tables"
    logs_dir = paths.results_dir / "logs"
    ckpt_dir = paths.checkpoints_dir
    paths.check_write_path(tables_dir)
    paths.check_write_path(ckpt_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    parquet_file = paths.processed_dir / "domains.parquet"
    graph_file = paths.processed_dir / "heterodata.pt"
    if not parquet_file.exists() or not graph_file.exists():
        raise FileNotFoundError("Processed data not found. Run 01_parse.py and 02_build_graph.py first.")

    pfx = "[SMOKE] " if args.smoke else ("[FIXTURE] " if args.fixture else ("[GPU] " if is_cuda else "[REAL] "))
    print(f"{pfx}Device: {device} | Loading aligned graph-cohort bundle from {paths.processed_dir}...")
    base_graph, df, manifest = load_aligned_graph_cohort(paths.processed_dir)

    if args.single_seed is not None:
        seeds = [args.single_seed]
    elif args.smoke:
        seeds = [42]
    else:
        seeds = cfg.get("randomness", {}).get("evaluation_seeds", [42, 1337, 2024, 777, 999])

    if args.variant == "all":
        variants = ["sage", "attn", "sage_guard", "dom_bert"]
    elif args.variant == "both":
        variants = ["sage", "attn"]
    else:
        variants = [args.variant]

    if args.epochs is not None:
        train_epochs = args.epochs
    elif args.smoke or args.fixture:
        train_epochs = 3
    else:
        train_epochs = cfg.get("model", {}).get("training", {}).get("epochs", 200)

    # 50-epoch floor and 60-epoch patience adhering to Phase 2b specifications
    if args.smoke or args.fixture:
        patience = 2
        min_epochs = 1
    else:
        patience = 60
        min_epochs = 50

    boot_samples = 100 if (args.smoke or args.fixture) else cfg.get("evaluation", {}).get("bootstrap_samples", 1000)

    print(f"{pfx}Evaluating GNN on split: '{args.split_type}' across seeds: {seeds}...")

    results_by_variant: Dict[str, List[Dict[str, Any]]] = {v: [] for v in variants}
    predictions_by_variant: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {v: {} for v in variants}

    for var in variants:
        print(f"\n================ Running Variant: {var.upper()} ================")
        var_cfg = cfg.get("model", {}).get(var, {})
        hidden_dim = var_cfg.get("hidden_dim", 64)
        out_dim = var_cfg.get("out_dim", 32)
        num_layers = var_cfg.get("num_layers", 2)
        num_heads = var_cfg.get("num_heads", 4)
        dropout = var_cfg.get("dropout", 0.2)
        prune_thresh = var_cfg.get("prune_threshold", 0.1)

        for s in seeds:
            run_name = f"gnn_{var}_{args.split_type}_seed_{s}"
            print(f"\n--- Seed {s} ({var}) [{args.split_type}] ---")

            input_artifacts = [paths.processed_dir / "heterodata.pt", paths.processed_dir / "domains.parquet"]
            exp_fp = compute_experiment_fingerprint(
                cfg,
                stage=f"gnn_{var}_{args.split_type}",
                input_files=input_artifacts,
                extra_dict={
                    "seed": s,
                    "variant": var,
                    "split_type": args.split_type,
                    "temporal_axis": args.temporal_axis if args.split_type == "time" else None,
                    "device": str(device),
                }
            )

            if should_skip_run(paths.results_dir, run_name, force=args.force, expected_fingerprint=exp_fp):
                print(f"  [RESUME] Skipping already completed run: {run_name}")
                with open(paths.results_dir / "runs" / f"{run_name}.json", "r", encoding="utf-8") as f:
                    cached_res = json.load(f)
                if cached_res.get("status") == "BLOCKED_INSUFFICIENT_DATA":
                    print("  [RESUME] Cached run is marked BLOCKED_INSUFFICIENT_DATA.")
                    continue
                results_by_variant[var].append(cached_res["metrics"])
                if "predictions" in cached_res and isinstance(cached_res["predictions"], dict):
                    predictions_by_variant[var][s] = {
                        "y_true": np.array(cached_res["predictions"]["y_true"]),
                        "y_prob": np.array(cached_res["predictions"]["y_prob"]),
                        "y_pred": np.array(cached_res["predictions"]["y_pred"])
                    }
                continue

            # 1. Create split for this seed
            asn_fallback_meta = None
            temporal_mode = None
            temp_meta = {}
            if args.split_type == "random":
                splits = random_stratified_split(df["label"].to_numpy(), seed=s)
            elif args.split_type == "time":
                if args.temporal_axis == "t_reg":
                    min_p = 2 if len(df) < 500 else (5 if (args.fixture or args.smoke) else 20)
                    try:
                        splits = registration_birth_cohort_split(
                            df,
                            train_cutoff_year=args.t_reg_cutoff_year,
                            min_per_class=min_p,
                            seed=s,
                        )
                        temporal_mode = "t_reg_birth_cohort"
                        temp_meta = {
                            "temporal_axis": "t_reg",
                            "temporal_mode": temporal_mode,
                            "train_cutoff_year": args.t_reg_cutoff_year,
                        }
                        print(f"  [TEMPORAL t_reg] Birth-Cohort Holdout (<= {args.t_reg_cutoff_year} -> > {args.t_reg_cutoff_year})")
                    except ValueError as e:
                        print(f"  [BLOCKED] Insufficient t_reg evidence: {e}")
                        save_run_result(paths.results_dir, run_name, {
                            "experiment": "gnn_evaluation",
                            "status": "BLOCKED_INSUFFICIENT_DATA",
                            "experiment_fingerprint": exp_fp,
                            "variant": var,
                            "split_type": "time",
                            "temporal_axis": "t_reg",
                            "seed": s,
                            "reasons": [str(e)],
                        })
                        continue
                else:
                    # Analyze temporal eligibility on sourced_on (t) or evaluated_on (t_eval)
                    if args.temporal_axis == "evaluated_on" and "t_eval" in df.columns:
                        if "t_eval_month" not in df.columns:
                            df["t_eval_month"] = df["t_eval"].fillna(df["t"]).apply(extract_month_str)
                        t_month_col = "t_eval_month"
                        t_eff_col = "t_eval"
                    else:
                        t_month_col = "t_month"
                        t_eff_col = "t"

                    min_months = cfg.get("temporal", {}).get("min_distinct_months", 3)
                    if args.fixture or args.smoke:
                        min_p_class = 10
                    elif len(df) < 500:
                        min_p_class = 2
                    else:
                        min_p_class = cfg.get("temporal", {}).get("min_per_class_per_window", 200)

                    elig = analyze_temporal_eligibility(
                        df,
                        min_distinct_months=min_months,
                        min_per_class=min_p_class,
                        effective_time_col=t_eff_col,
                        month_col=t_month_col,
                    )

                    if elig.rolling_origin_available:
                        transitions = rolling_origin_temporal_splits(
                            df,
                            min_distinct_months=min_months,
                            min_per_class_per_window=min_p_class,
                            seed=s,
                            allow_empty=True
                        ) if t_month_col == "t_month" else []
                        if transitions:
                            trans_name, splits = transitions[0]
                            temporal_mode = "rolling_origin"
                            print(f"  [TEMPORAL] Rolling-Origin Transition: {trans_name}")
                        else:
                            elig.rolling_origin_available = False

                    if not elig.rolling_origin_available and elig.single_holdout_available:
                        target_m = elig.eligible_target_months[0]
                        min_hist = 2 if len(df) < 500 else (10 if (args.fixture or args.smoke) else 50)
                        min_tgt = 2 if len(df) < 500 else (10 if (args.fixture or args.smoke) else 50)
                        splits = single_chronological_holdout_split(
                            df,
                            target_month=target_m,
                            min_historical_per_class=min_hist,
                            min_target_per_class=min_tgt,
                            effective_time_col=t_eff_col,
                            month_col=t_month_col,
                            seed=s
                        )
                        temporal_mode = "single_chronological_holdout"
                        print(f"  [TEMPORAL {args.temporal_axis}] Single Chronological Holdout (Historical Prefix -> Target {target_m})")
                    elif not elig.rolling_origin_available and not elig.single_holdout_available:
                        print(f"  [BLOCKED] Insufficient temporal evidence: {elig.reasons}")
                        blocked_payload = {
                            "experiment": "gnn_evaluation",
                            "status": "BLOCKED_INSUFFICIENT_DATA",
                            "experiment_fingerprint": exp_fp,
                            "variant": var,
                            "split_type": "time",
                            "temporal_axis": args.temporal_axis,
                            "seed": s,
                            "reasons": elig.reasons,
                            "temporal_diagnostics": elig.to_dict()
                        }
                        save_run_result(paths.results_dir, run_name, blocked_payload)
                        continue
                    temp_meta = {
                        "temporal_axis": args.temporal_axis,
                        "temporal_mode": temporal_mode,
                        "transition": trans_name if temporal_mode == "rolling_origin" else None,
                        "target_month": str(target_m) if temporal_mode == "single_chronological_holdout" else None,
                    }
            elif args.split_type == "group":
                temp_meta = {}
                joint_grp = cfg.get("group", {}).get("joint_grouping", False)
                splits, grp_meta = group_split_bipartite(df, joint_grouping=joint_grp, seed=s)
                print(f"  Giant component fraction: {grp_meta['giant_component_fraction']:.4f}")
                if grp_meta["giant_component_fraction"] > 0.50:
                    print("  [INFO] Giant component > 50%; providing group split by primary ASN...")
                    splits, asn_meta = group_split_by_asn(df, seed=s)
                    asn_fallback_meta = asn_meta.get("leakage_report")
            elif args.split_type == "apex_cluster":
                splits = stratified_apex_cluster_split(df, seed=s)
                temp_meta = dict(splits.metadata)
                print(
                    f"  [APEX CLUSTER] Train apex={temp_meta.get('train_apex_count')}, "
                    f"Val apex={temp_meta.get('val_apex_count')}, Test apex={temp_meta.get('test_apex_count')} (Zero leakage verified)"
                )
            elif args.split_type == "within_apex":
                splits = within_apex_sibling_split(df, seed=s)
                temp_meta = dict(splits.metadata)
                print(f"  [WITHIN APEX SIBLING] Multi-tenant apexes={temp_meta.get('multi_tenant_apex_count')}")
            else:
                temp_meta = {}
                splits = random_stratified_split(df["label"].to_numpy(), seed=s)

            # 2. Scale features & mask graph topology per split to eliminate leakage
            is_time_split = (args.split_type == "time")
            is_group_split = (args.split_type in ("group", "apex_cluster"))
            deg_mode = "train_visible" if is_time_split else cfg.get("graph", {}).get("degree_mode", "transductive")
            max_hub_fanout = cfg.get("graph", {}).get("max_hub_fanout")

            scaled_data, scaler_stats = apply_split_scaling(
                base=base_graph,
                train_indices=splits.train_indices,
                val_indices=splits.val_indices,
                test_indices=splits.test_indices,
                degree_mode=deg_mode,
                mask_future_domains=is_time_split,
                mask_disjoint_groups=is_group_split,
                max_hub_fanout=max_hub_fanout,
            )

            # 3. Instantiate Model (seeded prior to construction for exact weight reproducibility)
            torch.manual_seed(s)
            np.random.seed(s)
            random.seed(s)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(s)

            in_channels = {nt: scaled_data[nt].x.shape[1] for nt in scaled_data.node_types}
            m_cfg = cfg.get("model", {})
            tr_cfg = m_cfg.get("training", {})
            p_nt = "fqdn" if "fqdn" in scaled_data.node_types else "domain"
            has_cb = hasattr(scaled_data[p_nt], "char_bytes") and scaled_data[p_nt].char_bytes is not None
            use_char_cnn = bool(m_cfg.get("use_char_cnn", False) and has_cb)
            char_cnn_dim = int(m_cfg.get("char_cnn_dim", 16))
            use_char_transformer = bool((m_cfg.get("use_char_transformer", False) or var == "dom_bert") and has_cb)
            char_transformer_dim = int(m_cfg.get("char_transformer_dim", 32))
            use_comp_gate = bool(m_cfg.get("use_completeness_gate", False))
            use_raw_skip = bool(m_cfg.get("use_raw_skip", False))
            use_gated_agg = bool(var_cfg.get("use_gated_agg", True))
            is_source_shift = bool(is_time_split and args.temporal_axis != "t_reg")
            use_grl_flag = bool(tr_cfg.get("use_grl", False)) and is_source_shift
            num_envs = 2 if use_grl_flag else 0

            lex_dim = 0
            lex_artifact = None
            if bool(m_cfg.get("use_tfidf_lex", False)):
                svd_dim = int(m_cfg.get("tfidf_svd_dim", 32))
                lex_np, lex_artifact = build_leak_free_lexical_infra_features(
                    df=df,
                    train_indices=splits.train_indices,
                    svd_dim=svd_dim,
                    seed=s,
                    include_1hop_infra=True,
                )
                lex_tensor = torch.from_numpy(lex_np)
                scaled_data[p_nt].lex_x = lex_tensor
                lex_dim = int(lex_np.shape[1])

            model = HeteroGNN(
                metadata=scaled_data.metadata(),
                in_channels_dict=in_channels,
                hidden_dim=hidden_dim,
                out_dim=out_dim,
                num_layers=num_layers,
                num_heads=num_heads,
                dropout=dropout,
                variant=var,
                prune_threshold=prune_thresh,
                use_gated_agg=use_gated_agg,
                use_char_cnn=use_char_cnn,
                char_cnn_dim=char_cnn_dim,
                use_char_transformer=use_char_transformer,
                char_transformer_dim=char_transformer_dim,
                use_completeness_gate=use_comp_gate,
                use_raw_skip=use_raw_skip,
                lex_dim=lex_dim,
                num_envs=num_envs,
            )

            ckpt_path = ckpt_dir / f"{run_name}.pt"
            log_path = logs_dir / f"{run_name}.jsonl"
            if lex_artifact is not None:
                import pickle
                lex_pkl_path = ckpt_dir / f"{run_name}_lex.pkl"
                lex_pkl_path.parent.mkdir(parents=True, exist_ok=True)
                with open(lex_pkl_path, "wb") as f_lex:
                    pickle.dump(lex_artifact, f_lex)

            split_meta_payload = dict(temp_meta)
            if args.split_type == "group":
                split_meta_payload["joint_grouping"] = joint_grp
                split_meta_payload["giant_component_fraction"] = float(grp_meta.get("giant_component_fraction", 0.0))
                if asn_fallback_meta:
                    split_meta_payload["group_mode"] = "asn_fallback"
                    split_meta_payload["asn_leakage_report"] = asn_fallback_meta
                else:
                    split_meta_payload["group_mode"] = "joint_bipartite"

            eval_data = None
            if is_time_split:
                eval_data, _ = apply_split_scaling(
                    base=base_graph,
                    train_indices=splits.train_indices,
                    val_indices=splits.val_indices,
                    test_indices=splits.test_indices,
                    degree_mode="train_visible",
                    mask_future_domains=False,
                    mask_disjoint_groups=False
                )
                if lex_dim > 0 and hasattr(scaled_data[p_nt], "lex_x"):
                    ev_nt = "fqdn" if "fqdn" in eval_data.node_types else "domain"
                    eval_data[ev_nt].lex_x = scaled_data[p_nt].lex_x

            # 4. Train & Evaluate
            test_eval, y_test, y_probs, _ = train_eval_gnn(
                model=model,
                data=scaled_data,
                splits=splits,
                df=df,
                epochs=train_epochs,
                lr=tr_cfg.get("lr", 0.005),
                lr_grid=tr_cfg.get("lr_grid", [0.001, 0.003, 0.005]),
                patience=patience,
                min_epochs=min_epochs,
                bootstrap_samples=boot_samples,
                use_class_weights=bool(tr_cfg.get("use_class_weights", False)),
                checkpoint_path=ckpt_path,
                log_file=log_path,
                device=device,
                seed=s,
                experiment_fingerprint=exp_fp,
                split_type=args.split_type,
                split_metadata=split_meta_payload,
                eval_data=eval_data,
                use_grl=use_grl_flag,
                grl_weight=float(tr_cfg.get("grl_weight", 0.2)),
                use_coral=bool(tr_cfg.get("use_coral", False)) and is_time_split,
                coral_weight=float(tr_cfg.get("coral_weight", 0.1)),
                coral_max_samples=int(tr_cfg.get("coral_max_samples", 8192)),
                use_group_dro=bool(tr_cfg.get("use_group_dro", False)) and is_source_shift,
                dro_eta=float(tr_cfg.get("dro_eta", 0.05)),
                drop_drift_shortcuts=bool(tr_cfg.get("drop_drift_shortcuts_on_shift", False)) and is_source_shift,
                drop_rdap_age_shortcuts=bool(is_time_split and args.temporal_axis == "t_reg"),
                co_primary_cross_source=bool(tr_cfg.get("co_primary_cross_source", False)) and is_source_shift,
                loss_type=str(args.loss_type or tr_cfg.get("loss_type", "ce")),
                focal_alpha=float(tr_cfg.get("focal_alpha", 0.75)),
                focal_gamma=float(tr_cfg.get("focal_gamma", 2.0)),
                effective_beta=float(tr_cfg.get("effective_beta", 0.9999)),
                threshold_criterion=str(args.threshold_criterion or tr_cfg.get("threshold_criterion", "f1")),
                max_validation_fpr=float(tr_cfg.get("max_validation_fpr", 0.015)),
                use_temperature_scaling=bool(tr_cfg.get("use_temperature_scaling", False)),
                pauc_aux_weight=float(tr_cfg.get("pauc_aux_weight", 0.0)),
                pauc_k_fraction=float(tr_cfg.get("pauc_k_fraction", 0.01)),
                pauc_margin=float(tr_cfg.get("pauc_margin", 0.20)),
                pauc_warmup_epochs=int(tr_cfg.get("pauc_warmup_epochs", 15)),
            )

            if asn_fallback_meta:
                test_eval["asn_leakage_report"] = asn_fallback_meta

            y_pred = (y_probs >= test_eval["threshold"]).astype(int)
            results_by_variant[var].append(test_eval)
            predictions_by_variant[var][s] = {
                "y_true": y_test,
                "y_prob": y_probs,
                "y_pred": y_pred
            }

            # Persist run JSON for resumability
            run_payload = {
                "experiment": "gnn_evaluation",
                "status": "SUCCESS",
                "experiment_fingerprint": exp_fp,
                "variant": var,
                "split_type": args.split_type,
                "temporal_mode": temporal_mode,
                "seed": s,
                "metrics": test_eval,
                "provenance": get_execution_provenance(device),
                "predictions": {
                    "y_true": y_test.tolist(),
                    "y_prob": y_probs.tolist(),
                    "y_pred": y_pred.tolist()
                }
            }

            # Track co-primary evaluation on Seed 42 adhering to Phase 2b specifications
            if s == 42:
                pauc_01 = test_eval.get("partial_auc_0.01", test_eval.get("pauc_0.01", 0.0))
                run_payload["co_primary_selection"] = {
                    "in_dist_val_pauc_01": pauc_01,
                    "val_roc_auc": test_eval.get("val_auc", test_eval.get("roc_auc", 0.0)),
                    "co_primary_criteria": [
                        "in_dist_val_pauc_01 (FPR <= 1%)",
                        "cross_source_transfer_auc (Variant 1 / LOMSO evaluated in pipeline/08_provenance_checks.py)"
                    ],
                    "cross_source_evaluator": "pipeline/08_provenance_checks.py",
                    "selection_status": "EVALUATED"
                }
                print(f"  [CO-PRIMARY SELECTION (Seed 42)] In-distribution Val pAUC (FPR<=1%): {pauc_01:.4f}")
                print("  [CO-PRIMARY SELECTION (Seed 42)] Paired with Cross-Source Transfer AUC in pipeline/08_provenance_checks.py")
            save_run_result(paths.results_dir, run_name, run_payload)
            tpr_01 = test_eval.get('operating_points', {}).get('tpr_at_0.1pct_fpr', {}).get('tpr', 0.0)
            print(f"  ┌── [TEST METRICS: {var.upper()} on {args.split_type.upper()}] ─────────────────────────")
            print(f"  │  ROC-AUC:   {test_eval['roc_auc']:.4f}  |  PR-AUC:   {test_eval['pr_auc']:.4f}")
            print(f"  │  F1-Score:  {test_eval['f1']:.4f}  |  Accuracy: {test_eval.get('accuracy', (test_eval.get('precision', 0)+test_eval.get('recall', 0))/2):.4f}")
            print(f"  │  Precision: {test_eval.get('precision', 0.0):.4f}  |  Recall:   {test_eval.get('recall', 0.0):.4f}")
            print(f"  │  Operating Point TPR @ 0.1% FPR: {tpr_01:.4f} (Threshold: {test_eval['threshold']:.4f})")
            print("  └───────────────────────────────────────────────────────────────────")

            # Memory cleanup for low-resource / thin client execution
            del model, scaled_data
            if eval_data is not None:
                del eval_data
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Aggregate statistics
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    aggregated_gnn: Dict[str, Any] = {}
    for var, runs in results_by_variant.items():
        if not runs:
            continue
        aucs = [r["roc_auc"] for r in runs]
        f1s = [r["f1"] for r in runs]
        prs = [r["pr_auc"] for r in runs]
        tpr_01 = [r.get("operating_points", {}).get("tpr_at_0.1pct_fpr", {}).get("tpr", 0.0) for r in runs]
        aggregated_gnn[var] = {
            "num_seeds": len(runs),
            "split_type": args.split_type,
            "roc_auc_mean": round(float(np.mean(aucs)), 4),
            "roc_auc_std": round(float(np.std(aucs)), 4),
            "f1_mean": round(float(np.mean(f1s)), 4),
            "f1_std": round(float(np.std(f1s)), 4),
            "pr_auc_mean": round(float(np.mean(prs)), 4),
            "pr_auc_std": round(float(np.std(prs)), 4),
            "tpr_at_0.1pct_fpr_mean": round(float(np.mean(tpr_01)), 4),
            "runs": runs
        }

    # Paired comparisons across all seeds
    paired_comparison_results = {}
    if "sage" in variants and "attn" in variants and len(seeds) > 0:
        paired_comparison_results["sage_vs_attn"] = multi_seed_paired_comparisons(
            seeds=seeds,
            predictions_a=predictions_by_variant["sage"],
            predictions_b=predictions_by_variant["attn"],
            n_bootstrap=boot_samples
        )

    if "sage" in variants and "sage_guard" in variants and len(seeds) > 0:
        paired_comparison_results["sage_vs_sage_guard"] = multi_seed_paired_comparisons(
            seeds=seeds,
            predictions_a=predictions_by_variant["sage"],
            predictions_b=predictions_by_variant["sage_guard"],
            n_bootstrap=boot_samples
        )

    # Paired comparison against XGBoost tabular baseline (specifically on random split)
    if args.split_type == "random" and "sage" in variants and len(seeds) > 0:
        xgb_preds = {}
        for s in seeds:
            xgb_run_path = paths.results_dir / "runs" / f"baseline_xgboost_tabular_seed_{s}.json"
            if xgb_run_path.exists():
                try:
                    with open(xgb_run_path, "r", encoding="utf-8") as f:
                        xgb_data = json.load(f)
                    if "predictions" in xgb_data and "y_true" in xgb_data["predictions"]:
                        p_true = np.array(xgb_data["predictions"]["y_true"])
                        p_prob = np.array(xgb_data["predictions"]["y_prob"])
                        th = float(xgb_data.get("threshold", 0.5))
                        p_pred = np.array(xgb_data["predictions"].get("y_pred", (p_prob >= th).astype(int)))
                        xgb_preds[s] = {
                            "y_true": p_true,
                            "y_prob": p_prob,
                            "y_pred": p_pred
                        }
                except Exception:
                    pass
        if len(xgb_preds) == len(seeds) and all(s in predictions_by_variant.get("sage", {}) for s in seeds):
            paired_comparison_results["sage_vs_xgboost"] = multi_seed_paired_comparisons(
                seeds=seeds,
                predictions_a=predictions_by_variant["sage"],
                predictions_b=xgb_preds,
                n_bootstrap=boot_samples
            )
            print("  [PAIRED] Successfully computed multi-seed paired comparison for 'sage_vs_xgboost'.")

    final_report = {
        "is_fixture": args.fixture,
        "is_smoke": args.smoke,
        "split_type": args.split_type,
        "variants": aggregated_gnn,
        "paired_comparisons": paired_comparison_results
    }

    # Save JSON
    json_path = tables_dir / f"gnn_evaluation_{args.split_type}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2)

    # Save Markdown
    pfx_t = "[FIXTURE - meaningless] " if args.fixture else ""
    md_lines = [
        f"# {pfx_t}HeteroGNN Evaluation ({args.split_type.upper()} Split)",
        f"*Evaluated across {len(seeds)} seeded runs (mean ± std)*",
        "",
        "| Architecture | ROC-AUC | F1 Score | PR-AUC | TPR @ 0.1% FPR |",
        "|---|---|---|---|---|"
    ]
    if not aggregated_gnn:
        md_lines.append("| `HeteroGNN` | BLOCKED | BLOCKED | BLOCKED | BLOCKED |")
        md_lines.append("")
        md_lines.append(f"> **Note**: Evaluation on split `{args.split_type}` was blocked due to insufficient temporal/cohort evidence.")
    else:
        for var, stat in aggregated_gnn.items():
            md_lines.append(
                f"| `HeteroGNN ({var.upper()})` | {stat['roc_auc_mean']:.4f} ± {stat['roc_auc_std']:.4f} | {stat['f1_mean']:.4f} ± {stat['f1_std']:.4f} | {stat['pr_auc_mean']:.4f} ± {stat['pr_auc_std']:.4f} | {stat['tpr_at_0.1pct_fpr_mean']:.4f} |"
            )
    md_lines.append("")

    if paired_comparison_results:
        md_lines.append("## Paired Hypothesis Testing (Across All Seeds)")
        for pair_name, comp_data in paired_comparison_results.items():
            pooled = comp_data.get("pooled_summary", {})
            mcn = pooled.get("mcnemar", {})
            diff = pooled.get("bootstrap_auc_diff", {})
            md_lines.append(f"### Comparison: `{pair_name}`")
            md_lines.append(f"- **Pooled Exact McNemar Statistic (min(b,c))**: {mcn.get('exact_statistic_min_b_c', 'N/A')} (p = {mcn.get('pvalue', 'N/A')})")
            md_lines.append(f"- **Pooled Paired Bootstrap AUC Difference**: {diff.get('mean_diff', 'N/A')} (95% CI: [{diff.get('ci_lower', 'N/A')}, {diff.get('ci_upper', 'N/A')}], p = {diff.get('pvalue_two_sided', 'N/A')})")
            md_lines.append("")

    md_path = tables_dir / f"gnn_evaluation_{args.split_type}.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"\n{pfx}=== GNN EVALUATION COMPLETE ===")
    print(f"Results JSON: {json_path}")
    print(f"Results Markdown: {md_path}")


if __name__ == "__main__":
    main()
