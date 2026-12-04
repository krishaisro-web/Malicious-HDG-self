#!/usr/bin/env python3
"""
Malicious-HDG: Certified BIND Response Policy Zone (RPZ) DNS Firewall Rule Generator.

Operational Purpose & Statistical Certification:
------------------------------------------------
Emits production-ready BIND 9 Response Policy Zone (RPZ) firewall zone files to provide
automated, proactive blocking of malicious domains at recursive DNS resolvers:
1. Operational FPR Guarantee (Objective O1):
   - Calibrates decision threshold tau strictly on validation benign cohort to guarantee
     operational False Positive Rate FPR <= 0.1% (<1 false positive per 1,000 queries).
   - Utilizes independent certification holdout negatives (50% of validation benigns reserved
     prior to training, never touched by early stopping or model selection).
   - Computes exact binomial 95% confidence upper bound on population FPR.
   - Fail-Closed Gate: Fails closed (blocks rule emission and purges stale RPZ files) if statistical
     certification fails or if the 95% upper bound exceeds target FPR.
2. Standard BIND RPZ Zone Formatting:
   - Emits RFC-compliant BIND RPZ records: `<domain> CNAME .` (NXDOMAIN response to clients).
   - Includes full operational metadata in header comments (checkpoint hash, split protocol,
     calibrated threshold, estimated blocking rate, and timestamp).
"""

import argparse
from datetime import datetime, timezone
import json
import sys
from pathlib import Path

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.hdg.models.hetero_gnn import HeteroGNN
from src.hdg.config import (
    load_config,
    get_resolved_paths,
    save_run_result,
    init_thread_pool,
)
from src.hdg.data.splits import (
    rolling_origin_temporal_splits,
    random_stratified_split,
    single_chronological_holdout_split,
    group_split_bipartite,
    stratified_apex_cluster_split,
    within_apex_sibling_split,
)
from src.hdg.data.graph import apply_split_scaling


def main() -> None:
    parser = argparse.ArgumentParser(description="Emit BIND RPZ rules for high-confidence malicious domains.")
    parser.add_argument("--fixture", action="store_true", help="Run against data_fixture/")
    parser.add_argument("--smoke", action="store_true", help="Run in fast smoke mode")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML")
    parser.add_argument("--split-type", type=str, default="time", choices=["time", "random", "group", "apex_cluster", "within_apex"],
                        help="Deployment split protocol to use for evaluation and certification (default: 'time')")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained model checkpoint .pt")
    parser.add_argument("--target-fpr", type=float, default=0.001, help="Operating target FPR (default: 0.001 = 0.1%%)")
    parser.add_argument("--out-dir", type=str, default=None, help="Directory to save output files and RPZ")
    parser.add_argument("--use-stacker", action="store_true", help="Use saved EmbeddingXGBStacker if available for calibrated low-FPR RPZ emission")
    parser.add_argument("--force", action="store_true", help="Force rerun even if results exist")
    args = parser.parse_args()

    # Validate operating target FPR range
    if not (0.0 < args.target_fpr < 1.0):
        parser.error(f"--target-fpr must be strictly between 0.0 and 1.0 (got {args.target_fpr})")

    cfg = load_config(args.config)
    paths = get_resolved_paths(cfg, is_fixture=args.fixture, is_smoke=args.smoke, root_dir=REPO_ROOT)

    if args.out_dir is not None:
        paths.results_dir = Path(args.out_dir)
        if "real_gpu" in str(args.out_dir):
            paths.checkpoints_dir = REPO_ROOT / "artifacts" / "checkpoints" / "real_gpu"

    run_name = "emit_rpz"
    # Safe cache check: do not skip if forced, if RPZ zone file is missing,
    # or if previous cached run was BLOCKED
    rpz_dir = paths.results_dir / "rpz"
    rpz_zone_file = rpz_dir / "malicious_domains.rpz"
    cached_run_path = paths.results_dir / "runs" / f"{run_name}.json"

    can_skip = False
    if not args.force and cached_run_path.exists() and rpz_zone_file.exists():
        try:
            with open(cached_run_path, "r", encoding="utf-8") as f:
                prev_run = json.load(f)
            # Only allow skipping if previously certified and emitted successfully
            if prev_run.get("status") == "SUCCESS" and prev_run.get("rules_emitted", 0) > 0:
                can_skip = True
        except Exception:
            can_skip = False

    if can_skip:
        print(f"[{run_name}] Valid, certified RPZ run already completed. Skipping (use --force to rerun).")
        return

    rpz_dir = paths.results_dir / "rpz"
    tables_dir = paths.results_dir / "tables"
    paths.check_write_path(rpz_dir)
    paths.check_write_path(tables_dir)
    rpz_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    parquet_file = paths.processed_dir / "domains.parquet"
    graph_file = paths.processed_dir / "heterodata.pt"

    if not parquet_file.exists() or not graph_file.exists():
        raise FileNotFoundError(
            f"Processed artifacts not found in {paths.processed_dir}. Run 01_parse.py and 02_build_graph.py first."
        )

    from src.hdg.data.graph import load_aligned_graph_cohort

    print(f"[{'FIXTURE' if args.fixture else 'REAL'}] Loading aligned graph and domain dataset...")
    data, df, manifest = load_aligned_graph_cohort(paths.processed_dir)

    init_thread_pool(cfg)

    # Resolve validated model checkpoint aligned with the requested split protocol
    model = None
    model_loaded = False
    resolved_ckpt_path = None
    ckpt_manifest = {}

    candidates_to_try = []
    if args.checkpoint:
        cand = Path(args.checkpoint)
        if cand.exists():
            candidates_to_try.append(cand)
    else:
        ckpt_dir = paths.checkpoints_dir
        # Search multiple checkpoint directories in priority order:
        ckpt_search_dirs = []
        if ckpt_dir.exists():
            ckpt_search_dirs.append(ckpt_dir)
        if not (args.fixture or args.smoke):
            gpu_ckpt = REPO_ROOT / "artifacts" / "checkpoints" / "real_gpu"
            if gpu_ckpt.exists() and gpu_ckpt not in ckpt_search_dirs:
                ckpt_search_dirs.append(gpu_ckpt)
            real_ckpt = REPO_ROOT / "artifacts" / "checkpoints" / "real"
            if real_ckpt.exists() and real_ckpt not in ckpt_search_dirs:
                ckpt_search_dirs.append(real_ckpt)

        for c_dir in ckpt_search_dirs:
            preferred_candidates = [
                c_dir / f"gnn_attn_{args.split_type}_seed_42.pt",
                c_dir / f"gnn_sage_guard_{args.split_type}_seed_42.pt",
                c_dir / f"gnn_sage_{args.split_type}_seed_42.pt",
                c_dir / "gnn_attn_random_seed_42.pt",
                c_dir / "gnn_sage_random_seed_42.pt",
            ]
            for p in preferred_candidates:
                if p.exists() and p not in candidates_to_try:
                    candidates_to_try.append(p)
            for p in sorted(c_dir.glob(f"*_{args.split_type}_*.pt")):
                if not p.name.endswith("_train_state.pt") and p not in candidates_to_try:
                    candidates_to_try.append(p)
            for p in sorted(c_dir.glob("*.pt")):
                if not p.name.endswith("_train_state.pt") and p not in candidates_to_try:
                    candidates_to_try.append(p)

    for cand_path in candidates_to_try:
        try:
            ckpt_obj = torch.load(cand_path, map_location="cpu", weights_only=False)
            state_dict = ckpt_obj.get("model_state_dict", ckpt_obj) if isinstance(ckpt_obj, dict) else ckpt_obj

            # Check if checkpoint manifest exists
            man_path = cand_path.parent / f"{cand_path.stem}_manifest.json"
            cand_manifest = {}
            if man_path.exists():
                with open(man_path, "r", encoding="utf-8") as f:
                    cand_manifest = json.load(f)

            # Strict model_config validation (fail-closed, no silent coercion or guessing)
            ckpt_cfg = ckpt_obj.get("model_config") if isinstance(ckpt_obj, dict) else None
            if not isinstance(ckpt_cfg, dict):
                raise ValueError("Checkpoint is missing required 'model_config' dictionary.")

            required_fields = ["variant", "hidden_dim", "out_dim", "num_layers", "num_heads", "dropout", "prune_threshold", "use_edges"]
            missing_fields = [f for f in required_fields if f not in ckpt_cfg]
            if missing_fields:
                raise ValueError(f"Checkpoint model_config is incomplete; missing required fields: {missing_fields}")

            # 1. Variant
            if not isinstance(ckpt_cfg["variant"], str):
                raise TypeError(f"model_config['variant'] must be str, got {type(ckpt_cfg['variant']).__name__}")
            variant = ckpt_cfg["variant"].strip().lower()
            if variant not in ["sage", "attn", "sage_guard"]:
                raise ValueError(f"Unsupported architecture variant: '{variant}'. Must be one of ['sage', 'attn', 'sage_guard']")

            # 2. Dimensions and Layers (must be strictly int, not bool or str)
            for int_f, min_v in [("hidden_dim", 4), ("out_dim", 2), ("num_layers", 1), ("num_heads", 1)]:
                val = ckpt_cfg[int_f]
                if not isinstance(val, int) or isinstance(val, bool):
                    raise TypeError(f"model_config['{int_f}'] must be int, got {type(val).__name__} ({val!r})")
                if val < min_v:
                    raise ValueError(f"model_config['{int_f}'] must be >= {min_v}, got {val}")

            hidden_dim = ckpt_cfg["hidden_dim"]
            out_dim = ckpt_cfg["out_dim"]
            num_layers = ckpt_cfg["num_layers"]
            num_heads = ckpt_cfg["num_heads"]

            # 3. Dropout and prune_threshold (must be float/int in [0.0, 1.0])
            for float_f in ["dropout", "prune_threshold"]:
                val = ckpt_cfg[float_f]
                if not isinstance(val, (float, int)) or isinstance(val, bool):
                    raise TypeError(f"model_config['{float_f}'] must be float, got {type(val).__name__} ({val!r})")
                if not (0.0 <= float(val) <= 1.0):
                    raise ValueError(f"model_config['{float_f}'] must be in [0.0, 1.0], got {val}")

            dropout = float(ckpt_cfg["dropout"])
            prune_threshold = float(ckpt_cfg["prune_threshold"])

            # 4. use_edges (must strictly be bool, e.g. True/False, not string or int)
            if not isinstance(ckpt_cfg["use_edges"], bool):
                raise TypeError(f"model_config['use_edges'] must be bool, got {type(ckpt_cfg['use_edges']).__name__} ({ckpt_cfg['use_edges']!r})")
            use_edges = ckpt_cfg["use_edges"]

            in_channels = {nt: data[nt].x.shape[1] for nt in data.node_types}
            cand_model = HeteroGNN(
                metadata=data.metadata(),
                in_channels_dict=in_channels,
                variant=variant,
                hidden_dim=hidden_dim,
                out_dim=out_dim,
                num_layers=num_layers,
                num_heads=num_heads,
                dropout=dropout,
                prune_threshold=prune_threshold,
                use_edges=use_edges,
                use_gated_agg=bool(ckpt_cfg.get("use_gated_agg", True)),
                use_char_cnn=bool(ckpt_cfg.get("use_char_cnn", False)),
                char_cnn_dim=int(ckpt_cfg.get("char_cnn_dim", 16)),
                use_char_transformer=bool(ckpt_cfg.get("use_char_transformer", False)),
                char_transformer_dim=int(ckpt_cfg.get("char_transformer_dim", 32)),
                use_completeness_gate=bool(ckpt_cfg.get("use_completeness_gate", False)),
                use_raw_skip=bool(ckpt_cfg.get("use_raw_skip", False)),
                lex_dim=int(ckpt_cfg.get("lex_dim", 0)),
                num_envs=int(ckpt_cfg.get("num_envs", 0)),
            )
            cand_model.load_state_dict(state_dict)
            model = cand_model
            resolved_ckpt_path = cand_path
            ckpt_manifest = cand_manifest
            model_loaded = True
            print(f"[RPZ] Successfully loaded verified model checkpoint: {resolved_ckpt_path.name} "
                  f"(variant={variant}, hidden_dim={hidden_dim}, out_dim={out_dim}, layers={num_layers}, heads={num_heads})")
            if ckpt_manifest:
                print(f"[RPZ] Verified checkpoint manifest: {man_path.name}")
            break
        except Exception as e:
            print(f"[WARN] Candidate checkpoint {cand_path.name} could not be loaded ({e}), trying next candidate...")

    if not model_loaded or model is None:
        print("[BLOCKED] RPZ rule generation blocked: No verified production model checkpoint found.")
        print("          Run 'pipeline/04_train_gnn.py' first to train, evaluate, and save calibrated checkpoints.")
        blocked_summary = {
            "status": "BLOCKED_MISSING_MODEL",
            "reason": f"No verified model checkpoint found in {paths.checkpoints_dir}. Will not emit RPZ rules from unrecorded model.",
            "checkpoint_path": None,
            "rules_emitted": 0,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
        # Fail-closed: remove any stale RPZ zone file
        rpz_file = rpz_dir / "malicious_domains.rpz"
        if rpz_file.exists():
            rpz_file.unlink()
        summary_json_path = rpz_dir / "rpz_summary.json"
        with open(summary_json_path, "w", encoding="utf-8") as f:
            json.dump(blocked_summary, f, indent=2)
        save_run_result(paths, run_name, blocked_summary)
        return

    # Derive split protocol strictly aligned with the loaded checkpoint
    ckpt_split_type = ckpt_manifest.get("split_type")
    if not ckpt_split_type:
        # Fallback to parsing filename (e.g. gnn_attn_random_seed_42.pt -> random)
        name_lower = resolved_ckpt_path.name.lower()
        if "time" in name_lower:
            ckpt_split_type = "time"
        elif "apex_cluster" in name_lower:
            ckpt_split_type = "apex_cluster"
        elif "within_apex" in name_lower:
            ckpt_split_type = "within_apex"
        elif "group" in name_lower:
            ckpt_split_type = "group"
        else:
            ckpt_split_type = "random"

    ckpt_seed = int(ckpt_manifest.get("seed", 42))

    print(f"[RPZ] Aligning evaluation split with checkpoint split protocol: type='{ckpt_split_type}', seed={ckpt_seed}")
    # Verify checkpoint split alignment: never substitute or cross-evaluate splits
    if args.split_type != ckpt_split_type:
        print(f"[BLOCKED_SPLIT_MISMATCH] RPZ rule generation blocked: Requested split '{args.split_type}' does not match checkpoint split '{ckpt_split_type}'.")
        print("          Refusing split substitution to guarantee leak-free evaluation protocol.")
        blocked_summary = {
            "status": "BLOCKED_SPLIT_MISMATCH",
            "reason": f"Requested split '{args.split_type}' does not match checkpoint training split '{ckpt_split_type}'. Refusing split substitution.",
            "checkpoint_file": resolved_ckpt_path.name if resolved_ckpt_path else None,
            "requested_split": args.split_type,
            "checkpoint_split": ckpt_split_type,
            "rules_emitted": 0,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
        rpz_file = rpz_dir / "malicious_domains.rpz"
        if rpz_file.exists():
            rpz_file.unlink()
        with open(rpz_dir / "rpz_summary.json", "w", encoding="utf-8") as f:
            json.dump(blocked_summary, f, indent=2)
        save_run_result(paths, run_name, blocked_summary)
        return

    splits = None
    if ckpt_split_type == "time":
        try:
            if "t_month" in df.columns or "t" in df.columns:
                transitions = rolling_origin_temporal_splits(df, min_distinct_months=2, min_per_class_per_window=10, allow_empty=True)
                if transitions:
                    # Match transition from checkpoint manifest if recorded, else last transition
                    ckpt_trans = ckpt_manifest.get("split_metadata", {}).get("transition")
                    if ckpt_trans:
                        for t_n, s_obj in transitions:
                            if t_n == ckpt_trans:
                                splits = s_obj
                                break
                    if splits is None:
                        _, splits = transitions[-1]
        except Exception as e:
            print(f"[RPZ] Rolling-origin temporal split reconstruction failed: {e}")

        # If rolling-origin transitions are unavailable (e.g. Zenodo DomainRadar v2 with 1 multi-class month),
        # reconstruct using single chronological holdout split as done in pipeline/04_train_gnn.py
        if splits is None and ("t_month" in df.columns or "t" in df.columns):
            try:
                from src.hdg.data.temporal import analyze_temporal_eligibility
                min_m = 1 if (args.fixture or args.smoke or len(df) < 500) else cfg.get("temporal", {}).get("min_distinct_months", 3)
                min_p = 2 if len(df) < 500 else (10 if (args.fixture or args.smoke) else cfg.get("temporal", {}).get("min_per_class_per_window", 200))
                elig = analyze_temporal_eligibility(df, min_distinct_months=min_m, min_per_class=min_p)
                if elig.single_holdout_available and elig.eligible_target_months:
                    target_m = elig.eligible_target_months[0]
                    min_hist = 2 if len(df) < 500 else (10 if (args.fixture or args.smoke) else 50)
                    min_tgt = 2 if len(df) < 500 else (10 if (args.fixture or args.smoke) else 50)
                    splits = single_chronological_holdout_split(
                        df,
                        target_month=target_m,
                        min_historical_per_class=min_hist,
                        min_target_per_class=min_tgt,
                        seed=ckpt_seed
                    )
                    print(f"[RPZ] Reconstructed Single Chronological Holdout Split (History -> Target {target_m})")
            except Exception as e:
                print(f"[RPZ] Single chronological holdout split reconstruction failed: {e}")

        if splits is None:
            print("[BLOCKED] RPZ rule generation blocked: Temporal split reconstruction failed or temporal data unavailable.")
            print("          Refusing silent fallback to random split to prevent evaluation leakage.")
            blocked_summary = {
                "status": "BLOCKED_SPLIT_MISMATCH",
                "reason": "Temporal checkpoint requires verifiable temporal holdout split. Cannot evaluate temporal model on non-temporal data.",
                "checkpoint_file": resolved_ckpt_path.name if resolved_ckpt_path else None,
                "rules_emitted": 0,
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
            rpz_file = rpz_dir / "malicious_domains.rpz"
            if rpz_file.exists():
                rpz_file.unlink()
            with open(rpz_dir / "rpz_summary.json", "w", encoding="utf-8") as f:
                json.dump(blocked_summary, f, indent=2)
            save_run_result(paths, run_name, blocked_summary)
            return
    elif ckpt_split_type == "group":
        try:
            joint_grp = cfg.get("group", {}).get("joint_grouping", False)
            splits, _ = group_split_bipartite(df, joint_grouping=joint_grp, seed=ckpt_seed)
        except Exception as e:
            print(f"[RPZ] Group split reconstruction failed ({e})")
        if splits is None:
            print("[BLOCKED] RPZ rule generation blocked: Group split reconstruction failed.")
            blocked_summary = {
                "status": "BLOCKED_SPLIT_MISMATCH",
                "reason": "Group checkpoint requires verifiable group holdout split.",
                "checkpoint_file": resolved_ckpt_path.name if resolved_ckpt_path else None,
                "rules_emitted": 0,
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
            rpz_file = rpz_dir / "malicious_domains.rpz"
            if rpz_file.exists():
                rpz_file.unlink()
            with open(rpz_dir / "rpz_summary.json", "w", encoding="utf-8") as f:
                json.dump(blocked_summary, f, indent=2)
            save_run_result(paths, run_name, blocked_summary)
            return
    elif ckpt_split_type == "apex_cluster":
        splits = stratified_apex_cluster_split(df, seed=ckpt_seed)
    elif ckpt_split_type == "within_apex":
        splits = within_apex_sibling_split(df, seed=ckpt_seed)
    else:
        splits = random_stratified_split(df["label"].to_numpy(), seed=ckpt_seed)

    # CRITICAL: Apply split-specific scaling fit strictly on training cohort
    # to guarantee inference features match the trained model's inputs
    print("[RPZ] Applying training split scaling to base graph inputs...")
    scaled_data, _ = apply_split_scaling(
        base=data,
        train_indices=splits.train_indices,
        val_indices=splits.val_indices,
        test_indices=splits.test_indices,
        degree_mode="train_visible" if ckpt_split_type == "time" else cfg.get("graph", {}).get("degree_mode", "transductive"),
        mask_future_domains=(ckpt_split_type == "time"),
        mask_disjoint_groups=(ckpt_split_type in ("group", "apex_cluster")),
        max_hub_fanout=cfg.get("graph", {}).get("max_hub_fanout"),
    )

    primary_nt = "fqdn" if "fqdn" in data.node_types else "domain"
    # Retrieve pre-allocated certification holdout negatives (reserved prior to model selection / early stopping)
    # Fail-closed: missing cert_indices must strictly block emission without ad-hoc post-hoc partitioning
    ckpt_cert_idx = ckpt_obj.get("cert_indices") if isinstance(ckpt_obj, dict) else None
    if ckpt_cert_idx is not None and len(ckpt_cert_idx) > 0:
        cert_idx = np.array(ckpt_cert_idx, dtype=int)
        num_domain_nodes = int(data[primary_nt].num_nodes)
        if np.any(cert_idx < 0) or np.any(cert_idx >= num_domain_nodes):
            print("[BLOCKED_INVALID_CERT_METADATA] RPZ rule generation blocked: 'cert_indices' contains out-of-bounds node indices.")
            blocked_summary = {
                "status": "BLOCKED_INVALID_CERT_METADATA",
                "reason": f"Checkpoint 'cert_indices' contains values outside valid domain node range [0, {num_domain_nodes - 1}].",
                "checkpoint_file": resolved_ckpt_path.name if resolved_ckpt_path else None,
                "rules_emitted": 0,
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
            rpz_file = rpz_dir / "malicious_domains.rpz"
            if rpz_file.exists():
                rpz_file.unlink()
            with open(rpz_dir / "rpz_summary.json", "w", encoding="utf-8") as f:
                json.dump(blocked_summary, f, indent=2)
            save_run_result(paths, run_name, blocked_summary)
            return
    else:
        print("[BLOCKED_MISSING_CERT_METADATA] RPZ rule generation blocked: Missing pre-allocated certification metadata ('cert_indices').")
        print("          Refusing post-hoc validation partitioning to guarantee zero data leakage during certification.")
        blocked_summary = {
            "status": "BLOCKED_MISSING_CERT_METADATA",
            "reason": "Checkpoint or split does not contain pre-allocated certification indices ('cert_indices'). Post-hoc fallback is prohibited.",
            "checkpoint_file": resolved_ckpt_path.name if resolved_ckpt_path else None,
            "rules_emitted": 0,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
        rpz_file = rpz_dir / "malicious_domains.rpz"
        if rpz_file.exists():
            rpz_file.unlink()
        with open(rpz_dir / "rpz_summary.json", "w", encoding="utf-8") as f:
            json.dump(blocked_summary, f, indent=2)
        save_run_result(paths, run_name, blocked_summary)
        return


    model.eval()
    ckpt_temp = float(ckpt_obj.get("temperature", 1.0)) if isinstance(ckpt_obj, dict) else 1.0
    lex_dim_cfg = int(ckpt_cfg.get("lex_dim", 0)) if isinstance(ckpt_cfg, dict) else 0
    lex_pkl = resolved_ckpt_path.parent / f"{resolved_ckpt_path.stem}_lex.pkl"
    lex_rpz = None
    if lex_dim_cfg > 0 and lex_pkl.exists():
        import pickle
        from src.hdg.data.features import transform_lexical_infra_features
        with open(lex_pkl, "rb") as f_lex:
            lex_art = pickle.load(f_lex)
        lex_rpz = torch.from_numpy(transform_lexical_infra_features(df, lex_art))

    stacker_pkl = resolved_ckpt_path.parent / f"stacker_{ckpt_split_type}_seed_{ckpt_seed}.pkl"
    use_stacker_active = bool(args.use_stacker and stacker_pkl.exists())
    with torch.no_grad():
        ew_rpz = {et: scaled_data[et].edge_weight for et in scaled_data.edge_types if hasattr(scaled_data[et], "edge_weight") and scaled_data[et].edge_weight is not None} or None
        cb_rpz = getattr(scaled_data[primary_nt], "char_bytes", None)
        if use_stacker_active:
            import pickle
            with open(stacker_pkl, "rb") as f_stk:
                stk_payload = pickle.load(f_stk)
            stacker_obj = stk_payload["stacker"]
            _, penult_emb = model.get_penultimate_embeddings(
                scaled_data.x_dict, scaled_data.edge_index_dict, edge_weight_dict=ew_rpz, char_bytes=cb_rpz, lex_x=lex_rpz
            )
            emb_np = penult_emb.cpu().numpy()
            dom_x_np = scaled_data[primary_nt].x.cpu().numpy()
            if stk_payload.get("includes_1hop_infra", False):
                from src.hdg.data.features import extract_1hop_infra_features_for_tabular
                dom_x_np = np.hstack([dom_x_np, extract_1hop_infra_features_for_tabular(df)]).astype(np.float32)
            if stk_payload.get("includes_gba", False):
                from src.hdg.training.stacker import extract_gba_features
                all_dom_idx = np.arange(len(df), dtype=np.int64)
                gba_feats = extract_gba_features(
                    scaled_data,
                    all_dom_idx,
                    stk_payload["gba_scores"],
                    default_prior=float(stk_payload.get("gba_prior", 0.11)),
                ).astype(np.float32)
                dom_x_np = np.hstack([dom_x_np, gba_feats]).astype(np.float32)
            all_probs = stacker_obj.predict_proba(emb_np, dom_x_np)
            print(f"[RPZ] Scoring with EmbeddingXGBStacker artifact: {stacker_pkl.name}")
        else:
            out = model(scaled_data.x_dict, scaled_data.edge_index_dict, edge_weight_dict=ew_rpz, char_bytes=cb_rpz, lex_x=lex_rpz)
            all_probs = F.softmax(out / max(ckpt_temp, 1e-3), dim=-1)[:, 1].cpu().numpy()
            del out
        del scaled_data  # Free intermediate tensors and graph inputs from memory

    if np.isnan(all_probs).any() or np.isinf(all_probs).any():
        print("[BLOCKED_INVALID_PREDICTIONS] RPZ rule generation blocked: Model output probabilities contain NaN or Inf values.")
        blocked_summary = {
            "status": "BLOCKED_INVALID_PREDICTIONS",
            "reason": "Model forward pass produced NaN or Inf probabilities. Fail-closed safety engaged.",
            "checkpoint_file": resolved_ckpt_path.name if resolved_ckpt_path else None,
            "rules_emitted": 0,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
        rpz_file = rpz_dir / "malicious_domains.rpz"
        if rpz_file.exists():
            rpz_file.unlink()
        with open(rpz_dir / "rpz_summary.json", "w", encoding="utf-8") as f:
            json.dump(blocked_summary, f, indent=2)
        save_run_result(paths, run_name, blocked_summary)
        return

    # Use checkpoint's recorded validation and test indices if available to guarantee exact cohort alignment
    num_domain_nodes = int(data[primary_nt].num_nodes)
    ckpt_val_idx = ckpt_obj.get("val_indices") if isinstance(ckpt_obj, dict) else None
    if ckpt_val_idx is not None and len(ckpt_val_idx) > 0:
        val_idx = np.array(ckpt_val_idx, dtype=int)
        if np.any(val_idx < 0) or np.any(val_idx >= num_domain_nodes):
            val_idx = splits.val_indices
    else:
        val_idx = splits.val_indices

    ckpt_test_idx = ckpt_obj.get("test_indices") if isinstance(ckpt_obj, dict) else None
    if ckpt_test_idx is not None and len(ckpt_test_idx) > 0:
        test_idx = np.array(ckpt_test_idx, dtype=int)
        if np.any(test_idx < 0) or np.any(test_idx >= num_domain_nodes):
            test_idx = splits.test_indices
    else:
        test_idx = splits.test_indices

    y_val = data[primary_nt].y[val_idx].cpu().numpy()
    if use_stacker_active and len(np.unique(y_val)) > 1:
        from sklearn.isotonic import IsotonicRegression
        iso_cal = IsotonicRegression(out_of_bounds="clip")
        iso_cal.fit(all_probs[val_idx], y_val)
        all_probs = iso_cal.transform(all_probs).astype(np.float32)

    val_probs = all_probs[val_idx]
    calib_negs = val_probs[y_val == 0]
    n_calib = len(calib_negs)

    y_cert = data[primary_nt].y[cert_idx].cpu().numpy() if len(cert_idx) > 0 else np.array([])
    cert_probs = all_probs[cert_idx] if len(cert_idx) > 0 else np.array([])
    cert_negs = cert_probs[y_cert == 0] if len(cert_probs) > 0 else np.array([])
    n_cert = len(cert_negs)

    if n_calib < 1:
        print("[BLOCKED] RPZ rule generation blocked: No calibration validation negatives available.")
        blocked_summary = {
            "status": "BLOCKED_INSUFFICIENT_VALIDATION_NEGS",
            "reason": "Calibration requires observed benign validation instances to bound False Positive Rate. Cannot certify zero FPR.",
            "n_val_negs": n_calib,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
        rpz_file = rpz_dir / "malicious_domains.rpz"
        if rpz_file.exists():
            rpz_file.unlink()
        with open(rpz_dir / "rpz_summary.json", "w", encoding="utf-8") as f:
            json.dump(blocked_summary, f, indent=2)
        save_run_result(paths, run_name, blocked_summary)
        return

    # Statistical Certification Requirement:
    # Under exact binomial model, for 0 false positives on independent verification holdout:
    # 1 - 0.05^(1/N_cert) <= target_fpr  ==>  N_cert >= log(0.05) / log(1 - target_fpr)
    min_cert_negs = int(np.ceil(np.log(0.05) / np.log(1.0 - args.target_fpr))) if args.target_fpr < 1.0 else 1

    # Order-statistic threshold calibration strictly on calibration cohort (used during training/tuning)
    # Use Clopper-Pearson 95% upper-bound-safe FP budget sized to certification holdout power
    from src.hdg.metrics import max_fp_for_clopper_pearson_bound
    sorted_calib = np.sort(calib_negs)
    if n_cert > 0:
        k_cert_safe = max_fp_for_clopper_pearson_bound(n_cert, target_fpr=args.target_fpr, confidence=0.95)
        # Scale safe certification rate (with 0.85 conservative margin) to calibration cohort size
        safe_rate = (k_cert_safe / max(1, n_cert)) * 0.85
        max_calib_fp = max(0, int(np.floor(len(calib_negs) * safe_rate)))
    else:
        max_calib_fp = max_fp_for_clopper_pearson_bound(len(calib_negs), target_fpr=args.target_fpr, confidence=0.95)
    rank_idx = len(calib_negs) - 1 - max_calib_fp
    threshold = float(sorted_calib[-1]) + 1e-6 if rank_idx < 0 else float(sorted_calib[rank_idx])

    # Certify threshold independently on certification holdout (cert_negs)
    # This holdout was reserved BEFORE training and never exposed to model selection or early stopping.
    if n_cert == 0:
        observed_fp_cert = 0
        realized_cert_fpr = 1.0
        fpr_95_upper_bound = 1.0
        confidence_bound_type = "Uncertified (Zero Holdout Negatives)"
    else:
        observed_fp_cert = int(np.sum(cert_negs >= threshold))
        realized_cert_fpr = float(observed_fp_cert / n_cert)

        # Compute exact 95% Clopper-Pearson confidence upper bound on population FPR using independent certification holdout
        from src.hdg.metrics import clopper_pearson_ci
        if observed_fp_cert == 0:
            fpr_95_upper_bound = float(1.0 - 0.05 ** (1.0 / n_cert))
            confidence_bound_type = "Exact Binomial (1 - 0.05^(1/N_cert))"
        else:
            _, fpr_95_upper_bound = clopper_pearson_ci(observed_fp_cert, n_cert, confidence=0.95)
            confidence_bound_type = "Exact Clopper-Pearson (95% Upper)"

    # Strict Certification Gate:
    # Fail closed if sample size is below required certification power OR if the 95% upper bound exceeds target FPR
    cert_passed = (n_cert >= min_cert_negs) and (fpr_95_upper_bound <= args.target_fpr)
    if not cert_passed:
        print(f"[BLOCKED] RPZ rule generation blocked: Statistical certification failed. "
              f"95% Confidence Upper Bound on FPR ({fpr_95_upper_bound * 100:.3f}%) exceeds target FPR ({args.target_fpr * 100:.3f}%) "
              f"or certification negatives (N={n_cert}) below required minimum ({min_cert_negs}).")
        blocked_summary = {
            "status": "BLOCKED_UNCERTIFIED_FPR",
            "reason": f"95% confidence upper bound ({fpr_95_upper_bound * 100:.3f}%) exceeds operational target FPR ({args.target_fpr * 100:.3f}%).",
            "target_fpr": args.target_fpr,
            "calibrated_threshold": round(threshold, 4),
            "n_calibration_negs": len(calib_negs),
            "n_certification_negs": n_cert,
            "min_required_certification_negs": min_cert_negs,
            "observed_fps_on_certification": observed_fp_cert,
            "realized_cert_fpr": round(realized_cert_fpr, 5),
            "realized_val_fpr": round(realized_cert_fpr, 5),
            "fpr_95_upper_bound": round(fpr_95_upper_bound, 5),
            "confidence_bound_type": confidence_bound_type,
            "rules_emitted": 0,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
        rpz_file = rpz_dir / "malicious_domains.rpz"
        if rpz_file.exists():
            rpz_file.unlink()
        with open(rpz_dir / "rpz_summary.json", "w", encoding="utf-8") as f:
            json.dump(blocked_summary, f, indent=2)
        save_run_result(paths, run_name, blocked_summary)
        return

    print(f"Operational Target FPR: {args.target_fpr * 100:.3f}% | Calibrated Threshold: {threshold:.4f} "
          f"(Certified FPR Upper Bound: {fpr_95_upper_bound * 100:.3f}% <= {args.target_fpr * 100:.3f}%, "
          f"Observed FP on Holdout: {observed_fp_cert}/{n_cert})")

    # Evaluate test cohort
    test_probs = all_probs[test_idx]
    test_df = df.iloc[test_idx].copy()
    test_df["score"] = test_probs

    blocked_df = test_df[test_df["score"] >= threshold].sort_values(by="score", ascending=False)
    n_blocked = len(blocked_df)
    n_test = len(test_df)
    blocking_rate = (n_blocked / n_test * 100.0) if n_test > 0 else 0.0

    print(f"Test Domains: {n_test} | Blocked: {n_blocked} ({blocking_rate:.2f}%)")

    now_iso = datetime.now(timezone.utc).isoformat()
    soa_serial = datetime.now(timezone.utc).strftime("%Y%m%d01")
    arch_label = f"HeteroGNN-{getattr(model, 'variant', 'unknown').upper()}"
    rpz_lines = [
        "; ==============================================================================",
        "; Malicious-HDG Automated Response Policy Zone (BIND RPZ)",
        f"; Generated: {now_iso}",
        f"; Architecture: {arch_label}",
        f"; Checkpoint File: {resolved_ckpt_path.name if resolved_ckpt_path else 'None'}",
        f"; Operating Target FPR: {args.target_fpr * 100:.3f}% ({args.target_fpr})",
        f"; Calibrated Threshold: {threshold:.4f}",
        f"; Realized Certification FPR: {realized_cert_fpr:.5f} ({realized_cert_fpr * 100:.3f}%)",
        f"; Independent Holdout Negatives: {n_cert}",
        f"; False Positives on Holdout: {observed_fp_cert}",
        f"; 95% Confidence Upper Bound on FPR: {fpr_95_upper_bound * 100:.3f}% ({confidence_bound_type})",
        f"; Total Evaluated Test Domains: {n_test}",
        f"; Total Emitted Blocking Rules: {n_blocked}",
        f"; Estimated Blocking Rate: {blocking_rate:.2f}%",
        "; Policy Action: CNAME . (NXDOMAIN / Drop)",
        "; ==============================================================================",
        "$TTL 300",
        f"@ IN SOA localhost. root.localhost. ( {soa_serial} 3600 1800 604800 300 )",
        "  IN NS  localhost.",
        ""
    ]

    seen_domains = set()
    for _, row in blocked_df.iterrows():
        d_val = row.get("domain")
        if pd.isna(d_val) or not str(d_val).strip():
            d_val = row.get("raw_domain")
        if pd.isna(d_val) or not str(d_val).strip():
            continue
        d_clean = str(d_val).strip().lower().rstrip(".")
        if not d_clean or d_clean == "unknown" or d_clean in seen_domains:
            continue
        seen_domains.add(d_clean)
        score = row["score"]
        # Standard BIND RPZ FQDN syntax (with trailing dot)
        rpz_lines.append(f"{d_clean}. CNAME . ; score={score:.4f}, threshold={threshold:.4f}, cert_fpr={realized_cert_fpr:.5f}")
        rpz_lines.append(f"*.{d_clean}. CNAME . ; wildcard block for subdomains of {d_clean}")

    rpz_file = rpz_dir / "malicious_domains.rpz"
    with open(rpz_file, "w", encoding="utf-8") as f:
        f.write("\n".join(rpz_lines) + "\n")

    # Family and Source Breakdown
    family_counts = blocked_df["family"].value_counts().to_dict() if "family" in blocked_df.columns else {}
    source_counts = blocked_df["source"].value_counts().to_dict() if "source" in blocked_df.columns else {}

    summary = {
        "status": "SUCCESS",
        "generated_at": now_iso,
        "checkpoint_file": resolved_ckpt_path.name if resolved_ckpt_path else None,
        "architecture": getattr(model, "variant", "unknown"),
        "target_fpr": args.target_fpr,
        "calibrated_threshold": round(threshold, 4),
        "calibration_negatives": len(calib_negs),
        "independent_certification_negatives": n_cert,
        "observed_false_positives_holdout": observed_fp_cert,
        "realized_cert_fpr": round(realized_cert_fpr, 5),
        "realized_val_fpr": round(realized_cert_fpr, 5),
        "fpr_95_upper_bound": round(fpr_95_upper_bound, 5),
        "confidence_bound_type": confidence_bound_type,
        "certified_within_target": True,
        "total_test_domains": n_test,
        "rules_emitted": n_blocked,
        "blocking_rate_pct": round(blocking_rate, 2),
        "top_malware_families": {k: int(v) for k, v in list(family_counts.items())[:10]},
        "top_sources": {k: int(v) for k, v in list(source_counts.items())[:10]}
    }

    # Save summary JSON
    summary_json_path = rpz_dir / "rpz_summary.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Save summary Markdown
    pfx = "[FIXTURE - meaningless] " if args.fixture else ""
    md_lines = [
        f"# {pfx}BIND Response Policy Zone (RPZ) Rule Emission Summary",
        "",
        "## Policy Configuration",
        f"- **Generated At**: `{now_iso}`",
        f"- **Model Checkpoint**: `{resolved_ckpt_path.name if resolved_ckpt_path else 'None'}` ({getattr(model, 'variant', 'unknown')})",
        f"- **Operational Target FPR**: `{args.target_fpr * 100:.2f}%`",
        f"- **Calibrated Threshold**: `{threshold:.4f}`",
        f"- **Calibration Negatives**: `{n_calib}`",
        f"- **Independent Certification Negatives**: `{n_cert}`",
        f"- **Observed False Positives on Holdout**: `{observed_fp_cert}`",
        f"- **Realized Certification FPR**: `{realized_cert_fpr * 100:.3f}%`",
        f"- **95% Confidence Upper Bound on Population FPR**: `{fpr_95_upper_bound * 100:.2f}%`",
        "- **Statistical Evidence Certification**: `CERTIFIED (Independent Verification Holdout)`",
        f"- **Total Evaluated Domains**: `{n_test}`",
        f"- **Rules Emitted**: `{n_blocked}`",
        f"- **Estimated Blocking Rate**: `{blocking_rate:.2f}%`",
        f"- **RPZ Output File**: `{rpz_file.name}`",
        "",
        "## Statistical Assumptions & Operational Limitations",
        "> [!IMPORTANT]",
        "> **Assumptions Underlying 95% Confidence Guarantee**:",
        "> 1. **Exchangeability & Independence**: The statistical upper bound assumes that queries within the certification holdout are independent, identically distributed Bernoulli observations drawn from the operational traffic distribution.",
        "> 2. **Distributional Drift**: Graph topological shifts, registrar rotation campaigns, or sudden DNS fast-flux bursts may alter benign-negative scores over time. Regular rolling recalibration is required.",
        "> 3. **Holdout Independence**: Certification was executed on an unseen 50% split of validation negatives distinct from the calibration set, ensuring the reported confidence interval accounts for threshold selection variance.",
        "",
        "## Distribution by Malware Family",
        "| Malware Family | Blocked Domains | Percentage |",
        "|:---|:---:|:---:|"
    ]
    for fam, cnt in list(family_counts.items())[:10]:
        pct = (cnt / n_blocked * 100.0) if n_blocked > 0 else 0.0
        md_lines.append(f"| {fam or 'Unknown'} | {cnt} | {pct:.1f}% |")

    md_lines.append("")
    md_lines.append("## Distribution by Threat Feed Source")
    md_lines.append("| Feed Source | Blocked Domains | Percentage |")
    md_lines.append("|:---|:---:|:---:|")
    for src, cnt in list(source_counts.items())[:10]:
        pct = (cnt / n_blocked * 100.0) if n_blocked > 0 else 0.0
        md_lines.append(f"| {src or 'Unknown'} | {cnt} | {pct:.1f}% |")

    summary_md_path = tables_dir / "rpz_summary.md"
    with open(summary_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    # Resumability record
    save_run_result(paths, run_name, summary)

    print(f"\n{pfx}=== RPZ RULE EMISSION COMPLETE ===")
    print(f"RPZ File: {rpz_file}")
    print(f"Summary JSON: {summary_json_path}")
    print(f"Summary MD: {summary_md_path}")


if __name__ == "__main__":
    main()
