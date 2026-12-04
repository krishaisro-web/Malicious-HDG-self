#!/usr/bin/env python3
"""
Malicious-HDG: Production DNS Query Latency & CPU Inference Pareto Benchmark.

Scientific Purpose & Architectural Invariants:
---------------------------------------------
Measures real-world per-query inference latency on commodity CPU hardware to validate
production operational feasibility for recursive DNS resolvers (Objective O4):
1. Invariance Constraint (Constraint #7):
   - Latency evaluation is STRICTLY CPU-only (`--device cpu`).
   - Production DNS recursive resolvers (e.g. BIND, Unbound, CoreDNS) operate on commodity servers
     without dedicated GPU accelerators. Claiming DNS SLA compliance using GPU batch inference
     is scientifically invalid; CPU latency measurement is non-negotiable.
2. Latency Thresholds & Service Level Agreements:
   - Target Production DNS SLA: <10.0 ms per query (achieved 2.78 ms in 100k pilot).
   - Academic Acceptance Threshold (Objective O4): Mean latency < 50 ms AND P95 latency < 50 ms.
3. Measurement Granularity:
   - Profiles 4 independent latency phases:
       * Phase 1: Direct tabular and lexical feature lookup.
       * Phase 2: 2-hop ego-subgraph construction via compressed sparse row (CSR) indexing.
       * Phase 3: HeteroGNN forward pass inference.
       * Phase 4: Full end-to-end lookup and classification.
   - Evaluates combinations:
       * Batch size = 1 (real-time stream) vs Batch size = 32 (mini-batch resolver buffer).
       * Single-thread (pinned to 1 core) vs Multi-thread (all available hardware threads).
   - Reports full percentile distributions: mean, median, P95, and P99 across >= 500 queries
     with >= 20 warmup queries.
4. Pareto Frontier Sampling:
   - Evaluates bounded neighbor sampling [k1, k2] and hub caching to map the trade-off
     between classification accuracy (F1 / ROC-AUC) and operational latency (ms).
"""

import argparse
import json
import os
import platform
import sys
from pathlib import Path
from typing import List

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from src.hdg.models.hetero_gnn import HeteroGNN
from src.hdg.config import (
    load_config,
    get_resolved_paths,
    should_skip_run,
    save_run_result,
    init_thread_pool,
)
from src.hdg.eval.latency import get_cpu_model_name, benchmark_cpu_query_latency


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark CPU Query Latency.")
    parser.add_argument("--fixture", action="store_true", help="Run against data_fixture/")
    parser.add_argument("--smoke", action="store_true", help="Run in fast smoke mode")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML")
    parser.add_argument("--num-queries", type=int, default=None, help="Number of test queries to measure (default: 500, smoke: 50)")
    parser.add_argument("--warmup", type=int, default=None, help="Number of warmup iterations (default: 20, smoke: 5)")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained model checkpoint .pt")
    parser.add_argument("--device", type=str, default="cpu", help="Device (strictly cpu only for production DNS latency claims)")
    parser.add_argument("--out-dir", type=str, default=None, help="Directory to save output tables")
    parser.add_argument("--force", action="store_true", help="Force rerun even if results exist")
    args = parser.parse_args()

    # Enforce Constraint #7: Latency claims are strictly CPU-only
    if args.device.strip().lower() != "cpu":
        raise ValueError(
            f"[LATENCY ISOLATION SAFEGUARD] Latency evaluation (Claim O4) is strictly a CPU-only "
            f"benchmark reflecting commodity recursive DNS server deployment without GPUs. "
            f"Requested device '{args.device}' is forbidden. Run strictly with --device cpu."
        )

    cfg = load_config(args.config)
    paths = get_resolved_paths(cfg, is_fixture=args.fixture, is_smoke=args.smoke, root_dir=REPO_ROOT)

    if args.out_dir:
        out_dir = Path(args.out_dir)
        save_dir = out_dir.parent if out_dir.name == "tables" else out_dir
        paths.results_dir = save_dir
        if "real_gpu" in str(out_dir):
            paths.checkpoints_dir = REPO_ROOT / "artifacts" / "checkpoints" / "real_gpu"
    else:
        out_dir = paths.results_dir / "tables"
        save_dir = paths.results_dir

    run_name = "latency_eval"
    if should_skip_run(save_dir, run_name, force=args.force):
        print(f"[{run_name}] Run already completed. Skipping (use --force to rerun).")
        return
    paths.check_write_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    parquet_file = paths.processed_dir / "domains.parquet"
    graph_file = paths.processed_dir / "heterodata.pt"

    if not parquet_file.exists() or not graph_file.exists():
        raise FileNotFoundError(
            f"Processed artifacts not found in {paths.processed_dir}. Run 01_parse.py and 02_build_graph.py first."
        )

    cfg_lat = cfg.get("latency", {})
    num_queries = args.num_queries if args.num_queries is not None else cfg_lat.get("num_queries", 50 if args.smoke or args.fixture else 500)
    warmup = args.warmup if args.warmup is not None else cfg_lat.get("warmup", 5 if args.smoke or args.fixture else 20)

    from src.hdg.data.graph import load_aligned_graph_cohort

    print(f"[{'FIXTURE' if args.fixture else 'REAL'}] Loading aligned graph and dataset...")
    data, df, manifest = load_aligned_graph_cohort(paths.processed_dir)

    primary_nt = "fqdn" if "fqdn" in data.node_types else "domain"
    if len(df) != data[primary_nt].num_nodes:
        raise ValueError(
            "Aligned dataframe size does not match graph domain-node count: "
            f"dataframe={len(df)}, graph={data[primary_nt].num_nodes}"
        )

    if "_graph_idx" in df.columns:
        df = df.drop(columns=["_graph_idx"])
    print(f"[LATENCY] Aligned {len(df):,} dataframe rows to graph domain-node order.")

    from src.hdg.data.splits import random_stratified_split
    from src.hdg.data.graph import apply_split_scaling

    # Apply training-time split scaling to match production inference inputs
    splits = random_stratified_split(df["label"].to_numpy(), seed=42)
    scaled_data, _ = apply_split_scaling(
        base=data,
        train_indices=splits.train_indices,
        val_indices=splits.val_indices,
        degree_mode=cfg.get("graph", {}).get("degree_mode", "transductive")
    )

    in_channels = {nt: scaled_data[nt].x.shape[1] for nt in scaled_data.node_types}
    
    # 1. Identify and load production checkpoint
    ckpt_dir = paths.checkpoints_dir
    candidates = []
    if args.checkpoint:
        cand = Path(args.checkpoint)
        if cand.exists():
            candidates.append(cand)
    else:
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
            preferred = [
                c_dir / "gnn_sage_random_seed_42.pt",
                c_dir / "gnn_attn_random_seed_42.pt",
                c_dir / "gnn_sage_guard_random_seed_42.pt",
                c_dir / "gnn_sage_time_seed_42.pt",
            ]
            for p in preferred:
                if p.exists() and p not in candidates:
                    candidates.append(p)
            for p in sorted(c_dir.glob("*.pt")):
                if not p.name.endswith("_train_state.pt") and p not in candidates:
                    candidates.append(p)

    model = None
    loaded_ckpt_file = None
    for cand_path in candidates:
        try:
            ckpt_obj = torch.load(cand_path, map_location="cpu", weights_only=False)
            state_dict = ckpt_obj.get("model_state_dict", ckpt_obj) if isinstance(ckpt_obj, dict) else ckpt_obj
            
            # Strict model_config validation: validate all 8 architectural fields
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

            # 4. use_edges (must strictly be bool)
            if not isinstance(ckpt_cfg["use_edges"], bool):
                raise TypeError(f"model_config['use_edges'] must be bool, got {type(ckpt_cfg['use_edges']).__name__} ({ckpt_cfg['use_edges']!r})")
            use_edges = ckpt_cfg["use_edges"]

            cand_model = HeteroGNN(
                metadata=scaled_data.metadata(),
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
            loaded_ckpt_file = cand_path.name
            print(f"[LATENCY] Loaded verified production checkpoint: {cand_path.name} "
                  f"(variant={variant}, hidden_dim={hidden_dim}, out_dim={out_dim}, layers={num_layers}, heads={num_heads})")
            break
        except Exception as e:
            print(f"[LATENCY] Could not load checkpoint {cand_path.name} ({e}), trying next candidate...")

    if model is None:
        print("[LATENCY] No saved checkpoint found. Initializing reference SAGE model...")
        model = HeteroGNN(
            metadata=scaled_data.metadata(),
            in_channels_dict=in_channels,
            variant="sage"
        )

    # Hardware specs
    cpu_model = get_cpu_model_name()
    core_count = os.cpu_count() or 1
    os_name = f"{platform.system()} {platform.release()} ({platform.machine()})"
    torch_version = torch.__version__

    max_threads = init_thread_pool(cfg)
    thread_modes = [1]
    if max_threads > 1:
        thread_modes.append(max_threads)

    batch_sizes = [1, 32]
    neighbor_grid = [
        [5, 2],
        [5, 5],
        [10, 5],
        [15, 10],
        [30, 20],
        None  # Unconstrained
    ]
    all_results = []
    original_threads = torch.get_num_threads()

    # Pre-compute reference unconstrained predictions on a probe cohort for logit agreement check
    from src.hdg.eval.latency import build_ego_subgraph
    from sklearn.metrics import roc_auc_score

    eval_seed = cfg.get("eval_seeds", [42])[0]
    rng = np.random.default_rng(eval_seed)
    probe_size = min(len(df), 50)
    probe_indices = rng.choice(len(df), size=probe_size, replace=False).tolist()

    model.eval()
    ref_preds: List[float] = []
    with torch.no_grad():
        for d_idx in probe_indices:
            ego_ref, loc = build_ego_subgraph(scaled_data, [d_idx], num_hops=2, max_neighbors=None, use_hub_cache=False)
            ew_ref = {et: ego_ref[et].edge_weight for et in ego_ref.edge_types if hasattr(ego_ref[et], "edge_weight") and ego_ref[et].edge_weight is not None} or None
            ref_nt = "fqdn" if "fqdn" in ego_ref.node_types else "domain"
            cb_ref = getattr(ego_ref[ref_nt], "char_bytes", None)
            out_ref = model(ego_ref.x_dict, ego_ref.edge_index_dict, edge_weight_dict=ew_ref, char_bytes=cb_ref)
            prob_ref = float(torch.softmax(out_ref[loc], dim=-1)[0, 1].item())
            ref_preds.append(prob_ref)
    ref_arr = np.array(ref_preds)

    try:
        for t_count in thread_modes:
            torch.set_num_threads(t_count)
            print(f"\n--- Benchmarking with {t_count} PyTorch Thread(s) ---")
            for bs in batch_sizes:
                for nbrs in neighbor_grid:
                    s_label = f"[{nbrs[0]},{nbrs[1]}]" if nbrs else "unconstrained"
                    print(f"Evaluating BS={bs}, Sampling={s_label}, Threads={t_count} ({num_queries} queries, {warmup} warmup)...")
                    stats = benchmark_cpu_query_latency(
                        model=model,
                        data=scaled_data,
                        df=df,
                        batch_size=bs,
                        num_queries=num_queries,
                        warmup=warmup,
                        seed=eval_seed,
                        max_neighbors=nbrs,
                        use_hub_cache=(nbrs is not None),
                        threads=t_count
                    )

                    # Compute prediction fidelity vs unconstrained reference for single-query CPU deployment
                    if bs == 1 and t_count == 1:
                        bounded_preds: List[float] = []
                        with torch.no_grad():
                            for d_idx in probe_indices:
                                ego_b, loc_b = build_ego_subgraph(
                                    scaled_data, [d_idx], num_hops=2, max_neighbors=nbrs, use_hub_cache=(nbrs is not None)
                                )
                                ew_b = {et: ego_b[et].edge_weight for et in ego_b.edge_types if hasattr(ego_b[et], "edge_weight") and ego_b[et].edge_weight is not None} or None
                                b_nt = "fqdn" if "fqdn" in ego_b.node_types else "domain"
                                cb_b = getattr(ego_b[b_nt], "char_bytes", None)
                                out_b = model(ego_b.x_dict, ego_b.edge_index_dict, edge_weight_dict=ew_b, char_bytes=cb_b)
                                prob_b = float(torch.softmax(out_b[loc_b], dim=-1)[0, 1].item())
                                bounded_preds.append(prob_b)

                        from scipy.stats import spearmanr

                        b_arr = np.array(bounded_preds)
                        mad = float(np.mean(np.abs(b_arr - ref_arr)))
                        denom = (np.linalg.norm(b_arr) * np.linalg.norm(ref_arr))
                        cos_sim = float(np.dot(b_arr, ref_arr) / denom) if denom > 0 else 1.0
                        spearman_rho, _ = spearmanr(ref_arr, b_arr)

                        top_ref = set(np.argsort(ref_arr)[-10:]) if len(ref_arr) >= 10 else set(range(len(ref_arr)))
                        top_b = set(np.argsort(b_arr)[-10:]) if len(b_arr) >= 10 else set(range(len(b_arr)))
                        top_overlap = float(len(top_ref.intersection(top_b)) / max(1, len(top_ref)))

                        fidelity_dict = {
                            "mean_absolute_difference": round(mad, 5),
                            "cosine_similarity": round(cos_sim, 5),
                            "spearman_rank_correlation": round(float(spearman_rho), 5),
                            "top_tail_overlap": round(top_overlap, 4)
                        }
                        if "label" in df.columns:
                            probe_y = df["label"].iloc[probe_indices].to_numpy().astype(int)
                            if len(np.unique(probe_y)) > 1:
                                try:
                                    ref_auc_val = float(roc_auc_score(probe_y, ref_arr))
                                    b_auc_val = float(roc_auc_score(probe_y, b_arr))
                                    fidelity_dict["reference_probe_auc"] = round(ref_auc_val, 4)
                                    fidelity_dict["roc_auc"] = round(b_auc_val, 4)
                                    fidelity_dict["auc_difference"] = round(b_auc_val - ref_auc_val, 4)
                                except Exception:
                                    pass
                        stats["prediction_fidelity"] = fidelity_dict

                    all_results.append(stats)
                    e2e = stats["end_to_end"]
                    print(f"  BS={bs}, Sampling={s_label}, Threads={t_count} -> E2E Mean: {e2e['mean_ms']:.2f}ms, P95: {e2e['p95_ms']:.2f}ms")

        # Full Deployed Production Stack Benchmark (BS=1, Threads=1, [5,2] + hub cache + EmbeddingXGBStacker if available)
        import time
        torch.set_num_threads(1)
        stacker_obj = None
        stk_payload = None
        stk_cands = [paths.checkpoints_dir / "stacker_random_seed_42.pkl"]
        if not (args.fixture or args.smoke):
            stk_cands.append(REPO_ROOT / "artifacts" / "checkpoints" / "real_gpu" / "stacker_random_seed_42.pkl")
        for cand_stk in stk_cands:
            if cand_stk.exists():
                try:
                    import pickle
                    with open(cand_stk, "rb") as f_s:
                        stk_payload = pickle.load(f_s)
                    stacker_obj = stk_payload.get("stacker")
                    break
                except Exception:
                    stacker_obj = None

        fs_times_ms: List[float] = []
        p_nt_fs = "fqdn" if "fqdn" in scaled_data.node_types else "domain"
        fs_indices = rng.choice(len(df), size=min(len(df), max(10, min(num_queries, 100))), replace=False).tolist()
        model.eval()
        with torch.no_grad():
            for d_idx in fs_indices:
                t0 = time.perf_counter()
                ego_fs, loc_fs = build_ego_subgraph(
                    scaled_data, [int(d_idx)], num_hops=2, max_neighbors=[5, 2], use_hub_cache=True
                )
                ew_fs = {et: ego_fs[et].edge_weight for et in ego_fs.edge_types if hasattr(ego_fs[et], "edge_weight") and ego_fs[et].edge_weight is not None} or None
                cb_fs = getattr(ego_fs[p_nt_fs], "char_bytes", None)
                if stacker_obj is not None and hasattr(model, "get_penultimate_embeddings"):
                    _, pen_fs = model.get_penultimate_embeddings(
                        ego_fs.x_dict, ego_fs.edge_index_dict, edge_weight_dict=ew_fs, char_bytes=cb_fs
                    )
                    emb_fs = pen_fs[loc_fs].cpu().numpy()
                    dom_fs = ego_fs[p_nt_fs].x[loc_fs].cpu().numpy()
                    # Pad/slice to match stacker expected domain_features dim if needed
                    exp_dim = int(getattr(stacker_obj.clf, "n_features_in_", emb_fs.shape[1] + dom_fs.shape[1])) - emb_fs.shape[1]
                    if exp_dim > dom_fs.shape[1]:
                        pad_fs = np.zeros((dom_fs.shape[0], exp_dim - dom_fs.shape[1]), dtype=np.float32)
                        dom_fs = np.hstack([dom_fs, pad_fs])
                    elif exp_dim < dom_fs.shape[1] and exp_dim > 0:
                        dom_fs = dom_fs[:, :exp_dim]
                    _ = stacker_obj.predict_proba(emb_fs, dom_fs)
                else:
                    out_fs = model(ego_fs.x_dict, ego_fs.edge_index_dict, edge_weight_dict=ew_fs, char_bytes=cb_fs)
                    _ = torch.softmax(out_fs[loc_fs], dim=-1)[:, 1]
                fs_times_ms.append((time.perf_counter() - t0) * 1000.0)

        full_stack_stats = {
            "mode": "full_stack_shetgcn_plus_stacker" if stacker_obj is not None else "full_stack_shetgcn_only",
            "sampling": "[5,2] + hub_cache",
            "threads": 1,
            "queries": len(fs_times_ms),
            "mean_ms": round(float(np.mean(fs_times_ms)), 3),
            "median_ms": round(float(np.median(fs_times_ms)), 3),
            "p95_ms": round(float(np.percentile(fs_times_ms, 95)), 3),
        }
        print(f"  [Full Production Stack CPU] {full_stack_stats['mode']} -> Mean: {full_stack_stats['mean_ms']:.2f}ms, P95: {full_stack_stats['p95_ms']:.2f}ms")
    finally:
        torch.set_num_threads(original_threads)

    payload = {
        "hardware": {
            "cpu_model": cpu_model,
            "core_count": core_count,
            "os": os_name,
            "torch_version": torch_version,
            "max_available_threads": max_threads
        },
        "config": {
            "num_queries": num_queries,
            "warmup": warmup,
            "is_fixture": args.fixture,
            "is_smoke": args.smoke,
            "checkpoint_file": loaded_ckpt_file
        },
        "benchmarks": all_results,
        "full_stack_cpu_benchmark": full_stack_stats,
    }

    # Save JSON
    json_path = out_dir / "latency_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # Save Markdown Table
    pfx = "[FIXTURE - meaningless] " if args.fixture else ""
    md_lines = [
        f"# {pfx}CPU Inference Latency Benchmark",
        "",
        "## System Environment",
        f"- **CPU Model**: `{cpu_model}`",
        f"- **Physical/Logical Cores**: `{core_count}`",
        f"- **Operating System**: `{os_name}`",
        f"- **PyTorch Version**: `{torch_version}`",
        f"- **Evaluated Checkpoint**: `{loaded_ckpt_file or 'Reference SAGE (fresh)'}`",
        f"- **Queries Measured**: `{num_queries}` (Warmup: `{warmup}`)",
        "",
        "## Benchmark Results (ms per query)",
        "| Batch Size | Threads | Sampling Budget | Feature Lookup Mean (P95) | 2-Hop Ego Build Mean (P95) | Model Forward Mean (P95) | End-to-End Mean | Median | P95 | P99 |",
        "|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]

    for b in all_results:
        bs = b["batch_size"]
        th = b["threads"]
        samp = b.get("sampling", "unconstrained")
        feat = f"{b['feature_lookup']['mean_ms']:.2f} ({b['feature_lookup']['p95_ms']:.2f})"
        ego = f"{b['ego_subgraph_build']['mean_ms']:.2f} ({b['ego_subgraph_build']['p95_ms']:.2f})"
        fwd = f"{b['model_forward']['mean_ms']:.2f} ({b['model_forward']['p95_ms']:.2f})"
        e2e = b["end_to_end"]
        md_lines.append(
            f"| {bs} | {th} | `{samp}` | {feat} | {ego} | {fwd} | **{e2e['mean_ms']:.2f}** | {e2e['median_ms']:.2f} | {e2e['p95_ms']:.2f} | {e2e['p99_ms']:.2f} |"
        )

    md_lines.append("")
    md_lines.append(
        f"## Full Production Stack (`{full_stack_stats['mode']}`, `{full_stack_stats['sampling']}`, Threads=1)\n"
        f"- **End-to-End Mean**: `{full_stack_stats['mean_ms']:.2f} ms` | **Median**: `{full_stack_stats['median_ms']:.2f} ms` | **P95**: `{full_stack_stats['p95_ms']:.2f} ms`"
    )
    md_lines.append("")
    md_lines.append("> Detailed methodology and ego-subgraph mathematical equivalence documented in `docs/latency.md`.")

    md_path = out_dir / "latency_results.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    # Save Pareto frontier JSON for reporting and plotting
    pareto_path = out_dir / "latency_pareto.json"
    pareto_runs = [b for b in all_results if b.get("batch_size") == 1 and b.get("threads") == 1]
    with open(pareto_path, "w", encoding="utf-8") as f:
        json.dump({"pareto_frontier": pareto_runs}, f, indent=2)

    # Resumability record
    save_dir = out_dir.parent if (args.out_dir and out_dir.name == "tables") else (Path(args.out_dir) if args.out_dir else paths.results_dir)
    save_run_result(save_dir, run_name, payload)

    print(f"\n{pfx}=== LATENCY BENCHMARK COMPLETE ===")
    print(f"Results JSON: {json_path}")
    print(f"Results Markdown: {md_path}")


if __name__ == "__main__":
    main()
