#!/usr/bin/env python3
"""
Malicious-HDG: Adversarial Robustness & GNNGuard Structural Defense Evaluator.

Scientific Purpose & Threat Model:
----------------------------------
Evaluates the robustness of Malicious-HDG heterogeneous GNNs against coordinated structural
adversarial evasion under the Persistently Poisoned Target (PPT) threat model (Nazzal et al., 2023):
1. Attack Threat Model (4 Configurations per Evasion Budget k in {1, 2, 5, 10}):
   - (A) `Clean SAGE`: Undefended standard Relational GraphSAGE evaluated on unattacked graph.
   - (B) `Attacked Undefended SAGE`: SAGE evaluated under coordinated multi-surface fake edge injection
         (IP, NS, registrar, certificate) targeted at high-degree benign infrastructure (purity >= 99%)
         plus feature manipulation of controllable DNS/certificate fields to benign medians.
   - (C) `Attacked + GNNGuard (SAGE_Guard)`: Defended GraphSAGE with cosine edge pruning (tau=0.1)
         evaluated on the exact same attacked graph.
   - (D) `Clean SAGE_Guard`: Defended model evaluated on the clean graph to quantify benign overhead.
2. Reviewer-Aligned Robustness Metrics (Objective O5):
   - Attack Impact (Delta_att): m_B - m_A (Undefended F1 - Clean F1; negative shows evasion degradation).
   - Residual Gap: m_C - m_A (Defended F1 - Clean F1; gap remaining between defense and clean baseline).
   - Defended Gain: m_C - m_B (Defended F1 - Undefended F1; positive shows defense recovery).
   - Recovery Score: Defended Gain / (-Delta_att) = (m_C - m_B) / (m_A - m_B).
   - Evaluates TPR at certified 0.1% FPR and realized test FPR.
3. Memory & Hardware Protocol:
   - Perturbations are constructed on CPU, then transferred atomically to GPU (Constraint #6).
   - Strict FP32 precision (`allow_tf32=False`) ensures cosine edge similarities preserve epsilon margins.
   - Deallocates models, attacked graphs, and flushes CUDA cache after each seed.
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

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
from src.hdg.eval.attack import generate_structural_attack, evaluate_attacked_model
from src.hdg.config import (
    load_config,
    get_resolved_paths,
    init_thread_pool,
    should_skip_run,
    save_run_result
)
from src.hdg.data.graph import apply_split_scaling
from src.hdg.data.splits import random_stratified_split
from src.hdg.training.train import train_eval_gnn


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Adversarial Structural Attack with GNNGuard Recovery.")
    parser.add_argument("--fixture", action="store_true", help="Run against data_fixture/")
    parser.add_argument("--smoke", action="store_true", help="Run in smoke test mode")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML")
    parser.add_argument("--device", type=str, default="cpu", help="Device to use ('cpu', 'cuda', 'cuda:N')")
    parser.add_argument("--single-seed", type=int, default=None, help="Run single seed")
    parser.add_argument("--epochs", type=int, default=None, help="Training epochs")
    parser.add_argument("--max-domains", type=int, default=None, help="Cap total domains")
    parser.add_argument("--out-dir", type=str, default=None, help="Directory to save output tables")
    parser.add_argument("--force", action="store_true", help="Overwrite existing cached runs")
    args = parser.parse_args()

    init_thread_pool()
    cfg = load_config(args.config)
    paths = get_resolved_paths(cfg, is_fixture=args.fixture, is_smoke=args.smoke, root_dir=REPO_ROOT)

    device = resolve_device(args.device)
    is_cuda = (device.type == "cuda")
    if is_cuda:
        dev_idx = device.index if device.index is not None else 0
        mem_frac = os.environ.get("HDG_GPU_MEMORY_FRACTION", "auto")
        min_vram = float(os.environ.get("MIN_FREE_VRAM", "15.0"))
        setup_shared_gpu_environment(dev_idx=dev_idx, memory_fraction=mem_frac, min_free_vram_gb=min_vram)

    if args.out_dir:
        out_dir = Path(args.out_dir)
        paths.results_dir = out_dir.parent if out_dir.name == "tables" else out_dir
    elif is_cuda and not (args.smoke or args.fixture):
        paths.results_dir = REPO_ROOT / "results" / "real_gpu"
        out_dir = paths.results_dir / "tables"
    else:
        out_dir = paths.results_dir / "tables"
    paths.check_write_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    parquet_file = paths.processed_dir / "domains.parquet"
    graph_file = paths.processed_dir / "heterodata.pt"
    if not parquet_file.exists() or not graph_file.exists():
        raise FileNotFoundError("Processed files not found. Run 01_parse.py and 02_build_graph.py first.")

    from src.hdg.data.graph import load_aligned_graph_cohort

    pfx = "[SMOKE] " if args.smoke else ("[FIXTURE] " if args.fixture else "[REAL] ")
    print(f"{pfx}Loading aligned domain metadata and base graph...")
    base_graph, df, manifest = load_aligned_graph_cohort(paths.processed_dir)

    if args.single_seed is not None:
        seeds = [args.single_seed]
    elif args.smoke:
        seeds = [42]
    else:
        seeds = cfg.get("randomness", {}).get("evaluation_seeds", [42, 1337, 2024, 777, 999])

    if args.epochs is not None:
        train_epochs = args.epochs
    elif args.smoke or args.fixture:
        train_epochs = 3
    else:
        train_epochs = cfg.get("model", {}).get("training", {}).get("epochs", 30)

    patience = 2 if (args.smoke or args.fixture) else cfg.get("model", {}).get("training", {}).get("patience", 10)
    budgets = [1, 2] if args.smoke else cfg.get("attack", {}).get("budgets", [1, 2, 5, 10])
    surfaces = cfg.get("attack", {}).get("surfaces", ["ip", "nameserver", "registrar", "certificate"])
    manipulate_features = cfg.get("attack", {}).get("manipulate_features", True)

    print(f"{pfx}Evaluating structural attacks across budgets {budgets} over {len(seeds)} seed(s)...")

    results_by_budget: Dict[int, List[Dict[str, Any]]] = {k: [] for k in budgets}

    for s in seeds:
        run_name = f"attack_eval_seed_{s}"
        print(f"\n--- Seed {s} Attack Evaluation ---")

        if should_skip_run(paths.results_dir, run_name, force=args.force):
            print(f"  [RESUME] Skipping run: {run_name}")
            with open(paths.results_dir / "runs" / f"{run_name}.json", "r", encoding="utf-8") as f:
                r_cached = json.load(f)
            for k_str, b_stat in r_cached["budgets"].items():
                results_by_budget[int(k_str)].append(b_stat)
            continue

        splits = random_stratified_split(df["label"].to_numpy(), seed=s)
        clean_scaled, _ = apply_split_scaling(base_graph, splits.train_indices, val_indices=splits.val_indices)

        in_channels = {nt: clean_scaled[nt].x.shape[1] for nt in clean_scaled.node_types}
        m_cfg = cfg.get("model", {})
        p_nt = "fqdn" if "fqdn" in clean_scaled.node_types else "domain"
        has_cb = hasattr(clean_scaled[p_nt], "char_bytes") and clean_scaled[p_nt].char_bytes is not None
        use_char_cnn = bool(m_cfg.get("use_char_cnn", False) and has_cb)
        char_cnn_dim = int(m_cfg.get("char_cnn_dim", 16))
        use_comp_gate = bool(m_cfg.get("use_completeness_gate", False))
        use_raw_skip = bool(m_cfg.get("use_raw_skip", False))

        # Model A: Standard Undefended SAGEConv (use_gated_agg=False, use_raw_skip=False)
        print(f"  Training clean Standard SAGEConv model (Model A, Seed {s})...")
        torch.manual_seed(s)
        np.random.seed(s)
        random.seed(s)
        model_sage = HeteroGNN(
            metadata=clean_scaled.metadata(),
            in_channels_dict=in_channels,
            variant="sage",
            use_gated_agg=False,
            use_char_cnn=use_char_cnn,
            char_cnn_dim=char_cnn_dim,
            use_completeness_gate=use_comp_gate,
            use_raw_skip=False,
        )
        eval_sage_clean, y_test, p_sage_clean, trained_sage = train_eval_gnn(
            model=model_sage, data=clean_scaled, splits=splits, df=df, epochs=train_epochs, patience=patience, device=device, seed=s
        )

        # Model D: SHetGCN + GNNGuard (Defense)
        print(f"  Training clean SHetGCN + GNNGuard model (Model D, Seed {s})...")
        torch.manual_seed(s)
        np.random.seed(s)
        random.seed(s)
        model_guard = HeteroGNN(
            metadata=clean_scaled.metadata(),
            in_channels_dict=in_channels,
            variant="sage_guard",
            use_char_cnn=use_char_cnn,
            char_cnn_dim=char_cnn_dim,
            use_completeness_gate=use_comp_gate,
            use_raw_skip=use_raw_skip,
        )
        eval_guard_clean, _, p_guard_clean, trained_guard = train_eval_gnn(
            model=model_guard, data=clean_scaled, splits=splits, df=df, epochs=train_epochs, patience=patience, device=device, seed=s
        )

        # Model E (Ablation): Gated-SAGE (IIF sigmoid gating without GNNGuard cosine pruning)
        print(f"  Training clean Gated-SAGE ablation model (Model E, Seed {s})...")
        torch.manual_seed(s)
        np.random.seed(s)
        random.seed(s)
        model_gated = HeteroGNN(
            metadata=clean_scaled.metadata(),
            in_channels_dict=in_channels,
            variant="sage",
            use_gated_agg=True,
            use_char_cnn=use_char_cnn,
            char_cnn_dim=char_cnn_dim,
            use_completeness_gate=use_comp_gate,
            use_raw_skip=use_raw_skip,
        )
        eval_gated_clean, _, p_gated_clean, trained_gated = train_eval_gnn(
            model=model_gated, data=clean_scaled, splits=splits, df=df, epochs=train_epochs, patience=patience, device=device, seed=s
        )

        th_sage = eval_sage_clean["threshold"]
        th_01_sage = eval_sage_clean.get("operating_points", {}).get("tpr_at_0.1pct_fpr", {}).get("threshold", 0.5)

        th_guard = eval_guard_clean["threshold"]
        th_01_guard = eval_guard_clean.get("operating_points", {}).get("tpr_at_0.1pct_fpr", {}).get("threshold", 0.5)

        th_gated = eval_gated_clean["threshold"]
        th_01_gated = eval_gated_clean.get("operating_points", {}).get("tpr_at_0.1pct_fpr", {}).get("threshold", 0.5)

        clean_mal_mask = (p_sage_clean[y_test == 1] >= th_sage)

        seed_budget_results = {}
        for k in budgets:
            print(f"    Evaluating attack budget k = {k}...")
            attacked_data = generate_structural_attack(
                clean_data=clean_scaled,
                splits=splits,
                budget=k,
                rho=1.0,
                surfaces=surfaces,
                manipulate_features=manipulate_features,
                seed=s
            )

            # (B) Attacked undefended SAGE
            res_b = evaluate_attacked_model(
                model=trained_sage,
                data=attacked_data,
                splits=splits,
                threshold=th_sage,
                operating_threshold_01=th_01_sage,
                clean_detected_mask=clean_mal_mask
            )

            # (C) Attacked defended SAGE_Guard
            res_c = evaluate_attacked_model(
                model=trained_guard,
                data=attacked_data,
                splits=splits,
                threshold=th_guard,
                operating_threshold_01=th_01_guard,
                clean_detected_mask=(p_guard_clean[y_test == 1] >= th_guard)
            )

            # (E) Attacked Gated-SAGE ablation
            res_e = evaluate_attacked_model(
                model=trained_gated,
                data=attacked_data,
                splits=splits,
                threshold=th_gated,
                operating_threshold_01=th_01_gated,
                clean_detected_mask=(p_gated_clean[y_test == 1] >= th_gated)
            )

            a_f1 = eval_sage_clean["f1"]
            b_f1 = res_b["f1"]
            c_f1 = res_c["f1"]
            d_f1 = eval_guard_clean["f1"]

            robustness_delta = b_f1 - a_f1
            denom_recovery = a_f1 - b_f1
            recovery = (c_f1 - b_f1) / denom_recovery if abs(denom_recovery) > 1e-6 else 1.0

            b_stat = {
                "budget": k,
                "clean_sage": {
                    "roc_auc": eval_sage_clean["roc_auc"],
                    "f1": a_f1,
                    "recall": eval_sage_clean["recall"],
                    "tpr_at_0.1pct_fpr": eval_sage_clean.get("operating_points", {}).get("tpr_at_0.1pct_fpr", {}).get("tpr", 0.0),
                    "realised_fpr_0.1pct": eval_sage_clean.get("operating_points", {}).get("tpr_at_0.1pct_fpr", {}).get("realised_test_fpr", 0.0)
                },
                "attacked_sage_undefended": {
                    "roc_auc": res_b["roc_auc"],
                    "f1": b_f1,
                    "recall": res_b["recall"],
                    "tpr_at_0.1pct_fpr": res_b["tpr_at_0.1pct_fpr"],
                    "realised_fpr_0.1pct": res_b.get("realised_fpr_0.1pct", 0.0),
                    "evasion_rate": res_b["evasion_rate"],
                    "robustness_delta": round(robustness_delta, 4)
                },
                "attacked_sage_guard_defended": {
                    "roc_auc": res_c["roc_auc"],
                    "f1": c_f1,
                    "recall": res_c["recall"],
                    "tpr_at_0.1pct_fpr": res_c["tpr_at_0.1pct_fpr"],
                    "realised_fpr_0.1pct": res_c.get("realised_fpr_0.1pct", 0.0),
                    "evasion_rate": res_c["evasion_rate"],
                    "recovery_score": round(recovery, 4)
                },
                "clean_sage_guard_defense_cost": {
                    "f1": d_f1,
                    "f1_cost": round(d_f1 - a_f1, 4)
                },
                "attacked_gated_sage_ablation": {
                    "roc_auc": res_e["roc_auc"],
                    "f1": res_e["f1"],
                    "tpr_at_0.1pct_fpr": res_e["tpr_at_0.1pct_fpr"],
                    "evasion_rate": res_e["evasion_rate"],
                }
            }
            results_by_budget[k].append(b_stat)
            seed_budget_results[str(k)] = b_stat
            del attacked_data
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        save_dir = out_dir.parent if (args.out_dir and out_dir.name == "tables") else (Path(args.out_dir) if args.out_dir else paths.results_dir)
        save_run_result(save_dir, run_name, {
            "experiment": "attack_eval",
            "seed": s,
            "budgets": seed_budget_results,
            "provenance": get_execution_provenance(device)
        })

        del model_sage, model_guard, model_gated, trained_sage, trained_guard, trained_gated, clean_scaled
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Aggregate over seeds
    from src.hdg.eval.attack import compute_attack_robustness_differences

    aggregated_attack: Dict[str, Any] = {}
    for k, runs in results_by_budget.items():
        if not runs:
            continue
        clean_f1 = [r["clean_sage"]["f1"] for r in runs]
        atk_f1 = [r["attacked_sage_undefended"]["f1"] for r in runs]
        guard_f1 = [r["attacked_sage_guard_defended"]["f1"] for r in runs]
        clean_fpr = [r["clean_sage"].get("realised_fpr_0.1pct", 0.0) for r in runs]
        atk_fpr = [r["attacked_sage_undefended"].get("realised_fpr_0.1pct", 0.0) for r in runs]
        guard_fpr = [r["attacked_sage_guard_defended"].get("realised_fpr_0.1pct", 0.0) for r in runs]
        evasion_rates = [r["attacked_sage_undefended"]["evasion_rate"] for r in runs]
        recoveries = [r["attacked_sage_guard_defended"]["recovery_score"] for r in runs]
        atk_tpr01 = [r["attacked_sage_undefended"].get("tpr_at_0.1pct_fpr", 0.0) for r in runs]
        guard_tpr01 = [r["attacked_sage_guard_defended"].get("tpr_at_0.1pct_fpr", 0.0) for r in runs]
        gated_f1 = [r.get("attacked_gated_sage_ablation", {}).get("f1", 0.0) for r in runs]

        diffs = compute_attack_robustness_differences(clean_f1, atk_f1, guard_f1, n_bootstrap=1000)

        aggregated_attack[f"budget_{k}"] = {
            "budget": k,
            "num_seeds": len(runs),
            "clean_f1_mean": round(float(np.mean(clean_f1)), 4),
            "clean_f1_std": round(float(np.std(clean_f1)), 4),
            "clean_fpr_mean": round(float(np.mean(clean_fpr)), 6),
            "attacked_undefended_f1_mean": round(float(np.mean(atk_f1)), 4),
            "attacked_undefended_f1_std": round(float(np.std(atk_f1)), 4),
            "attacked_undefended_fpr_mean": round(float(np.mean(atk_fpr)), 6),
            "attacked_undefended_tpr01_mean": round(float(np.mean(atk_tpr01)), 4),
            "attacked_guard_f1_mean": round(float(np.mean(guard_f1)), 4),
            "attacked_guard_f1_std": round(float(np.std(guard_f1)), 4),
            "attacked_guard_fpr_mean": round(float(np.mean(guard_fpr)), 6),
            "attacked_guard_tpr01_mean": round(float(np.mean(guard_tpr01)), 4),
            "attacked_gated_sage_f1_mean": round(float(np.mean(gated_f1)), 4),
            "evasion_rate_mean": round(float(np.mean(evasion_rates)), 4),
            "recovery_score_mean": round(float(np.mean(recoveries)), 4),
            "robustness_differences": diffs
        }

    # Save JSON
    json_path = out_dir / "attack_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(aggregated_attack, f, indent=2)

    # Markdown Summary Table
    pfx_t = "[FIXTURE - meaningless] " if args.fixture else ""
    md_lines = [
        f"# {pfx_t}Adversarial Structural Attack & GNNGuard Recovery",
        "*Multi-instance PPT threat model: Attacker injects fake edges to top benign infrastructure (ranked by degree * train-benign purity >= 99%)*",
        f"*Evaluated across {len(seeds)} seeded runs (mean ± std) with paired bootstrap 95% CIs*",
        "",
        "| Budget (k) | Clean SAGE F1 (FPR) | Attacked Undefended F1 (FPR) | Attacked + GNNGuard F1 (FPR) | Attacked Gated-SAGE F1 | Evasion Rate | TPR@0.1%FPR (Undef → Guard) | Δ_att [95% CI] | Residual Gap [95% CI] | Defended Gain [95% CI] | Recovery Score |",
        "|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|"
    ]
    for b_key, stat in aggregated_attack.items():
        k_val = stat["budget"]
        diffs = stat.get("robustness_differences", {})
        d_att = diffs.get("delta_att", {})
        r_gap = diffs.get("residual_gap", {})
        d_gain = diffs.get("defended_gain", {})

        d_att_str = f"{d_att.get('mean', 0.0):+.4f} [{d_att.get('ci_95', (0,0))[0]:+.4f}, {d_att.get('ci_95', (0,0))[1]:+.4f}]" if d_att else "N/A"
        r_gap_str = f"{r_gap.get('mean', 0.0):+.4f} [{r_gap.get('ci_95', (0,0))[0]:+.4f}, {r_gap.get('ci_95', (0,0))[1]:+.4f}]" if r_gap else "N/A"
        d_gain_str = f"{d_gain.get('mean', 0.0):+.4f} [{d_gain.get('ci_95', (0,0))[0]:+.4f}, {d_gain.get('ci_95', (0,0))[1]:+.4f}]" if d_gain else "N/A"

        c_str = f"{stat['clean_f1_mean']:.4f} ({stat['clean_fpr_mean']*100:.3f}%)"
        u_str = f"{stat['attacked_undefended_f1_mean']:.4f} ({stat['attacked_undefended_fpr_mean']*100:.3f}%)"
        g_str = f"{stat['attacked_guard_f1_mean']:.4f} ({stat['attacked_guard_fpr_mean']*100:.3f}%)"
        gs_str = f"{stat.get('attacked_gated_sage_f1_mean', 0.0):.4f}"
        ev_str = f"{stat.get('evasion_rate_mean', 0.0)*100:.1f}%"
        tpr01_str = f"{stat.get('attacked_undefended_tpr01_mean', 0.0)*100:.1f}% → {stat.get('attacked_guard_tpr01_mean', 0.0)*100:.1f}%"

        md_lines.append(
            f"| k = {k_val} | {c_str} | {u_str} | {g_str} | {gs_str} | {ev_str} | {tpr01_str} | {d_att_str} | {r_gap_str} | {d_gain_str} | {stat['recovery_score_mean']*100:.1f}% |"
        )
    md_lines.append("")
    md_lines.append("> **Metric O5 Definitions (Unified Reviewer Sign Convention: m_B - m_A, m_C - m_A, m_C - m_B)**:")
    md_lines.append("> 1. **Δ_att (Attack Impact)**: m_B - m_A (Attacked Undefended F1 - Clean F1; negative indicates evasion degradation)")
    md_lines.append("> 2. **Residual Gap**: m_C - m_A (Attacked Defended F1 - Clean F1; negative indicates gap relative to clean baseline)")
    md_lines.append("> 3. **Defended Gain**: m_C - m_B (Attacked Defended F1 - Attacked Undefended F1; positive indicates defense recovery)")
    md_lines.append("> Algebraic identity: Residual Gap = Attack Impact + Defended Gain.")

    md_path = out_dir / "attack_results.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"\n{pfx}=== ATTACK EVALUATION COMPLETE ===")
    print(f"Results JSON: {json_path}")
    print(f"Results Markdown: {md_path}")


if __name__ == "__main__":
    main()
