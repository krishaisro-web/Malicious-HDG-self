"""
Streaming domain evaluation for online updates in Malicious-HDG.
Implements:
1. Reservoir sampling buffer for domain replay.
2. Continual learning / streaming evaluation comparing:
   - Retrain from scratch (cumulative historical data, upper bound)
   - Naive fine-tuning (online training on new month; vulnerable to catastrophic forgetting)
   - Replay buffer (reservoir sample of size 1000 mixed with incoming month)
3. Evaluates forward performance (F1, TPR@0.1% FPR, ROC-AUC) on new month T+1.
4. Evaluates backward transfer / forgetting on month 1 at each incremental step.
"""

from copy import deepcopy
import logging
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData

from src.hdg.models.hetero_gnn import HeteroGNN
from src.hdg.metrics import choose_optimal_threshold

logger = logging.getLogger(__name__)


class ReservoirBuffer:
    """Fixed-capacity reservoir sampling buffer for historical training domains."""

    def __init__(self, capacity: int = 1000, seed: int = 42) -> None:
        self.capacity = capacity
        self.buffer: List[int] = []
        self.total_seen = 0
        self.rng = np.random.default_rng(seed)

    def add(self, indices: np.ndarray) -> None:
        for idx in indices:
            self.total_seen += 1
            if len(self.buffer) < self.capacity:
                self.buffer.append(int(idx))
            else:
                j = self.rng.integers(0, self.total_seen)
                if j < self.capacity:
                    self.buffer[j] = int(idx)

    def get_sample(self, n: Optional[int] = None) -> np.ndarray:
        if not self.buffer:
            return np.empty(0, dtype=int)
        if n is None or n >= len(self.buffer):
            return np.array(self.buffer, dtype=int)
        sampled = self.rng.choice(self.buffer, size=n, replace=False)
        return np.array(sampled, dtype=int)

    def __len__(self) -> int:
        return len(self.buffer)


def evaluate_on_indices(
    model: nn.Module,
    data: HeteroData,
    eval_indices: np.ndarray,
    y_true_all: np.ndarray,
    threshold: float = 0.5,
    val_indices: Optional[np.ndarray] = None,
    calibrated_threshold_01: Optional[float] = None
) -> Dict[str, float]:
    """
    Evaluates model on specified domain indices.
    Operating point TPR @ 0.1% FPR is evaluated using a frozen validation-calibrated threshold.
    Test labels are never used to choose the operating point.
    """
    model.eval()
    with torch.no_grad():
        ew_s = {et: data[et].edge_weight for et in data.edge_types if hasattr(data[et], "edge_weight") and data[et].edge_weight is not None} or None
        p_nt = "fqdn" if "fqdn" in data.node_types else "domain"
        cb_s = getattr(data[p_nt], "char_bytes", None)
        out = model(data.x_dict, data.edge_index_dict, edge_weight_dict=ew_s, char_bytes=cb_s) if hasattr(model, "forward_with_aux") else model(data.x_dict, data.edge_index_dict)
        probs = F.softmax(out[eval_indices], dim=-1)[:, 1].cpu().numpy()

    y_eval = y_true_all[eval_indices]
    if len(np.unique(y_eval)) < 2:
        auc = 0.5
        tpr_at_01 = 0.0
        rfpr_at_01 = 0.0
        chosen_th_01 = calibrated_threshold_01 if calibrated_threshold_01 is not None else 0.5
    else:
        auc = float(roc_auc_score(y_eval, probs))
        
        # Strictly determine operating threshold using validation negatives, NEVER test labels
        if calibrated_threshold_01 is not None:
            chosen_th_01 = float(calibrated_threshold_01)
        elif val_indices is not None and len(val_indices) > 0:
            with torch.no_grad():
                v_probs = F.softmax(out[val_indices], dim=-1)[:, 1].cpu().numpy()
            v_negs = v_probs[y_true_all[val_indices] == 0]
            if len(v_negs) > 0:
                sorted_v_negs = np.sort(v_negs)
                cutoff_idx = int(np.ceil((1.0 - 0.001) * (len(sorted_v_negs) - 1)))
                chosen_th_01 = float(sorted_v_negs[cutoff_idx])
            else:
                chosen_th_01 = 0.5
        else:
            chosen_th_01 = 0.5

        # Evaluate realized metrics on the test cohort using the frozen calibrated threshold
        test_pos = probs[y_eval == 1]
        test_negs = probs[y_eval == 0]
        tpr_at_01 = float(np.mean(test_pos >= chosen_th_01)) if len(test_pos) > 0 else 0.0
        rfpr_at_01 = float(np.mean(test_negs >= chosen_th_01)) if len(test_negs) > 0 else 0.0

    y_pred = (probs >= threshold).astype(int)
    f1 = float(f1_score(y_eval, y_pred, zero_division=0))
    prec = float(precision_score(y_eval, y_pred, zero_division=0))
    rec = float(recall_score(y_eval, y_pred, zero_division=0))

    return {
        "roc_auc": round(auc, 4),
        "f1": round(f1, 4),
        "tpr_at_01_fpr": round(tpr_at_01, 4),
        "realized_fpr_at_01": round(rfpr_at_01, 6),
        "calibrated_threshold_01": round(float(chosen_th_01), 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "threshold": round(float(threshold), 4),
        "num_samples": len(eval_indices)
    }


def compute_fisher_diagonal(
    model: nn.Module,
    data: HeteroData,
    indices: np.ndarray,
    y_tensor: torch.Tensor,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """
    Computes diagonal Fisher Information Matrix F_i and anchor weights theta*
    for TrafficStream-style Elastic Weight Consolidation (EWC).
    """
    model.eval()
    ew = {et: data[et].edge_weight for et in data.edge_types if hasattr(data[et], "edge_weight") and data[et].edge_weight is not None} or None
    p_nt = "fqdn" if "fqdn" in data.node_types else "domain"
    cb = getattr(data[p_nt], "char_bytes", None)

    model.zero_grad(set_to_none=True)
    out = model(data.x_dict, data.edge_index_dict, edge_weight_dict=ew, char_bytes=cb) if hasattr(model, "forward_with_aux") else model(data.x_dict, data.edge_index_dict)
    loss = F.cross_entropy(out[indices], y_tensor[indices])
    loss.backward()

    fisher: Dict[str, torch.Tensor] = {}
    anchor: Dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        anchor[name] = param.detach().clone()
        if param.grad is not None:
            fisher[name] = (param.grad.detach() ** 2).clone()
        else:
            fisher[name] = torch.zeros_like(param.detach())
    model.zero_grad(set_to_none=True)
    return fisher, anchor


def train_step(
    model: nn.Module,
    data: HeteroData,
    train_indices: np.ndarray,
    val_indices: np.ndarray,
    y_tensor: torch.Tensor,
    y_true_all: np.ndarray,
    epochs: int = 20,
    lr: float = 0.005,
    weight_decay: float = 0.0001,
    ewc_state: Optional[Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]] = None,
    ewc_lambda: float = 100.0,
) -> Tuple[nn.Module, float]:
    """Runs a training loop (optionally with EWC regularization) and returns tuned threshold."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_loss = float("inf")
    best_weights = deepcopy(model.state_dict())

    ew_tr = {et: data[et].edge_weight for et in data.edge_types if hasattr(data[et], "edge_weight") and data[et].edge_weight is not None} or None
    p_nt = "fqdn" if "fqdn" in data.node_types else "domain"
    cb_tr = getattr(data[p_nt], "char_bytes", None)

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        out = model(data.x_dict, data.edge_index_dict, edge_weight_dict=ew_tr, char_bytes=cb_tr) if hasattr(model, "forward_with_aux") else model(data.x_dict, data.edge_index_dict)
        loss = F.cross_entropy(out[train_indices], y_tensor[train_indices])
        if ewc_state is not None and ewc_lambda > 0.0:
            fisher, anchor = ewc_state
            ewc_pen = out.sum() * 0.0
            for name, param in model.named_parameters():
                if param.requires_grad and name in fisher and name in anchor:
                    ewc_pen = ewc_pen + torch.sum(fisher[name] * (param - anchor[name]) ** 2)
            loss = loss + 0.5 * float(ewc_lambda) * ewc_pen
        loss.backward()
        optimizer.step()

        # Simple validation loss tracking
        model.eval()
        with torch.no_grad():
            v_out = model(data.x_dict, data.edge_index_dict, edge_weight_dict=ew_tr, char_bytes=cb_tr) if hasattr(model, "forward_with_aux") else model(data.x_dict, data.edge_index_dict)
            v_loss = F.cross_entropy(v_out[val_indices], y_tensor[val_indices]).item()
            if v_loss < best_loss:
                best_loss = v_loss
                best_weights = deepcopy(model.state_dict())

    model.load_state_dict(best_weights)
    model.eval()
    with torch.no_grad():
        v_out = model(data.x_dict, data.edge_index_dict, edge_weight_dict=ew_tr, char_bytes=cb_tr) if hasattr(model, "forward_with_aux") else model(data.x_dict, data.edge_index_dict)
        v_probs = F.softmax(v_out[val_indices], dim=-1)[:, 1].cpu().numpy()
        v_true = y_true_all[val_indices]

    if len(np.unique(v_true)) >= 2:
        val_thresh = choose_optimal_threshold(v_true, v_probs)
    else:
        val_thresh = 0.5

    return model, val_thresh


from src.hdg.data.graph import apply_split_scaling


def calibrate_operating_threshold(
    model: nn.Module,
    data: HeteroData,
    val_indices: np.ndarray,
    y_true_all: np.ndarray,
    target_fpr: float = 0.001
) -> float:
    """Calibrates low-FPR operating threshold strictly on validation negatives."""
    model.eval()
    with torch.no_grad():
        ew_c = {et: data[et].edge_weight for et in data.edge_types if hasattr(data[et], "edge_weight") and data[et].edge_weight is not None} or None
        p_nt = "fqdn" if "fqdn" in data.node_types else "domain"
        cb_c = getattr(data[p_nt], "char_bytes", None)
        out = model(data.x_dict, data.edge_index_dict, edge_weight_dict=ew_c, char_bytes=cb_c) if hasattr(model, "forward_with_aux") else model(data.x_dict, data.edge_index_dict)
        probs = F.softmax(out[val_indices], dim=-1)[:, 1].cpu().numpy()
    val_negs = probs[y_true_all[val_indices] == 0]
    if len(val_negs) == 0:
        return 0.5
    sorted_v_negs = np.sort(val_negs)
    if target_fpr <= 0.005 and len(sorted_v_negs) >= 500:
        from src.hdg.metrics import max_fp_for_clopper_pearson_bound
        k_safe = max_fp_for_clopper_pearson_bound(len(sorted_v_negs), target_fpr=target_fpr, confidence=0.95)
        cutoff_idx = max(0, min(len(sorted_v_negs) - 1, len(sorted_v_negs) - 1 - k_safe))
    else:
        cutoff_idx = int(np.ceil((1.0 - target_fpr) * (len(sorted_v_negs) - 1)))
    return float(sorted_v_negs[cutoff_idx])


def incremental_ego_update_eval(
    model: nn.Module,
    data: HeteroData,
    event_indices: np.ndarray,
    max_events: int = 20,
) -> Dict[str, Any]:
    """
    Simulates TrafficStream per-event local ego-subgraph embedding update without
    full-graph retraining using bounded [5, 2] 2-hop ego-subgraph extraction.
    """
    import time
    from src.hdg.eval.latency import build_ego_subgraph

    if len(event_indices) == 0:
        return {"num_events": 0, "mean_ms": 0.0}

    sample_idx = event_indices[:min(max_events, len(event_indices))]
    model.eval()
    latencies_ms: List[float] = []
    p_nt = "fqdn" if "fqdn" in data.node_types else "domain"
    with torch.no_grad():
        for d_idx in sample_idx:
            t0 = time.perf_counter()
            ego_sub, local_ids = build_ego_subgraph(
                data,
                target_domain_indices=[int(d_idx)],
                num_hops=2,
                max_neighbors=[5, 2],
                use_hub_cache=True,
            )
            ew_e = {et: ego_sub[et].edge_weight for et in ego_sub.edge_types if hasattr(ego_sub[et], "edge_weight") and ego_sub[et].edge_weight is not None} or None
            cb_e = getattr(ego_sub[p_nt], "char_bytes", None)
            out_e = model(ego_sub.x_dict, ego_sub.edge_index_dict, edge_weight_dict=ew_e, char_bytes=cb_e) if hasattr(model, "forward_with_aux") else model(ego_sub.x_dict, ego_sub.edge_index_dict)
            _ = F.softmax(out_e[local_ids], dim=-1)[:, 1]
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "num_events": int(len(sample_idx)),
        "mean_ms": round(float(np.mean(latencies_ms)), 3),
    }


def _build_t_reg_windows(df: pd.DataFrame, min_per_class: int = 10) -> Tuple[pd.Series, str]:
    """Builds chronological RDAP registration birth-cohort windows (`YYYY-Q#` or `YYYY`) from `t_reg`."""
    if "t_reg" not in df.columns:
        return pd.Series([None] * len(df), index=df.index), "t_reg"
    dt = pd.to_datetime(df["t_reg"], errors="coerce", utc=True)
    # Try yearly cohorts first for dense multi-class representation
    years = dt.dt.year
    win = years.apply(lambda y: f"{int(y)}" if pd.notna(y) else None)
    # Check how many years have both classes >= min_per_class
    valid_yrs = []
    for y_str in sorted(win.dropna().unique().tolist()):
        sub_y = df.loc[win == y_str, "label"].to_numpy()
        if int((sub_y == 1).sum()) >= min_per_class and int((sub_y == 0).sum()) >= min_per_class:
            valid_yrs.append(y_str)
    if len(valid_yrs) >= 2:
        return win, "t_reg_year"
    # Fallback to pre-2021 vs yearly/quarterly buckets
    q_win = dt.apply(lambda d: f"{d.year}-Q{(d.month - 1) // 3 + 1}" if pd.notna(d) else None)
    return q_win, "t_reg_quarter"


def run_streaming_evaluation(
    data: HeteroData,
    df: pd.DataFrame,
    temporal_col: str = "t_month",
    replay_reservoir_size: int = 1000,
    epochs_scratch: int = 40,
    epochs_finetune: int = 15,
    max_months: Optional[int] = None,
    seed: int = 42,
    temporal_axis: str = "t_month",
) -> Dict[str, Any]:
    """
    Executes incremental streaming evaluation over consecutive chronological windows.
    Supports `temporal_axis` in {'t_month', 't_reg_quarter', 'auto'} and evaluates:
      - `retrain_from_scratch`
      - `naive_finetune`
      - `replay` (ReservoirBuffer)
      - `trafficstream_ewc_replay` (TrafficStream-style EWC + ReservoirBuffer replay)
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    resolved_axis = temporal_col
    win_series = df[temporal_col] if temporal_col in df.columns else pd.Series([None] * len(df), index=df.index)

    def _extract_valid_windows(w_ser: pd.Series) -> Tuple[List[str], List[str], Dict[str, Dict[str, np.ndarray]]]:
        u_wins = sorted(w_ser.dropna().unique().tolist())
        v_wins = []
        w_data: Dict[str, Dict[str, np.ndarray]] = {}
        for m in u_wins:
            m_idx = df.index[w_ser == m].to_numpy()
            m_labels = df.loc[m_idx, "label"].to_numpy()
            if len(np.unique(m_labels)) >= 2 and len(m_idx) >= 10:
                v_wins.append(m)
                pos_idx = m_idx[m_labels == 1]
                neg_idx = m_idx[m_labels == 0]
                rng.shuffle(pos_idx)
                rng.shuffle(neg_idx)

                n_pos_train = max(1, int(len(pos_idx) * 0.70))
                n_pos_val = max(1, int(len(pos_idx) * 0.15))
                n_neg_train = max(1, int(len(neg_idx) * 0.70))
                n_neg_val = max(1, int(len(neg_idx) * 0.15))

                tr = np.concatenate([pos_idx[:n_pos_train], neg_idx[:n_neg_train]])
                va = np.concatenate([pos_idx[n_pos_train:n_pos_train+n_pos_val], neg_idx[n_neg_train:n_neg_train+n_neg_val]])
                te = np.concatenate([pos_idx[n_pos_train+n_pos_val:], neg_idx[n_neg_train+n_neg_val:]])

                rng.shuffle(tr)
                rng.shuffle(va)
                rng.shuffle(te)

                w_data[m] = {"train": tr, "val": va, "test": te}
        return u_wins, v_wins, w_data

    if temporal_axis == "t_reg_quarter":
        win_series, resolved_axis = _build_t_reg_windows(df, min_per_class=10)
        unique_months, valid_months, month_data = _extract_valid_windows(win_series)
    else:
        unique_months, valid_months, month_data = _extract_valid_windows(win_series)
        if temporal_axis == "auto" and len(valid_months) < 2:
            treg_ser, treg_axis = _build_t_reg_windows(df, min_per_class=10)
            u_tr, v_tr, d_tr = _extract_valid_windows(treg_ser)
            if len(v_tr) >= 2:
                win_series, resolved_axis = treg_ser, treg_axis
                unique_months, valid_months, month_data = u_tr, v_tr, d_tr

    if max_months is not None and len(valid_months) > max_months:
        valid_months = valid_months[:max_months]

    if len(valid_months) < 2:
        month_class_counts = {}
        for m in unique_months:
            m_labels = df.loc[win_series == m, "label"].to_numpy()
            month_class_counts[str(m)] = {
                "total": int(len(m_labels)),
                "malware": int((m_labels == 1).sum()),
                "benign": int((m_labels == 0).sum())
            }
        logger.warning(
            f"Streaming evaluation cannot proceed: need >= 2 valid months with both classes, found {len(valid_months)}."
        )
        return {
            "status": "BLOCKED_INSUFFICIENT_DATA",
            "reason": f"Need at least 2 valid months with both classes for continual learning, but found {len(valid_months)}.",
            "valid_months": valid_months,
            "all_months": unique_months,
            "month_class_counts": month_class_counts,
            "temporal_column": resolved_axis,
            "steps": [],
            "message": "Streaming evaluation blocked due to lack of multiple consecutive multi-class months."
        }

    p_nt = "fqdn" if "fqdn" in data.node_types else "domain"
    y_tensor = data[p_nt].y
    y_true_all = y_tensor.cpu().numpy()

    # Month 0 initialization
    m0 = valid_months[0]
    m0_splits = month_data[m0]

    # Build cutoff-appropriate scaled graph for Month 0
    # Future months' domains are masked from message passing
    all_future_domains = np.concatenate([month_data[m]["train"] for m in valid_months[1:]] +
                                        [month_data[m]["val"] for m in valid_months[1:]] +
                                        [month_data[m]["test"] for m in valid_months[1:]] +
                                        [m0_splits["test"]])
    m0_scaled_data, _ = apply_split_scaling(
        base=data,
        train_indices=m0_splits["train"],
        val_indices=m0_splits["val"],
        test_indices=all_future_domains,
        degree_mode="train_visible",
        mask_future_domains=True
    )

    in_channels = {nt: m0_scaled_data[nt].x.shape[1] for nt in m0_scaled_data.node_types}

    def build_fresh_model() -> HeteroGNN:
        has_cb = hasattr(m0_scaled_data[p_nt], "char_bytes") and m0_scaled_data[p_nt].char_bytes is not None
        return HeteroGNN(
            metadata=m0_scaled_data.metadata(),
            in_channels_dict=in_channels,
            variant="sage",
            hidden_dim=64,
            out_dim=32,
            num_layers=2,
            use_gated_agg=True,
            use_char_cnn=has_cb,
            char_cnn_dim=32,
            use_completeness_gate=True,
        )

    # Train base model on Month 0 using scaled, cutoff graph
    base_model = build_fresh_model()
    base_model, m0_thresh = train_step(
        model=base_model,
        data=m0_scaled_data,
        train_indices=m0_splits["train"],
        val_indices=m0_splits["val"],
        y_tensor=y_tensor,
        y_true_all=y_true_all,
        epochs=epochs_scratch
    )

    # Calibrate operating threshold at 0.1% FPR strictly on Month 0 validation negatives
    m0_calibrated_th_01 = calibrate_operating_threshold(
        base_model, m0_scaled_data, m0_splits["val"], y_true_all, target_fpr=0.001
    )

    # Evaluate Month 0 baseline using frozen calibrated threshold
    m0_baseline_perf = evaluate_on_indices(
        base_model, m0_scaled_data, m0_splits["test"], y_true_all,
        threshold=m0_thresh,
        val_indices=m0_splits["val"],
        calibrated_threshold_01=m0_calibrated_th_01
    )

    # Models for the 4 strategies (incl. TrafficStream-style EWC + Replay)
    model_finetune = deepcopy(base_model)
    model_replay = deepcopy(base_model)
    model_trafficstream = deepcopy(base_model)
    ts_ewc_state = compute_fisher_diagonal(model_trafficstream, m0_scaled_data, m0_splits["train"], y_tensor)

    replay_buffer = ReservoirBuffer(capacity=replay_reservoir_size, seed=seed)
    replay_buffer.add(m0_splits["train"])

    cumulative_train = [m0_splits["train"]]
    cumulative_val = [m0_splits["val"]]

    # Historical validation negatives buffer for freezing operating threshold
    last_calibrated_th_01 = m0_calibrated_th_01

    step_results: List[Dict[str, Any]] = []

    # Record initial step 0
    step_results.append({
        "step": 0,
        "month": m0,
        "strategy": "initial_base",
        "current_month_perf": m0_baseline_perf,
        "month_1_perf": m0_baseline_perf,
        "backward_transfer_f1": 0.0
    })

    # Incremental steps
    for step_idx, m_cur in enumerate(valid_months[1:], start=1):
        cur_splits = month_data[m_cur]
        cumulative_train.append(cur_splits["train"])
        cumulative_val.append(cur_splits["val"])

        # Determine cutoff test set for this step: test cohort + any subsequent future months
        future_months = valid_months[step_idx+1:]
        step_future_domains = [cur_splits["test"]]
        for fm in future_months:
            step_future_domains.extend([month_data[fm]["train"], month_data[fm]["val"], month_data[fm]["test"]])
        step_test_set = np.concatenate(step_future_domains)

        all_tr = np.concatenate(cumulative_train)
        all_va = np.concatenate(cumulative_val)

        # Build cutoff-appropriate scaled graph for current step
        step_scaled_data, _ = apply_split_scaling(
            base=data,
            train_indices=all_tr,
            val_indices=all_va,
            test_indices=step_test_set,
            degree_mode="train_visible",
            mask_future_domains=True
        )

        # Operating point threshold for month m_cur MUST be calibrated strictly on historical validation negatives
        # available PRIOR to testing month m_cur (freeze threshold before evaluation)
        frozen_th_01 = last_calibrated_th_01

        # 1. Strategy: retrain_from_scratch
        model_scratch = build_fresh_model()
        model_scratch, scratch_thresh = train_step(
            model=model_scratch,
            data=step_scaled_data,
            train_indices=all_tr,
            val_indices=all_va,
            y_tensor=y_tensor,
            y_true_all=y_true_all,
            epochs=epochs_scratch
        )
        scratch_cur = evaluate_on_indices(
            model_scratch, step_scaled_data, cur_splits["test"], y_true_all,
            threshold=scratch_thresh,
            calibrated_threshold_01=frozen_th_01
        )
        scratch_m0 = evaluate_on_indices(
            model_scratch, step_scaled_data, m0_splits["test"], y_true_all,
            threshold=scratch_thresh,
            calibrated_threshold_01=m0_calibrated_th_01
        )
        bwt_scratch = round(scratch_m0["f1"] - m0_baseline_perf["f1"], 4)

        step_results.append({
            "step": step_idx,
            "month": m_cur,
            "strategy": "retrain_from_scratch",
            "current_month_perf": scratch_cur,
            "month_1_perf": scratch_m0,
            "backward_transfer_f1": bwt_scratch
        })

        # 2. Strategy: naive_finetune
        model_finetune, ft_thresh = train_step(
            model=model_finetune,
            data=step_scaled_data,
            train_indices=cur_splits["train"],
            val_indices=cur_splits["val"],
            y_tensor=y_tensor,
            y_true_all=y_true_all,
            epochs=epochs_finetune
        )
        ft_cur = evaluate_on_indices(
            model_finetune, step_scaled_data, cur_splits["test"], y_true_all,
            threshold=ft_thresh,
            calibrated_threshold_01=frozen_th_01
        )
        ft_m0 = evaluate_on_indices(
            model_finetune, step_scaled_data, m0_splits["test"], y_true_all,
            threshold=ft_thresh,
            calibrated_threshold_01=m0_calibrated_th_01
        )
        bwt_ft = round(ft_m0["f1"] - m0_baseline_perf["f1"], 4)

        step_results.append({
            "step": step_idx,
            "month": m_cur,
            "strategy": "naive_finetune",
            "current_month_perf": ft_cur,
            "month_1_perf": ft_m0,
            "backward_transfer_f1": bwt_ft
        })

        # 3. Strategy: replay
        sampled_replay = replay_buffer.get_sample()
        if len(sampled_replay) > 0:
            replay_tr = np.concatenate([cur_splits["train"], sampled_replay])
        else:
            replay_tr = cur_splits["train"]

        model_replay, rep_thresh = train_step(
            model=model_replay,
            data=step_scaled_data,
            train_indices=replay_tr,
            val_indices=cur_splits["val"],
            y_tensor=y_tensor,
            y_true_all=y_true_all,
            epochs=epochs_finetune
        )
        # Update reservoir with current month training data
        replay_buffer.add(cur_splits["train"])

        rep_cur = evaluate_on_indices(
            model_replay, step_scaled_data, cur_splits["test"], y_true_all,
            threshold=rep_thresh,
            calibrated_threshold_01=frozen_th_01
        )
        rep_m0 = evaluate_on_indices(
            model_replay, step_scaled_data, m0_splits["test"], y_true_all,
            threshold=rep_thresh,
            calibrated_threshold_01=m0_calibrated_th_01
        )
        bwt_rep = round(rep_m0["f1"] - m0_baseline_perf["f1"], 4)

        step_results.append({
            "step": step_idx,
            "month": m_cur,
            "strategy": "replay",
            "current_month_perf": rep_cur,
            "month_1_perf": rep_m0,
            "backward_transfer_f1": bwt_rep
        })

        # 4. Strategy: trafficstream_ewc_replay (TrafficStream-style EWC + Reservoir Replay)
        model_trafficstream, ts_thresh = train_step(
            model=model_trafficstream,
            data=step_scaled_data,
            train_indices=replay_tr,
            val_indices=cur_splits["val"],
            y_tensor=y_tensor,
            y_true_all=y_true_all,
            epochs=epochs_finetune,
            ewc_state=ts_ewc_state,
            ewc_lambda=100.0,
        )
        ts_ewc_state = compute_fisher_diagonal(model_trafficstream, step_scaled_data, replay_tr, y_tensor)
        ts_cur = evaluate_on_indices(
            model_trafficstream, step_scaled_data, cur_splits["test"], y_true_all,
            threshold=ts_thresh,
            calibrated_threshold_01=frozen_th_01
        )
        ts_m0 = evaluate_on_indices(
            model_trafficstream, step_scaled_data, m0_splits["test"], y_true_all,
            threshold=ts_thresh,
            calibrated_threshold_01=m0_calibrated_th_01
        )
        bwt_ts = round(ts_m0["f1"] - m0_baseline_perf["f1"], 4)
        ego_stats = incremental_ego_update_eval(model_trafficstream, step_scaled_data, cur_splits["test"], max_events=20)

        step_results.append({
            "step": step_idx,
            "month": m_cur,
            "strategy": "trafficstream_ewc_replay",
            "current_month_perf": ts_cur,
            "month_1_perf": ts_m0,
            "backward_transfer_f1": bwt_ts,
            "incremental_ego_update": ego_stats,
        })

        # Update calibrated threshold for next month
        last_calibrated_th_01 = calibrate_operating_threshold(
            model_scratch, step_scaled_data, cur_splits["val"], y_true_all, target_fpr=0.001
        )

    return {
        "status": "SUCCESS",
        "temporal_axis": resolved_axis,
        "evaluated_months": valid_months,
        "month_0": m0,
        "month_0_baseline": m0_baseline_perf,
        "replay_reservoir_capacity": replay_reservoir_size,
        "steps": step_results
    }
