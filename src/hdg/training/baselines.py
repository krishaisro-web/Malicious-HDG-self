"""
Baseline models evaluated on identical splits for Malicious-HDG:
1. Lexical: Char n-gram TF-IDF (2-5) + Logistic Regression on e2LD.
2. Tabular: XGBoost on tabular non-lexical features.
3. Tabular + Lexical: XGBoost on tabular + lexical features.
4. Single-Feature: Domain length and No-IP baselines.
5. Isolated Domain MLP: HeteroGNN with use_edges=False (isolates graph marginal value).
All hyperparameters and thresholds tuned strictly on validation splits.
"""

from typing import Any, Dict, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import xgboost as xgb

from src.hdg.models.hetero_gnn import HeteroGNN
from src.hdg.data.graph import extract_domain_features_vectorized
from src.hdg.data.features import (
    extract_1hop_infra_features_for_tabular,
    get_feature_indices,
)
from src.hdg.metrics import (
    compute_bootstrap_cis,
    choose_optimal_threshold,
    evaluate_predictions,
)
from src.hdg.data.splits import DataSplits
from src.hdg.training.train import train_eval_gnn


def run_tfidf_lexical_baseline(
    df: pd.DataFrame,
    splits: DataSplits,
    cfg: Dict[str, Any],
    seed: int = 42
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Char n-gram TF-IDF (2-5) + Logistic Regression on e2LD."""
    b_cfg = cfg.get("baselines", {}).get("tfidf", {})
    ngram_range = tuple(b_cfg.get("ngram_range", [2, 5]))
    min_df = int(b_cfg.get("min_df", 5))
    max_features = int(b_cfg.get("max_features", 10000))
    c_val = float(b_cfg.get("C", 1.0))

    train_df = df.iloc[splits.train_indices]
    val_df = df.iloc[splits.val_indices]
    test_df = df.iloc[splits.test_indices]

    train_col = "e2LD" if "e2LD" in train_df.columns else "domain"
    val_col = "e2LD" if "e2LD" in val_df.columns else "domain"
    test_col = "e2LD" if "e2LD" in test_df.columns else "domain"

    x_train_text = train_df[train_col].astype(str).tolist()
    x_val_text = val_df[val_col].astype(str).tolist()
    x_test_text = test_df[test_col].astype(str).tolist()

    y_train = train_df["label"].to_numpy()
    y_val = val_df["label"].to_numpy()
    y_test = test_df["label"].to_numpy()

    effective_min_df = min(min_df, max(1, len(x_train_text) // 2)) if len(x_train_text) < 10 else min_df
    vec = TfidfVectorizer(
        analyzer="char",
        ngram_range=ngram_range,
        min_df=effective_min_df,
        max_features=max_features
    )
    x_train_vec = vec.fit_transform(x_train_text)
    x_val_vec = vec.transform(x_val_text)
    x_test_vec = vec.transform(x_test_text)

    clf = LogisticRegression(C=c_val, max_iter=500, random_state=seed)
    clf.fit(x_train_vec, y_train)

    val_probs = clf.predict_proba(x_val_vec)[:, 1]
    test_probs = clf.predict_proba(x_test_vec)[:, 1]

    opt_th = choose_optimal_threshold(y_val, val_probs)
    test_eval = evaluate_predictions(
        y_true=y_test,
        y_prob=test_probs,
        threshold=opt_th,
        y_val_true=y_val,
        y_val_prob=val_probs
    )

    test_eval["bootstrap_ci"] = compute_bootstrap_cis(
        y_true=y_test,
        y_prob=test_probs,
        threshold=opt_th,
        seed=seed
    )

    return test_eval, y_test, test_probs


def run_xgboost_baseline(
    df: pd.DataFrame,
    splits: DataSplits,
    cfg: Dict[str, Any],
    use_lexical: bool = False,
    drop_tld: bool = False,
    drop_null_rates: bool = False,
    include_1hop_infra: Optional[bool] = None,
    seed: int = 42
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """XGBoost classifier on tabular features (with optional lexical stats and fair 1-hop infra attrs)."""
    xgb_cfg = cfg.get("baselines", {}).get("xgboost", {})
    n_estimators = int(xgb_cfg.get("n_estimators", 100))
    max_depth = int(xgb_cfg.get("max_depth", 6))
    lr = float(xgb_cfg.get("learning_rate", 0.1))

    p_cfg = cfg.get("parsing", {})
    include_sub = p_cfg.get("include_has_subdomain", False)

    X_all = extract_domain_features_vectorized(
        df,
        use_lexical=use_lexical,
        include_has_subdomain=include_sub
    )

    # Optional feature group ablation resolved dynamically via registry
    if drop_null_rates:
        miss_indices = get_feature_indices(
            "domain", group="missingness", include_has_subdomain=include_sub, dim=X_all.shape[1]
        )
        if miss_indices:
            X_all[:, miss_indices] = 0.0

    # Fair 1-hop flattened infrastructure alignment for xgboost_tabular_lexical (RFC-003 Section 2.4)
    if include_1hop_infra is None:
        include_1hop_infra = use_lexical
    if include_1hop_infra:
        X_infra_1hop = extract_1hop_infra_features_for_tabular(df)
        X_all = np.hstack([X_all, X_infra_1hop]).astype(np.float32)

    y_all = df["label"].to_numpy().astype(int)

    X_train, y_train = X_all[splits.train_indices], y_all[splits.train_indices]
    X_val, y_val = X_all[splits.val_indices], y_all[splits.val_indices]
    X_test, y_test = X_all[splits.test_indices], y_all[splits.test_indices]

    clf = xgb.XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=lr,
        eval_metric="logloss",
        random_state=seed,
        n_jobs=1
    )
    clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    val_probs = clf.predict_proba(X_val)[:, 1]
    test_probs = clf.predict_proba(X_test)[:, 1]

    opt_th = choose_optimal_threshold(y_val, val_probs)
    test_eval = evaluate_predictions(
        y_true=y_test,
        y_prob=test_probs,
        threshold=opt_th,
        y_val_true=y_val,
        y_val_prob=val_probs
    )

    test_eval["bootstrap_ci"] = compute_bootstrap_cis(
        y_true=y_test,
        y_prob=test_probs,
        threshold=opt_th,
        seed=seed
    )

    return test_eval, y_test, test_probs


def run_single_feature_baseline(
    df: pd.DataFrame,
    splits: DataSplits,
    feature_name: str = "length",
    seed: int = 42
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Single-feature baseline classifier (e.g. domain length or no_ip)."""
    if feature_name == "length":
        vals = np.array([len(str(d)) for d in df["domain"]], dtype=np.float32).reshape(-1, 1)
    elif feature_name == "no_ip":
        vals = df["no_ip"].fillna(False).astype(np.float32).to_numpy().reshape(-1, 1)
    elif feature_name in df.columns:
        vals = df[feature_name].fillna(0).astype(np.float32).to_numpy().reshape(-1, 1)
    else:
        raise ValueError(f"Unknown feature for single-feature baseline: {feature_name}")

    y_all = df["label"].to_numpy().astype(int)

    X_train, y_train = vals[splits.train_indices], y_all[splits.train_indices]
    X_val, y_val = vals[splits.val_indices], y_all[splits.val_indices]
    X_test, y_test = vals[splits.test_indices], y_all[splits.test_indices]

    clf = LogisticRegression(random_state=seed)
    clf.fit(X_train, y_train)

    val_probs = clf.predict_proba(X_val)[:, 1]
    test_probs = clf.predict_proba(X_test)[:, 1]

    opt_th = choose_optimal_threshold(y_val, val_probs)
    test_eval = evaluate_predictions(
        y_true=y_test,
        y_prob=test_probs,
        threshold=opt_th,
        y_val_true=y_val,
        y_val_prob=val_probs
    )

    test_eval["bootstrap_ci"] = compute_bootstrap_cis(
        y_true=y_test,
        y_prob=test_probs,
        threshold=opt_th,
        seed=seed
    )

    return test_eval, y_test, test_probs


def run_mlp_no_edges_baseline(
    scaled_data: Any,
    splits: DataSplits,
    df: pd.DataFrame,
    cfg: Dict[str, Any],
    epochs: int = 30,
    seed: int = 42,
    device: Any = None,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Isolated Domain MLP baseline (HeteroGNN with use_edges=False)."""
    in_channels = {nt: scaled_data[nt].x.shape[1] for nt in scaled_data.node_types}
    m_cfg = cfg.get("model", {})
    p_nt = "fqdn" if "fqdn" in scaled_data.node_types else "domain"
    has_cb = hasattr(scaled_data[p_nt], "char_bytes") and scaled_data[p_nt].char_bytes is not None
    model = HeteroGNN(
        metadata=scaled_data.metadata(),
        in_channels_dict=in_channels,
        hidden_dim=64,
        out_dim=32,
        num_layers=2,
        use_edges=False,
        use_char_cnn=bool(m_cfg.get("use_char_cnn", False) and has_cb),
        char_cnn_dim=int(m_cfg.get("char_cnn_dim", 16)),
    )

    test_eval, y_test, test_probs, _ = train_eval_gnn(
        model=model,
        data=scaled_data,
        splits=splits,
        df=df,
        epochs=epochs,
        seed=seed,
        device=device,
    )

    return test_eval, y_test, test_probs


def run_1d_cnn_dga_baseline(
    df: pd.DataFrame,
    splits: DataSplits,
    cfg: Dict[str, Any],
    epochs: int = 15,
    seed: int = 42,
    device: Any = None,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """
    Prior Work 1D-CNN DGA Detector Baseline (PPT Slide 7).
    Purely lexical character-level 1D CNN over TLD-stripped domain bodies (`[N, 64]`), zero graph edges.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from src.hdg.data.features import encode_domain_char_bytes
    from src.hdg.models.hetero_gnn import CharCNNBranch

    torch.manual_seed(seed)
    np.random.seed(seed)

    domains = df["domain"].astype(str).tolist()
    char_bytes = torch.as_tensor(encode_domain_char_bytes(domains, max_len=64))
    y_all = df["label"].to_numpy().astype(int)

    class _DGA1DCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cnn = CharCNNBranch(out_dim=32)
            self.head = nn.Linear(32, 2)

        def forward(self, cb: torch.Tensor) -> torch.Tensor:
            return self.head(self.cnn(cb))

    model = _DGA1DCNN()
    if device is not None:
        model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    tr_idx = torch.tensor(splits.train_indices, dtype=torch.long)
    va_idx = torch.tensor(splits.val_indices, dtype=torch.long)
    te_idx = torch.tensor(splits.test_indices, dtype=torch.long)

    best_auc = -1.0
    best_val_probs = None
    best_test_probs = None

    batch_sz = 4096
    for _ in range(max(1, epochs)):
        model.train()
        perm = tr_idx[torch.randperm(len(tr_idx))]
        for start in range(0, len(perm), batch_sz):
            b_idx = perm[start:start + batch_sz]
            b_cb = char_bytes[b_idx].to(device) if device is not None else char_bytes[b_idx]
            b_y = torch.tensor(y_all[b_idx.numpy()], dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(b_cb), b_y)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            v_chunks = []
            for start in range(0, len(va_idx), batch_sz):
                b_cb = char_bytes[va_idx[start:start + batch_sz]].to(device) if device is not None else char_bytes[va_idx[start:start + batch_sz]]
                v_chunks.append(F.softmax(model(b_cb), dim=-1)[:, 1].cpu().numpy())
            v_probs = np.concatenate(v_chunks)
            v_auc = evaluate_predictions(y_all[splits.val_indices], v_probs)["roc_auc"]
            if v_auc > best_auc:
                best_auc = v_auc
                best_val_probs = v_probs
                t_chunks = []
                for start in range(0, len(te_idx), batch_sz):
                    b_cb = char_bytes[te_idx[start:start + batch_sz]].to(device) if device is not None else char_bytes[te_idx[start:start + batch_sz]]
                    t_chunks.append(F.softmax(model(b_cb), dim=-1)[:, 1].cpu().numpy())
                best_test_probs = np.concatenate(t_chunks)

    y_val = y_all[splits.val_indices]
    y_test = y_all[splits.test_indices]
    opt_th = choose_optimal_threshold(y_val, best_val_probs)
    test_eval = evaluate_predictions(
        y_true=y_test,
        y_prob=best_test_probs,
        threshold=opt_th,
        y_val_true=y_val,
        y_val_prob=best_val_probs,
    )
    test_eval["bootstrap_ci"] = compute_bootstrap_cis(y_true=y_test, y_prob=best_test_probs, threshold=opt_th, seed=seed)
    return test_eval, y_test, best_test_probs


def run_gba_label_prop_baseline(
    scaled_data: Any,
    splits: DataSplits,
    df: pd.DataFrame,
    smoothing_a: float = 5.0,
    seed: int = 42,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """
    Classical Guilt-by-Association (GBA) / Label Propagation Graph Baseline
    (Manadhata et al. 2014, Khalil et al. 2016/2017).
    """
    from src.hdg.training.stacker import compute_smoothed_gba_scores, extract_gba_features

    y_all = df["label"].to_numpy().astype(int)
    y_train = y_all[splits.train_indices]
    y_val = y_all[splits.val_indices]
    y_test = y_all[splits.test_indices]
    pi = float(np.mean(y_train)) if len(y_train) > 0 else 0.11

    gba_scores = compute_smoothed_gba_scores(
        data=scaled_data,
        train_domain_indices=splits.train_indices,
        train_labels=y_train,
        smoothing_a=smoothing_a,
    )
    X_tr = extract_gba_features(scaled_data, splits.train_indices, gba_scores, default_prior=pi)
    X_va = extract_gba_features(scaled_data, splits.val_indices, gba_scores, default_prior=pi)
    X_te = extract_gba_features(scaled_data, splits.test_indices, gba_scores, default_prior=pi)

    clf = LogisticRegression(C=1.0, max_iter=500, random_state=seed)
    clf.fit(X_tr, y_train)
    val_probs = clf.predict_proba(X_va)[:, 1]
    test_probs = clf.predict_proba(X_te)[:, 1]

    opt_th = choose_optimal_threshold(y_val, val_probs)
    test_eval = evaluate_predictions(
        y_true=y_test,
        y_prob=test_probs,
        threshold=opt_th,
        y_val_true=y_val,
        y_val_prob=val_probs,
    )
    test_eval["bootstrap_ci"] = compute_bootstrap_cis(y_true=y_test, y_prob=test_probs, threshold=opt_th, seed=seed)
    return test_eval, y_test, test_probs


def run_svd_mf_baseline(
    scaled_data: Any,
    splits: DataSplits,
    df: pd.DataFrame,
    n_components: int = 32,
    seed: int = 42,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """
    Matrix Factorization Network Embedding Baseline (Qin 2024).
    TruncatedSVD over domain-infrastructure incidence matrix (fit strictly on train rows).
    """
    from scipy.sparse import csr_matrix
    from sklearn.decomposition import TruncatedSVD

    primary_nt = "fqdn" if "fqdn" in scaled_data.node_types else "domain"
    n_domains = int(scaled_data[primary_nt].num_nodes)
    rows, cols = [], []
    col_offset = 0
    for et in scaled_data.edge_types:
        src_t, _, dst_t = et
        if src_t == primary_nt and dst_t != primary_nt and not et[1].startswith("rev_"):
            e_arr = scaled_data[et].edge_index.cpu().numpy()
            if e_arr.shape[1] > 0:
                rows.append(e_arr[0])
                cols.append(e_arr[1] + col_offset)
            col_offset += int(scaled_data[dst_t].num_nodes)

    y_all = df["label"].to_numpy().astype(int)
    y_train, y_val, y_test = y_all[splits.train_indices], y_all[splits.val_indices], y_all[splits.test_indices]

    if not rows or col_offset == 0:
        X_emb = np.zeros((n_domains, 2), dtype=np.float32)
    else:
        r_all = np.concatenate(rows)
        c_all = np.concatenate(cols)
        mat = csr_matrix((np.ones(len(r_all), dtype=np.float32), (r_all, c_all)), shape=(n_domains, col_offset))
        k = max(2, min(n_components, col_offset - 1, len(splits.train_indices) - 1))
        svd = TruncatedSVD(n_components=k, random_state=seed)
        svd.fit(mat[splits.train_indices])
        X_emb = svd.transform(mat).astype(np.float32)

    clf = LogisticRegression(C=1.0, max_iter=500, random_state=seed)
    clf.fit(X_emb[splits.train_indices], y_train)
    val_probs = clf.predict_proba(X_emb[splits.val_indices])[:, 1]
    test_probs = clf.predict_proba(X_emb[splits.test_indices])[:, 1]

    opt_th = choose_optimal_threshold(y_val, val_probs)
    test_eval = evaluate_predictions(
        y_true=y_test,
        y_prob=test_probs,
        threshold=opt_th,
        y_val_true=y_val,
        y_val_prob=val_probs,
    )
    test_eval["bootstrap_ci"] = compute_bootstrap_cis(y_true=y_test, y_prob=test_probs, threshold=opt_th, seed=seed)
    return test_eval, y_test, test_probs


def run_mantis_bipartite_baseline(
    scaled_data: Any,
    splits: DataSplits,
    df: pd.DataFrame,
    cfg: Dict[str, Any],
    epochs: int = 30,
    seed: int = 42,
    device: Any = None,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """
    MANTIS-style Bipartite Domain-IP Graph Baseline (Deniz et al., IEEE S&P 2025).
    Retains only domain<->ip edges without Certs/NS/ASN, CharCNN, CompletenessGate, or GNNGuard.
    """
    from torch_geometric.data import HeteroData

    primary_nt = "fqdn" if "fqdn" in scaled_data.node_types else "domain"
    bip = HeteroData()
    bip[primary_nt].x = scaled_data[primary_nt].x
    bip[primary_nt].y = scaled_data[primary_nt].y
    if "ip" in scaled_data.node_types:
        bip["ip"].x = scaled_data["ip"].x
    for et in scaled_data.edge_types:
        if set((et[0], et[2])) == {primary_nt, "ip"}:
            bip[et].edge_index = scaled_data[et].edge_index

    in_channels = {nt: bip[nt].x.shape[1] for nt in bip.node_types}
    model = HeteroGNN(
        metadata=bip.metadata(),
        in_channels_dict=in_channels,
        hidden_dim=64,
        out_dim=32,
        num_layers=2,
        variant="sage",
        use_gated_agg=False,
        use_char_cnn=False,
        use_completeness_gate=False,
        use_raw_skip=False,
    )
    test_eval, y_test, test_probs, _ = train_eval_gnn(
        model=model,
        data=bip,
        splits=splits,
        df=df,
        epochs=epochs,
        lr=0.005,
        lr_grid=None,
        loss_type="ce",
        seed=seed,
        device=device,
    )
    return test_eval, y_test, test_probs


def run_hindom_metapath_baseline(
    scaled_data: Any,
    splits: DataSplits,
    df: pd.DataFrame,
    cfg: Dict[str, Any],
    epochs: int = 30,
    seed: int = 42,
    device: Any = None,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """
    HinDom / PDNS-Net Standard Heterogeneous Graph Baseline (Sun et al., RAID 2019).
    Uses standard HeteroConv(SAGEConv) without IIF sigmoid gating, CharCNN, CompletenessGate, or RawSkip.
    """
    in_channels = {nt: scaled_data[nt].x.shape[1] for nt in scaled_data.node_types}
    model = HeteroGNN(
        metadata=scaled_data.metadata(),
        in_channels_dict=in_channels,
        hidden_dim=64,
        out_dim=32,
        num_layers=2,
        variant="sage",
        use_gated_agg=False,
        use_char_cnn=False,
        use_completeness_gate=False,
        use_raw_skip=False,
    )
    test_eval, y_test, test_probs, _ = train_eval_gnn(
        model=model,
        data=scaled_data,
        splits=splits,
        df=df,
        epochs=epochs,
        lr=0.005,
        lr_grid=None,
        loss_type="ce",
        seed=seed,
        device=device,
    )
    return test_eval, y_test, test_probs
