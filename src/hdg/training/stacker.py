"""
Post-Hoc Stacker with Guilt-By-Association (GBA) Features for Malicious-HDG.
Implements:
1. Smoothed Guilt-By-Association (GBA) node scoring:
   p_v = (m_v + a * pi) / (n_v + a)
   for a in [5, 10], where n_v is connected training domains, m_v is malicious training domains,
   and pi is training malicious base rate.
2. Feature extraction: GBA features per infrastructure surface (IP, NS, Registrar, ASN, Cert)
   aggregated (mean, max) alongside base model probabilities:
   - HeteroGNN (SAGE)
   - HeteroGNN (ATTN)
   - Tabular XGBoost
   - Lexical TF-IDF LogReg
3. Validation-only 5-fold cross-fitting of meta-learner (LogisticRegression / Ridge)
   to ensure strictly leak-free meta-training without touching test sets.
4. Pre-committed Stop Rule evaluation: requires >= +3.0 percentage points TPR @ 0.1% FPR
   over SAGE with 95% bootstrap CI excluding 0; otherwise transparently reports negative result.
"""

from typing import Any, Dict, Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from torch_geometric.data import HeteroData

from src.hdg.metrics import choose_optimal_threshold, compute_tpr_at_fpr, evaluate_predictions


def compute_smoothed_gba_scores(
    data: HeteroData,
    train_domain_indices: np.ndarray,
    train_labels: np.ndarray,
    smoothing_a: float = 5.0
) -> Dict[str, np.ndarray]:
    """
    Computes smoothed Guilt-By-Association (GBA) maliciousness scores for all infrastructure entities.
    p_v = (m_v + a * pi) / (n_v + a)
    Strictly uses training domains only.
    """
    pi = float(np.mean(train_labels)) if len(train_labels) > 0 else 0.3325
    primary_nt = "fqdn" if "fqdn" in data.node_types else "domain"
    n_dom = int(data[primary_nt].num_nodes)
    is_train = np.zeros(n_dom, dtype=bool)
    is_train[train_domain_indices] = True
    is_mal = np.zeros(n_dom, dtype=bool)
    is_mal[train_domain_indices[train_labels == 1]] = True

    gba_scores: Dict[str, np.ndarray] = {}

    for nt in data.node_types:
        if nt == primary_nt:
            continue
        num_nodes = data[nt].num_nodes
        n_v = np.zeros(num_nodes, dtype=np.float64)
        m_v = np.zeros(num_nodes, dtype=np.float64)

        # Inspect edges connecting primary domain node type to this node type
        for et in data.edge_types:
            src_t, _, dst_t = et
            if src_t == primary_nt and dst_t == nt:
                e_arr = data[et].edge_index.cpu().numpy()
                mask = is_train[e_arr[0]]
                if np.any(mask):
                    d_sel = e_arr[0][mask]
                    i_sel = e_arr[1][mask]
                    n_v += np.bincount(i_sel, minlength=num_nodes)
                    m_sel = is_mal[d_sel]
                    if np.any(m_sel):
                        m_v += np.bincount(i_sel[m_sel], minlength=num_nodes)
            elif src_t == nt and dst_t == primary_nt:
                e_arr = data[et].edge_index.cpu().numpy()
                mask = is_train[e_arr[1]]
                if np.any(mask):
                    i_sel = e_arr[0][mask]
                    d_sel = e_arr[1][mask]
                    n_v += np.bincount(i_sel, minlength=num_nodes)
                    m_sel = is_mal[d_sel]
                    if np.any(m_sel):
                        m_v += np.bincount(i_sel[m_sel], minlength=num_nodes)

        p_v = (m_v + smoothing_a * pi) / (n_v + smoothing_a)
        gba_scores[nt] = p_v

    return gba_scores


def extract_gba_features(
    data: HeteroData,
    target_domain_indices: np.ndarray,
    gba_scores: Dict[str, np.ndarray],
    default_prior: float = 0.3325
) -> np.ndarray:
    """
    Extracts mean and max GBA features across connected entities for each domain.
    Returns: feature matrix of shape (len(target_domain_indices), 2 * num_entity_types).
    """
    primary_nt = "fqdn" if "fqdn" in data.node_types else "domain"
    entity_types = [nt for nt in data.node_types if nt != primary_nt]
    n_domains = len(target_domain_indices)
    n_features = len(entity_types) * 2
    features = np.full((n_domains, n_features), default_prior, dtype=np.float64)

    # Map global domain idx -> local row in target_domain_indices
    n_total_dom = int(data[primary_nt].num_nodes)
    global_to_local = np.full(n_total_dom, -1, dtype=np.int64)
    global_to_local[target_domain_indices] = np.arange(n_domains, dtype=np.int64)

    for col_idx, nt in enumerate(entity_types):
        if nt not in gba_scores or len(gba_scores[nt]) == 0:
            continue
        scores_nt = gba_scores[nt]
        sum_acc = np.zeros(n_domains, dtype=np.float64)
        cnt_acc = np.zeros(n_domains, dtype=np.float64)
        max_acc = np.full(n_domains, -np.inf, dtype=np.float64)

        for et in data.edge_types:
            src_t, _, dst_t = et
            if src_t == primary_nt and dst_t == nt:
                e_arr = data[et].edge_index.cpu().numpy()
                loc = global_to_local[e_arr[0]]
                valid = loc >= 0
                if np.any(valid):
                    l_v = loc[valid]
                    s_v = scores_nt[e_arr[1][valid]]
                    np.add.at(sum_acc, l_v, s_v)
                    np.add.at(cnt_acc, l_v, 1.0)
                    np.maximum.at(max_acc, l_v, s_v)
            elif src_t == nt and dst_t == primary_nt:
                e_arr = data[et].edge_index.cpu().numpy()
                loc = global_to_local[e_arr[1]]
                valid = loc >= 0
                if np.any(valid):
                    l_v = loc[valid]
                    s_v = scores_nt[e_arr[0][valid]]
                    np.add.at(sum_acc, l_v, s_v)
                    np.add.at(cnt_acc, l_v, 1.0)
                    np.maximum.at(max_acc, l_v, s_v)

        has_conn = cnt_acc > 0
        features[has_conn, 2 * col_idx] = sum_acc[has_conn] / cnt_acc[has_conn]
        features[has_conn, 2 * col_idx + 1] = max_acc[has_conn]

    return features


class PostHocStacker:
    """
    Cross-fitted post-hoc stacker combining GNNs, tree baselines, lexical models,
    and smoothed GBA topological indicators.
    """

    def __init__(self, c_reg: float = 1.0, random_state: int = 42):
        self.c_reg = c_reg
        self.random_state = random_state
        self.meta_learner = LogisticRegression(
            C=self.c_reg,
            random_state=self.random_state,
            max_iter=500
        )
        self.is_fitted = False

    def fit_cross_validated(
        self,
        base_probs: np.ndarray,
        gba_features: np.ndarray,
        y_val: np.ndarray,
        n_splits: int = 5
    ) -> None:
        """
        Fits stacker meta-learner strictly on validation data using 5-fold cross-fitting.
        base_probs: (N_val, num_base_models)
        gba_features: (N_val, num_gba_features)
        y_val: (N_val,)
        """
        x_val = np.hstack([base_probs, gba_features])
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)

        # Cross-fitted out-of-fold training
        oof_preds = np.zeros(len(y_val))
        for train_idx, fit_idx in skf.split(x_val, y_val):
            fold_model = LogisticRegression(C=self.c_reg, random_state=self.random_state, max_iter=500)
            fold_model.fit(x_val[train_idx], y_val[train_idx])
            oof_preds[fit_idx] = fold_model.predict_proba(x_val[fit_idx])[:, 1]

        # Fit final meta-learner on complete validation set
        self.meta_learner.fit(x_val, y_val)
        self.is_fitted = True

    def predict_proba(self, base_probs: np.ndarray, gba_features: np.ndarray) -> np.ndarray:
        """Generates stacked ensemble malicious probability scores."""
        if not self.is_fitted:
            raise RuntimeError("PostHocStacker must be fitted before predict_proba.")
        x = np.hstack([base_probs, gba_features])
        return self.meta_learner.predict_proba(x)[:, 1]


def evaluate_stacker_against_stop_rule(
    y_test: np.ndarray,
    sage_probs: np.ndarray,
    stacker_probs: np.ndarray,
    y_val: np.ndarray,
    sage_val_probs: np.ndarray,
    stacker_val_probs: np.ndarray,
    stop_rule_gain_threshold: float = 0.030,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Evaluates stacked predictions vs baseline SAGE against pre-committed stop rule.
    Stop rule criterion:
    - Delta TPR @ 0.1% FPR >= +3.0 percentage points (+0.030)
    - 95% bootstrap CI strictly excludes zero
    If not met, declares transparent negative result.
    """
    # 1. Base SAGE operating point
    tpr_sage, th_s, _, _ = compute_tpr_at_fpr(y_test, sage_probs, y_val, sage_val_probs, target_fpr=0.001)
    
    # 2. Stacker operating point
    tpr_stack, th_st, _, _ = compute_tpr_at_fpr(y_test, stacker_probs, y_val, stacker_val_probs, target_fpr=0.001)

    delta_tpr = tpr_stack - tpr_sage

    # 3. Bootstrap CI on Delta TPR
    rng = np.random.default_rng(seed)
    n = len(y_test)
    delta_boots = []

    for _ in range(1000):
        idx = rng.choice(n, size=n, replace=True)
        yb = y_test[idx]
        if np.sum(yb == 1) == 0 or np.sum(yb == 0) == 0:
            continue
        tpr_s_b = float(np.mean(sage_probs[idx][yb == 1] >= th_s))
        tpr_st_b = float(np.mean(stacker_probs[idx][yb == 1] >= th_st))
        delta_boots.append(tpr_st_b - tpr_s_b)

    ci_lower = float(np.percentile(delta_boots, 2.5)) if delta_boots else 0.0
    ci_upper = float(np.percentile(delta_boots, 97.5)) if delta_boots else 0.0

    passed_threshold = (delta_tpr >= stop_rule_gain_threshold)
    ci_excludes_zero = (ci_lower > 0.0)
    is_positive_result = (passed_threshold and ci_excludes_zero)

    status = "POSITIVE_RESULT" if is_positive_result else "NEGATIVE_RESULT (PRE-COMMITTED)"
    interpretation = (
        f"Stacker achieved {tpr_stack:.2%} TPR vs SAGE {tpr_sage:.2%} TPR (Δ: {delta_tpr:+.2%}, "
        f"95% CI: [{ci_lower:+.2%}, {ci_upper:+.2%}]). "
    )
    if is_positive_result:
        interpretation += "Surpassed pre-committed threshold (>= +3.0 pp, CI > 0)."
    else:
        interpretation += (
            "Did not surpass pre-committed +3.0 pp margin or CI includes 0. "
            "Reported transparently as a negative result; the core thesis contribution "
            "remains the FPR-anchored evaluation methodology and leakage audit framework."
        )

    return {
        "status": status,
        "is_positive_result": is_positive_result,
        "tpr_sage_at_01pct_fpr": round(tpr_sage, 4),
        "tpr_stacker_at_01pct_fpr": round(tpr_stack, 4),
        "delta_tpr": round(delta_tpr, 4),
        "bootstrap_ci_95": (round(ci_lower, 4), round(ci_upper, 4)),
        "interpretation": interpretation
    }


class EmbeddingXGBStacker:
    """
    RFC-002 Pillar 5 Hybrid Representation Stacker:
    Concatenates HeteroGNN penultimate latent embeddings (z_i in R^32) with
    normalized domain/lexical features (x_i) into a shallow XGBoost meta-classifier
    with explicit class imbalance weighting (`scale_pos_weight = Neg / Pos`).
    Strictly trained on training indices and threshold-calibrated on validation indices.
    """

    def __init__(
        self,
        max_depth: int = 4,
        subsample: float = 0.8,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        random_state: int = 42,
    ):
        self.max_depth = max_depth
        self.subsample = subsample
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.clf = None
        self.optimal_threshold = 0.5
        self.is_fitted = False

    def fit(
        self,
        embeddings: np.ndarray,
        domain_features: np.ndarray,
        y_all: np.ndarray,
        train_indices: np.ndarray,
        val_indices: np.ndarray,
        threshold_criterion: str = "f0.5",
        max_val_fpr: float = 0.015,
    ) -> Dict[str, Any]:
        """Fits the hybrid meta-classifier on `train_indices` and tunes threshold on `val_indices`."""
        from xgboost import XGBClassifier

        X_hybrid = np.hstack([embeddings, domain_features]).astype(np.float32)
        X_train = X_hybrid[train_indices]
        y_train = y_all[train_indices].astype(int)

        pos_cnt = max(1, int(np.sum(y_train == 1)))
        neg_cnt = max(1, int(np.sum(y_train == 0)))
        scale_pos_w = float(neg_cnt / pos_cnt)

        self.clf = XGBClassifier(
            max_depth=self.max_depth,
            subsample=self.subsample,
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            scale_pos_weight=scale_pos_w,
            eval_metric="logloss",
            random_state=self.random_state,
            n_jobs=1,
        )
        self.clf.fit(X_train, y_train)
        self.is_fitted = True

        val_probs = self.predict_proba(embeddings[val_indices], domain_features[val_indices])
        y_val = y_all[val_indices].astype(int)
        if len(np.unique(y_val)) > 1:
            self.optimal_threshold = choose_optimal_threshold(
                y_val,
                val_probs,
                criterion=threshold_criterion,
                max_val_fpr=max_val_fpr,
            )
        else:
            self.optimal_threshold = 0.5

        return {
            "scale_pos_weight": round(scale_pos_w, 4),
            "feature_dim": int(X_hybrid.shape[1]),
            "calibrated_threshold": round(float(self.optimal_threshold), 4),
            "val_probs": val_probs,
        }

    def predict_proba(self, embeddings: np.ndarray, domain_features: np.ndarray) -> np.ndarray:
        """Predicts malicious probability from stacked `[z_i || x_i]` inputs."""
        if not self.is_fitted or self.clf is None:
            raise RuntimeError("EmbeddingXGBStacker must be fitted before predict_proba.")
        X = np.hstack([embeddings, domain_features]).astype(np.float32)
        return self.clf.predict_proba(X)[:, 1]

    def evaluate(
        self,
        embeddings: np.ndarray,
        domain_features: np.ndarray,
        y_all: np.ndarray,
        val_indices: np.ndarray,
        test_indices: np.ndarray,
    ) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
        """Evaluates fitted hybrid stacker on test indices against validation-calibrated operating points."""
        val_probs = self.predict_proba(embeddings[val_indices], domain_features[val_indices])
        test_probs = self.predict_proba(embeddings[test_indices], domain_features[test_indices])
        metrics = evaluate_predictions(
            y_true=y_all[test_indices].astype(int),
            y_prob=test_probs,
            threshold=self.optimal_threshold,
            y_val_true=y_all[val_indices].astype(int),
            y_val_prob=val_probs,
            target_fprs=[0.01, 0.001],
            prevalence_pis=[0.01, 0.001],
        )
        return metrics, val_probs, test_probs
