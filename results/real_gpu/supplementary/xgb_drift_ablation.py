import sys
sys.path.insert(0, "/home/rohit/Malicious-HDG-self")
from pathlib import Path
import numpy as np, xgboost as xgb
from sklearn.metrics import roc_auc_score
from src.hdg.config import load_config, get_resolved_paths
from src.hdg.data.graph import load_aligned_graph_cohort
from src.hdg.data.splits import random_stratified_split
from src.hdg.data.features import get_domain_feature_names
from src.hdg.training import baselines as B

DATA_ROOT = Path("/data/rohit-Malicious-HDG/Malicious-HDG-self")
cfg = load_config(None)
paths = get_resolved_paths(cfg, is_fixture=False, is_smoke=False, root_dir=DATA_ROOT)
print("loading from:", paths.processed_dir, flush=True)
_, df, _ = load_aligned_graph_cohort(paths.processed_dir)
inc = cfg.get("parsing", {}).get("include_has_subdomain", False)

X_dom = B.extract_domain_features_vectorized(df, use_lexical=True, include_has_subdomain=inc)
names = get_domain_feature_names(use_lexical=True, include_has_subdomain=inc)
X_inf = B.extract_1hop_infra_features_for_tabular(df)
drift = ["mx_count", "ttl_a_log", "ttl_ns_log", "body_len", "body_entropy"]
print("dom cols:", X_dom.shape[1], "names:", len(names),
      "missing drift names:", [d for d in drift if d not in names], flush=True)
keep = [i for i, n in enumerate(names) if n not in drift]
y = df["label"].to_numpy().astype(int)

variants = {
    "A full (as in report)":    np.hstack([X_dom, X_inf]),
    "B minus 5 drift features": np.hstack([X_dom[:, keep], X_inf]),
    "C no 1-hop infra":         X_dom,
    "D no 1-hop, minus drift":  X_dom[:, keep],
}
x = cfg.get("baselines", {}).get("xgboost", {})
for seed in (42, 1337):
    sp = random_stratified_split(y, seed=seed)
    for name, X in variants.items():
        X = X.astype(np.float32)
        clf = xgb.XGBClassifier(n_estimators=int(x.get("n_estimators", 100)),
                                max_depth=int(x.get("max_depth", 6)),
                                learning_rate=float(x.get("learning_rate", 0.1)),
                                eval_metric="logloss", random_state=seed, n_jobs=32)
        clf.fit(X[sp.train_indices], y[sp.train_indices],
                eval_set=[(X[sp.val_indices], y[sp.val_indices])], verbose=False)
        auc = roc_auc_score(y[sp.test_indices], clf.predict_proba(X[sp.test_indices])[:, 1])
        print(f"seed {seed} | {name:26s} | test AUC {auc:.4f}", flush=True)
