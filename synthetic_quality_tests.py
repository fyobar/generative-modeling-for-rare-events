"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  SYNTHETIC DATA QUALITY TESTS                                              ║
║                                                                             ║
║  Test 1 — Real vs Synthetic Classification                                 ║
║    Binary task: Real minority (0) vs Synthetic minority (1)                ║
║    Good generator → classifiers struggle (accuracy ≈ 50%)                 ║
║    Bad  generator → classifiers easily distinguish (accuracy > 70%)        ║
║                                                                             ║
║  Test 2A — Train on Real → Test on Synthetic                               ║
║    Can a real-trained model recognise synthetic positives?                  ║
║                                                                             ║
║  Test 2B — Train on Synthetic → Test on Real                               ║
║    Can a synthetic-trained model recognise real positives?                  ║
║                                                                             ║
║  Classifiers: MiniRocket+Ridge, LogisticRegression, RandomForest, XGBoost  ║
║  Each experiment repeated N times with different seeds.                    ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import time, warnings, gc, os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import psutil

from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    confusion_matrix, roc_curve,
)
from sktime.transformations.panel.rocket import MiniRocket
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

QCFG = dict(
    n_runs        = 10,
    base_seed     = 42,
    # MiniRocket
    num_kernels   = 500,
    batch_size    = 50,
    # LogReg
    lr_C          = 10.0,
    lr_max_iter   = 1000,
    # RF
    rf_n_estimators   = 300,
    rf_max_depth      = 15,
    rf_min_samples_leaf = 5,
    # XGBoost
    xgb_n_estimators  = 200,
    xgb_max_depth     = 5,
    xgb_learning_rate = 0.05,
    xgb_subsample     = 0.8,
    xgb_colsample_bytree = 0.8,
    # I/O
    results_dir   = Path("augmentation_results/quality_tests"),
    n_jobs        = 1,
)
QCFG["results_dir"].mkdir(parents=True, exist_ok=True)

CLF_NAMES = ["MiniRocket", "LogisticRegression", "RandomForest", "XGBoost"]
CLF_COLORS = {
    "MiniRocket":         "#e63946",
    "LogisticRegression": "#457b9d",
    "RandomForest":       "#2d6a4f",
    "XGBoost":            "#f4a261",
}


# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────────────────────────────────────

def _ram_gb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / 1e9


def _temporal_feature_width(T: int, d: int) -> int:
    return 2 * T * d + 2 * d


def _rf_feature_width(T: int, d: int) -> int:
    return T * d + 8 * d


def _build_temporal_features(X: np.ndarray) -> np.ndarray:
    """(N,T,F) → (N, 2*T*F + 2*F)  [raw | diff | mean | std]"""
    N, T, d = X.shape
    w   = _temporal_feature_width(T, d)
    out = np.empty((N, w), dtype=np.float32)
    raw_end  = T * d
    diff_end = 2 * T * d
    mean_end = diff_end + d
    out[:, :raw_end]        = X.reshape(N, T * d)
    diff                    = np.diff(X, axis=1)
    out[:, raw_end:raw_end + d]  = 0
    out[:, raw_end + d:diff_end] = diff.reshape(N, (T - 1) * d)
    out[:, diff_end:mean_end]    = X.mean(axis=1)
    out[:, mean_end:]            = X.std(axis=1)
    return out


def _build_rf_features(X: np.ndarray) -> np.ndarray:
    """(N,T,F) → (N, T*F + 8*F)"""
    N, T, d  = X.shape
    flat_end = T * d
    w        = _rf_feature_width(T, d)
    out      = np.empty((N, w), dtype=np.float32)
    out[:, :flat_end] = X.reshape(N, T * d)
    col = flat_end
    for fn in [
        lambda a: a.mean(axis=1),
        lambda a: a.std(axis=1),
        lambda a: a.min(axis=1),
        lambda a: a.max(axis=1),
        lambda a: a[:, -1, :],
        lambda a: a[:, 0, :],
        lambda a: a.max(axis=1) - a.min(axis=1),
        lambda a: np.median(a, axis=1),
    ]:
        out[:, col:col + d] = fn(X)
        col += d
    return out


def _compute_quality_metrics(y_true, y_pred, y_score) -> dict:
    """Metrics for balanced binary classification (Real vs Synthetic)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    try:    roc = roc_auc_score(y_true, y_score)
    except: roc = float("nan")
    try:    pr  = average_precision_score(y_true, y_score)
    except: pr  = float("nan")
    return dict(
        accuracy         = accuracy_score(y_true, y_pred),
        balanced_accuracy= balanced_accuracy_score(y_true, y_pred),
        precision        = precision_score(y_true, y_pred, zero_division=0),
        recall           = recall_score(y_true, y_pred, zero_division=0),
        f1               = f1_score(y_true, y_pred, zero_division=0),
        roc_auc          = roc,
        pr_auc           = pr,
    )


def _compute_downstream_metrics(y_true, y_pred, y_score) -> dict:
    """Metrics for cross-domain test (imbalanced minority detection)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    try:    roc = roc_auc_score(y_true, y_score)
    except: roc = float("nan")
    try:    pr  = average_precision_score(y_true, y_score)
    except: pr  = float("nan")
    return dict(
        precision = precision_score(y_true, y_pred, zero_division=0),
        recall    = recall_score(y_true, y_pred, zero_division=0),
        f1        = f1_score(y_true, y_pred, zero_division=0),
        roc_auc   = roc,
        pr_auc    = pr,
        fpr       = fp / (fp + tn + 1e-12),
        tnr       = tn / (tn + fp + 1e-12),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Classifier runner  (one function, no class — data fits in RAM easily here)
# ─────────────────────────────────────────────────────────────────────────────

def _run_classifier(
    clf_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int,
    cfg: dict,
    balanced: bool = True,       # True → equal classes, threshold=0.5
                                 # False → imbalanced, use adaptive threshold
) -> dict:
    """
    Train clf_name on (X_train, y_train) and evaluate on (X_test, y_test).
    All arrays are (N, T, F).
    Returns dict of metrics + y_score for ROC plotting.
    """
    N_tr, T, F = X_train.shape
    N_te       = len(X_test)
    n_pos      = int(y_train.sum())
    n_neg      = N_tr - n_pos

    # ── MiniRocket ────────────────────────────────────────────────────────────
    if clf_name == "MiniRocket":
        bs = cfg["batch_size"]
        nk = cfg["num_kernels"]

        # Transpose (N,T,F) → (N,F,T) for sktime
        X_tr_t = X_train.transpose(0, 2, 1).astype(np.float32)
        X_te_t = X_test.transpose(0, 2, 1).astype(np.float32)

        mr = MiniRocket(num_kernels=nk, random_state=seed)
        mr.fit(X_tr_t)

        # Preallocate feature matrices
        feat_w      = mr.transform(X_tr_t[:1]).shape[1]
        X_tr_feats  = np.empty((N_tr, feat_w), dtype=np.float32)
        X_te_feats  = np.empty((N_te, feat_w), dtype=np.float32)

        idx = 0
        for i in range(0, N_tr, bs):
            e = min(i + bs, N_tr)
            chunk = mr.transform(X_tr_t[i:e]).astype(np.float32)
            X_tr_feats[idx:idx + len(chunk)] = chunk
            idx += len(chunk)

        idx = 0
        for i in range(0, N_te, bs):
            e = min(i + bs, N_te)
            chunk = mr.transform(X_te_t[i:e]).astype(np.float32)
            X_te_feats[idx:idx + len(chunk)] = chunk
            idx += len(chunk)

        sw  = compute_sample_weight('balanced', y=y_train)
        clf = RidgeClassifier(alpha=1.0, class_weight='balanced', random_state=seed)
        clf.fit(X_tr_feats, y_train, sample_weight=sw)

        y_score = clf.decision_function(X_te_feats)
        # Normalise decision scores to [0,1] range for ROC comparability
        y_score = (y_score - y_score.min()) / (np.ptp(y_score) + 1e-12)
        y_pred  = clf.predict(X_te_feats)

        del mr, clf, X_tr_t, X_te_t, X_tr_feats, X_te_feats
        gc.collect()

    # ── LogisticRegression ────────────────────────────────────────────────────
    elif clf_name == "LogisticRegression":
        X_tr_f = _build_temporal_features(X_train)
        mean   = X_tr_f.mean(axis=0)
        std    = X_tr_f.std(axis=0) + 1e-8
        X_tr_f = (X_tr_f - mean) / std

        X_te_f = _build_temporal_features(X_test)
        X_te_f = (X_te_f - mean) / std

        clf = LogisticRegression(
            C=cfg["lr_C"], max_iter=cfg["lr_max_iter"],
            class_weight="balanced", solver="lbfgs",
            penalty="l2", random_state=seed,
        )
        clf.fit(X_tr_f, y_train)

        y_score = clf.predict_proba(X_te_f)[:, 1]
        threshold = 0.5 if balanced else max(n_pos / N_tr, 0.05)
        y_pred    = (y_score >= threshold).astype(int)

        del clf, X_tr_f, X_te_f
        gc.collect()

    # ── RandomForest ──────────────────────────────────────────────────────────
    elif clf_name == "RandomForest":
        X_tr_f = _build_rf_features(X_train)
        X_te_f = _build_rf_features(X_test)

        clf = RandomForestClassifier(
            n_estimators=cfg["rf_n_estimators"],
            max_depth=cfg["rf_max_depth"],
            min_samples_leaf=cfg["rf_min_samples_leaf"],
            class_weight="balanced_subsample",
            max_features="sqrt",
            min_samples_split=10,
            bootstrap=True,
            n_jobs=cfg["n_jobs"],
            random_state=seed,
        )
        clf.fit(X_tr_f, y_train)

        y_score   = clf.predict_proba(X_te_f)[:, 1]
        threshold = 0.5 if balanced else max(n_pos / N_tr, 0.05)
        y_pred    = (y_score >= threshold).astype(int)

        del clf, X_tr_f, X_te_f
        gc.collect()

    # ── XGBoost ───────────────────────────────────────────────────────────────
    elif clf_name == "XGBoost":
        X_tr_f = X_train.reshape(N_tr, -1).astype(np.float32)
        X_te_f = X_test.reshape(N_te, -1).astype(np.float32)

        # For balanced task scale_pos_weight=1; for imbalanced use ratio
        spw = 1.0 if balanced else (n_neg / max(n_pos, 1))

        clf = XGBClassifier(
            n_estimators     = cfg["xgb_n_estimators"],
            max_depth        = cfg["xgb_max_depth"],
            learning_rate    = cfg["xgb_learning_rate"],
            subsample        = cfg["xgb_subsample"],
            colsample_bytree = cfg["xgb_colsample_bytree"],
            scale_pos_weight = spw,
            random_state     = seed,
            eval_metric      = "logloss",
            use_label_encoder= False,
            nthread          = cfg["n_jobs"],
            verbosity        = 0,
        )
        clf.fit(X_tr_f, y_train.astype(np.int32))

        y_score   = clf.predict_proba(X_te_f)[:, 1]
        threshold = 0.5 if balanced else max(n_pos / N_tr, 0.05)
        y_pred    = (y_score >= threshold).astype(int)

        del clf, X_tr_f, X_te_f
        gc.collect()

    else:
        raise ValueError(f"Unknown classifier: {clf_name}")

    return y_pred, y_score


# ─────────────────────────────────────────────────────────────────────────────
# TEST 1 — Real vs Synthetic Classification
# ─────────────────────────────────────────────────────────────────────────────

def test1_real_vs_synthetic(
    X_real_minority: np.ndarray,   # (N, T, F) — real positive class samples
    X_synthetic: np.ndarray,       # (N_synth, T, F) — synthetic positive class samples
    cfg: dict = QCFG,
) -> pd.DataFrame:
    """
    Binary classification: Real minority (label=0) vs Synthetic minority (label=1).
    Balanced task → classifiers use threshold=0.5.
    Lower discriminability = better synthetic data.
    """
    print("\n" + "=" * 80)
    print("TEST 1 — REAL vs SYNTHETIC CLASSIFICATION")
    print("=" * 80)
    print(f"  Real minority:      {len(X_real_minority)} samples")
    print(f"  Synthetic pool:     {len(X_synthetic)} samples")
    print(f"  Runs per clf:       {cfg['n_runs']}")

    n_real   = len(X_real_minority)
    records  = []
    roc_data = {clf: [] for clf in CLF_NAMES}

    n_total_fits = cfg["n_runs"] * len(CLF_NAMES)
    fit_counter  = 0
    t_start      = time.time()

    print(f"  Total fits:         {n_total_fits}  ({cfg['n_runs']} runs × {len(CLF_NAMES)} classifiers)")
    print(f"  Initial RAM:        {_ram_gb():.2f} GB")

    for run_idx in range(cfg["n_runs"]):
        seed = cfg["base_seed"] + run_idx * 97
        rng  = np.random.default_rng(seed)

        # Sample equal number of synthetic samples
        syn_idx = rng.choice(len(X_synthetic), size=n_real, replace=(len(X_synthetic) < n_real))
        X_syn   = X_synthetic[syn_idx]

        # Build balanced dataset
        X_all = np.concatenate([X_real_minority, X_syn], axis=0).astype(np.float32)
        y_all = np.array([0] * n_real + [1] * n_real, dtype=np.int8)

        # Shuffle
        shuf  = rng.permutation(len(X_all))
        X_all = X_all[shuf]
        y_all = y_all[shuf]

        # 70/30 stratified split
        n_total    = len(X_all)
        n_train    = int(n_total * 0.7)
        # Simple split (already shuffled)
        X_tr, X_te = X_all[:n_train], X_all[n_train:]
        y_tr, y_te = y_all[:n_train], y_all[n_train:]

        print(f"\n  {'─'*76}")
        print(f"  RUN {run_idx+1}/{cfg['n_runs']}  seed={seed} | "
              f"train={len(X_tr)}, test={len(X_te)} | RAM={_ram_gb():.2f}GB")
        print(f"  {'─'*76}")

        for clf_name in CLF_NAMES:
            t0 = time.time()
            print(f"    [{clf_name}] … ", end="", flush=True)
            y_pred, y_score = _run_classifier(
                clf_name, X_tr, y_tr, X_te, y_te,
                seed=seed, cfg=cfg, balanced=True
            )
            mets = _compute_quality_metrics(y_te, y_pred, y_score)

            # Store ROC curve data
            try:
                fpr_arr, tpr_arr, _ = roc_curve(y_te, y_score)
                roc_data[clf_name].append((fpr_arr, tpr_arr, mets["roc_auc"]))
            except Exception:
                pass

            records.append(dict(
                run=run_idx, seed=seed, classifier=clf_name, **mets
            ))

            fit_counter += 1
            elapsed = time.time() - t_start
            eta     = (elapsed / fit_counter) * (n_total_fits - fit_counter)
            pct     = 100 * fit_counter / n_total_fits
            bar     = "█" * int(pct / 2) + "░" * (50 - int(pct / 2))
            print(
                f"acc={mets['accuracy']:.3f}  bal_acc={mets['balanced_accuracy']:.3f}  "
                f"f1={mets['f1']:.3f}  roc_auc={mets['roc_auc']:.3f}  "
                f"[{time.time()-t0:.1f}s]  RAM={_ram_gb():.2f}GB"
            )
            print(f"    ▶ [{bar}] {fit_counter}/{n_total_fits} ({pct:.1f}%) | "
                  f"Elapsed {elapsed:.0f}s | ETA {eta:.0f}s")

    df = pd.DataFrame(records)
    df.to_csv(cfg["results_dir"] / "test1_real_vs_synthetic.csv", index=False)

    _print_summary(df, test_name="Test 1 — Real vs Synthetic",
                   metrics=["accuracy", "balanced_accuracy", "f1", "roc_auc"],
                   note="Lower = better (harder to distinguish = more realistic)")

    # Bootstrap CI
    df_ci1 = bootstrap_ci_test1(df, save_dir=cfg["results_dir"])
    _plot_bootstrap_ci(
        df_ci1,
        metrics=["accuracy", "balanced_accuracy", "f1", "roc_auc", "pr_auc"],
        title="Test 1 — Bootstrap CI per Classifier\n(values near 0.5 = good generator)",
        ref_line=0.5,
        save_path=cfg["results_dir"] / "test1_bootstrap_ci.png",
    )

    _plot_test1(df, roc_data, cfg)

    print(f"\n  ✓ Test 1 complete in {time.time()-t_start:.1f}s")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# TEST 2 — Cross-Domain Generalization
# ─────────────────────────────────────────────────────────────────────────────

def test2_cross_domain(
    X_tr: np.ndarray,              # full training set (N, T, F)
    y_tr: np.ndarray,              # training labels (N,)
    X_te: np.ndarray,              # held-out test set (N_te, T, F)
    y_te: np.ndarray,              # test labels (N_te,)
    X_synthetic: np.ndarray,       # synthetic minority pool (N_synth, T, F)
    cfg: dict = QCFG,
) -> tuple:
    """
    Experiment A: Train on Real → Test on Synthetic
    Experiment B: Train on Synthetic → Test on Real
    Higher = better. Good generator → both directions perform well.
    """
    print("\n" + "=" * 80)
    print("TEST 2 — CROSS-DOMAIN GENERALIZATION")
    print("=" * 80)

    X_real_min = X_tr[y_tr == 1].astype(np.float32)
    X_real_maj = X_tr[y_tr == 0].astype(np.float32)
    X_te       = X_te.astype(np.float32)
    n_minority  = len(X_real_min)
    n_majority  = len(X_real_maj)

    print(f"  Real minority (train):  {n_minority}")
    print(f"  Real majority (train):  {n_majority}")
    print(f"  Synthetic pool:         {len(X_synthetic)}")
    print(f"  Test set:               {len(X_te)} (pos={y_te.sum()})")

    records_a, records_b = [], []
    roc_data_a = {clf: [] for clf in CLF_NAMES}
    roc_data_b = {clf: [] for clf in CLF_NAMES}

    # 2 experiments (A+B) × n_runs × n_classifiers
    n_total_fits = cfg["n_runs"] * len(CLF_NAMES) * 2
    fit_counter  = 0
    t_start      = time.time()

    print(f"  Total fits:         {n_total_fits}  "
          f"({cfg['n_runs']} runs × {len(CLF_NAMES)} classifiers × 2 experiments)")
    print(f"  Initial RAM:        {_ram_gb():.2f} GB")

    for run_idx in range(cfg["n_runs"]):
        seed = cfg["base_seed"] + run_idx * 97
        rng  = np.random.default_rng(seed)

        # Draw synthetic minority of same size as real minority
        syn_idx = rng.choice(len(X_synthetic), size=n_minority,
                             replace=(len(X_synthetic) < n_minority))
        X_syn_min = X_synthetic[syn_idx].astype(np.float32)

        print(f"\n  {'─'*76}")
        print(f"  RUN {run_idx+1}/{cfg['n_runs']}  seed={seed} | RAM={_ram_gb():.2f}GB")
        print(f"  {'─'*76}")

        # ── Experiment A: Train Real → Test on Synthetic positives ────────────
        print("  [A] Train=Real → Test=Synthetic")

        # Train: full real training set (imbalanced, natural)
        X_tr_A = np.concatenate([X_real_maj, X_real_min], axis=0)
        y_tr_A = np.array([0]*n_majority + [1]*n_minority, dtype=np.int8)
        shuf   = rng.permutation(len(X_tr_A))
        X_tr_A, y_tr_A = X_tr_A[shuf], y_tr_A[shuf]

        # Test: synthetic positives + real negatives from held-out test set
        X_te_maj = X_te[y_te == 0]
        X_te_A   = np.concatenate([X_te_maj, X_syn_min], axis=0)
        y_te_A   = np.array([0]*len(X_te_maj) + [1]*n_minority, dtype=np.int8)
        shuf_te  = rng.permutation(len(X_te_A))
        X_te_A, y_te_A = X_te_A[shuf_te], y_te_A[shuf_te]

        for clf_name in CLF_NAMES:
            t0 = time.time()
            print(f"    [{clf_name}] … ", end="", flush=True)
            y_pred, y_score = _run_classifier(
                clf_name, X_tr_A, y_tr_A, X_te_A, y_te_A,
                seed=seed, cfg=cfg, balanced=False
            )
            mets = _compute_downstream_metrics(y_te_A, y_pred, y_score)
            try:
                fpr_arr, tpr_arr, _ = roc_curve(y_te_A, y_score)
                roc_data_a[clf_name].append((fpr_arr, tpr_arr, mets["roc_auc"]))
            except Exception:
                pass
            records_a.append(dict(
                run=run_idx, seed=seed, classifier=clf_name,
                experiment="A_real_train_synth_test", **mets
            ))
            fit_counter += 1
            elapsed = time.time() - t_start
            eta     = (elapsed / fit_counter) * (n_total_fits - fit_counter)
            pct     = 100 * fit_counter / n_total_fits
            bar     = "█" * int(pct / 2) + "░" * (50 - int(pct / 2))
            print(
                f"f1={mets['f1']:.3f}  recall={mets['recall']:.3f}  "
                f"prec={mets['precision']:.3f}  roc={mets['roc_auc']:.3f}  "
                f"[{time.time()-t0:.1f}s]  RAM={_ram_gb():.2f}GB"
            )
            print(f"    ▶ [{bar}] {fit_counter}/{n_total_fits} ({pct:.1f}%) | "
                  f"Elapsed {elapsed:.0f}s | ETA {eta:.0f}s")

        # ── Experiment B: Train Synthetic → Test on Real ───────────────────────
        print("  [B] Train=Synthetic → Test=Real")

        # Train: synthetic positives + real negatives
        X_tr_B = np.concatenate([X_real_maj, X_syn_min], axis=0)
        y_tr_B = np.array([0]*n_majority + [1]*n_minority, dtype=np.int8)
        shuf   = rng.permutation(len(X_tr_B))
        X_tr_B, y_tr_B = X_tr_B[shuf], y_tr_B[shuf]

        # Test: real held-out test set (natural distribution)
        for clf_name in CLF_NAMES:
            t0 = time.time()
            print(f"    [{clf_name}] … ", end="", flush=True)
            y_pred, y_score = _run_classifier(
                clf_name, X_tr_B, y_tr_B, X_te, y_te.astype(np.int8),
                seed=seed, cfg=cfg, balanced=False
            )
            mets = _compute_downstream_metrics(y_te, y_pred, y_score)
            try:
                fpr_arr, tpr_arr, _ = roc_curve(y_te, y_score)
                roc_data_b[clf_name].append((fpr_arr, tpr_arr, mets["roc_auc"]))
            except Exception:
                pass
            records_b.append(dict(
                run=run_idx, seed=seed, classifier=clf_name,
                experiment="B_synth_train_real_test", **mets
            ))
            fit_counter += 1
            elapsed = time.time() - t_start
            eta     = (elapsed / fit_counter) * (n_total_fits - fit_counter)
            pct     = 100 * fit_counter / n_total_fits
            bar     = "█" * int(pct / 2) + "░" * (50 - int(pct / 2))
            print(
                f"f1={mets['f1']:.3f}  recall={mets['recall']:.3f}  "
                f"prec={mets['precision']:.3f}  roc={mets['roc_auc']:.3f}  "
                f"[{time.time()-t0:.1f}s]  RAM={_ram_gb():.2f}GB"
            )
            print(f"    ▶ [{bar}] {fit_counter}/{n_total_fits} ({pct:.1f}%) | "
                  f"Elapsed {elapsed:.0f}s | ETA {eta:.0f}s")

    df_a = pd.DataFrame(records_a)
    df_b = pd.DataFrame(records_b)
    df_a.to_csv(cfg["results_dir"] / "test2a_real_train_synth_test.csv", index=False)
    df_b.to_csv(cfg["results_dir"] / "test2b_synth_train_real_test.csv", index=False)

    _print_summary(df_a, "Test 2A — Train Real → Test Synthetic",
                   metrics=["f1", "recall", "precision", "roc_auc", "pr_auc"],
                   note="Higher = better")
    _print_summary(df_b, "Test 2B — Train Synthetic → Test Real",
                   metrics=["f1", "recall", "precision", "roc_auc", "pr_auc"],
                   note="Higher = better")

    # Bootstrap CI
    df_ci2, df_diff2 = bootstrap_ci_test2(df_a, df_b, save_dir=cfg["results_dir"])

    _plot_bootstrap_ci(
        df_ci2[df_ci2["experiment"].str.startswith("A")],
        metrics=["f1", "recall", "precision", "roc_auc", "pr_auc"],
        title="Test 2A — Bootstrap CI  (Train Real → Test Synthetic)",
        save_path=cfg["results_dir"] / "test2a_bootstrap_ci.png",
    )
    _plot_bootstrap_ci(
        df_ci2[df_ci2["experiment"].str.startswith("B")],
        metrics=["f1", "recall", "precision", "roc_auc", "pr_auc"],
        title="Test 2B — Bootstrap CI  (Train Synthetic → Test Real)",
        save_path=cfg["results_dir"] / "test2b_bootstrap_ci.png",
    )
    _plot_bootstrap_diff(
        df_diff2,
        metrics=["f1", "recall", "precision", "roc_auc", "pr_auc"],
        title="Test 2 — Bootstrap Δ(A − B)\n★ = significant  |  red = A better  |  green = B better",
        save_path=cfg["results_dir"] / "test2_bootstrap_diff.png",
    )

    _plot_test2(df_a, df_b, roc_data_a, roc_data_b, cfg)

    print(f"\n  ✓ Test 2 complete in {time.time()-t_start:.1f}s")
    return df_a, df_b


# ─────────────────────────────────────────────────────────────────────────────
# Console summary
# ─────────────────────────────────────────────────────────────────────────────

def _print_summary(df: pd.DataFrame, test_name: str, metrics: list, note: str = ""):
    print(f"\n{'─'*80}")
    print(f"SUMMARY: {test_name}")
    if note:
        print(f"  ({note})")
    print(f"{'─'*80}")
    agg = df.groupby("classifier")[metrics].agg(["mean", "std"])
    for clf in CLF_NAMES:
        if clf not in agg.index:
            continue
        row = agg.loc[clf]
        parts = "  ".join(
            f"{m}={row[(m,'mean')]:.3f}±{row[(m,'std')]:.3f}"
            for m in metrics
        )
        print(f"  {clf:<22} {parts}")


# ─────────────────────────────────────────────────────────────────────────────
# Bootstrap CI
# ─────────────────────────────────────────────────────────────────────────────

N_BOOTSTRAP = 10_000
CI_LEVEL    = 0.95


def _bootstrap_ci(samples: np.ndarray, n_boot: int, ci: float,
                  rng: np.random.Generator) -> tuple:
    """Bootstrap mean with percentile CI. Returns (mean, lower, upper)."""
    boot = np.array([
        rng.choice(samples, size=len(samples), replace=True).mean()
        for _ in range(n_boot)
    ])
    alpha = (1 - ci) / 2
    return samples.mean(), np.quantile(boot, alpha), np.quantile(boot, 1 - alpha)


def _bootstrap_diff(a: np.ndarray, b: np.ndarray, n_boot: int, ci: float,
                    rng: np.random.Generator) -> tuple:
    """
    Bootstrap CI for diff of means: mean(a) - mean(b).
    Returns (obs_diff, lo, hi, p_value).
    p_value is two-sided: proportion of bootstrap diffs on opposite side of 0.
    """
    boot = np.array([
        rng.choice(a, size=len(a), replace=True).mean() -
        rng.choice(b, size=len(b), replace=True).mean()
        for _ in range(n_boot)
    ])
    alpha    = (1 - ci) / 2
    obs_diff = a.mean() - b.mean()
    p_value  = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
    return obs_diff, np.quantile(boot, alpha), np.quantile(boot, 1 - alpha), p_value


def bootstrap_ci_test1(df: pd.DataFrame,
                       n_boot: int = N_BOOTSTRAP,
                       ci: float   = CI_LEVEL,
                       save_dir: Path = None) -> pd.DataFrame:
    """
    Bootstrap CI for Test 1 (Real vs Synthetic).
    Reports per-classifier CI for each quality metric.
    Lower balanced_accuracy / roc_auc ≈ 0.5 means better generator.
    """
    metrics = ["accuracy", "balanced_accuracy", "f1", "roc_auc", "pr_auc"]
    rng     = np.random.default_rng(42)
    records = []

    print(f"\n{'─'*80}")
    print(f"BOOTSTRAP CI — Test 1 ({ci*100:.0f}%, {n_boot:,} resamples)")
    print(f"  (values near 0.5 for accuracy/roc_auc = good generator)")
    print(f"{'─'*80}")

    header = f"  {'Classifier':<22}" + "".join(f"  {m.upper()[:8]:>22}" for m in metrics)
    print(header)
    print(f"  {'─'*22}" + "─" * (24 * len(metrics)))

    for clf in CLF_NAMES:
        sub  = df[df["classifier"] == clf]
        row  = {"classifier": clf}
        cols = []
        for metric in metrics:
            vals = sub[metric].dropna().values
            if len(vals) == 0:
                cols.append("     N/A     ")
                continue
            mean, lo, hi = _bootstrap_ci(vals, n_boot, ci, rng)
            row[f"{metric}_mean"] = mean
            row[f"{metric}_lo"]   = lo
            row[f"{metric}_hi"]   = hi
            cols.append(f"{mean:.3f} [{lo:.3f},{hi:.3f}]")
        records.append(row)
        print(f"  {clf:<22}" + "".join(f"  {c:>22}" for c in cols))

    df_ci = pd.DataFrame(records)
    if save_dir is not None:
        df_ci.to_csv(Path(save_dir) / "test1_bootstrap_ci.csv", index=False)
        print(f"\n  ✓ Saved test1_bootstrap_ci.csv")

    return df_ci


def bootstrap_ci_test2(df_a: pd.DataFrame,
                       df_b: pd.DataFrame,
                       n_boot: int = N_BOOTSTRAP,
                       ci: float   = CI_LEVEL,
                       save_dir: Path = None) -> pd.DataFrame:
    """
    Bootstrap CI for Test 2 (Cross-Domain Generalization).
    Reports per-classifier CI for A and B separately, plus A-B diff with p-value.
    """
    metrics = ["f1", "recall", "precision", "roc_auc", "pr_auc"]
    rng     = np.random.default_rng(42)
    records = []

    for exp_label, df, note in [
        ("A — Train Real → Test Synth",  df_a, "higher = better"),
        ("B — Train Synth → Test Real",  df_b, "higher = better"),
    ]:
        print(f"\n{'─'*80}")
        print(f"BOOTSTRAP CI — Test 2 {exp_label}  ({note})")
        print(f"  {ci*100:.0f}% CI,  {n_boot:,} resamples")
        print(f"{'─'*80}")
        header = f"  {'Classifier':<22}" + "".join(f"  {m.upper()[:9]:>24}" for m in metrics)
        print(header)
        print(f"  {'─'*22}" + "─" * (26 * len(metrics)))

        for clf in CLF_NAMES:
            sub  = df[df["classifier"] == clf]
            row  = {"experiment": exp_label, "classifier": clf}
            cols = []
            for metric in metrics:
                vals = sub[metric].dropna().values
                if len(vals) == 0:
                    cols.append("      N/A      ")
                    continue
                mean, lo, hi = _bootstrap_ci(vals, n_boot, ci, rng)
                row[f"{metric}_mean"] = mean
                row[f"{metric}_lo"]   = lo
                row[f"{metric}_hi"]   = hi
                cols.append(f"{mean:.3f} [{lo:.3f},{hi:.3f}]")
            records.append(row)
            print(f"  {clf:<22}" + "".join(f"  {c:>24}" for c in cols))

    # A vs B diff per classifier per metric
    print(f"\n{'─'*80}")
    print(f"BOOTSTRAP CI — Test 2  Δ(A − B)  [significant differences marked ✓]")
    print(f"{'─'*80}")
    diff_records = []
    sig_found    = False

    for clf in CLF_NAMES:
        a_vals_all = df_a[df_a["classifier"] == clf]
        b_vals_all = df_b[df_b["classifier"] == clf]
        row        = {"classifier": clf}
        parts      = []
        for metric in metrics:
            a = a_vals_all[metric].dropna().values
            b = b_vals_all[metric].dropna().values
            if len(a) == 0 or len(b) == 0:
                continue
            diff, lo, hi, pval = _bootstrap_diff(a, b, n_boot, ci, rng)
            sig  = pval < (1 - ci)
            mark = "✓" if sig else " "
            if sig:
                sig_found = True
            row[f"{metric}_diff"]  = diff
            row[f"{metric}_lo"]    = lo
            row[f"{metric}_hi"]    = hi
            row[f"{metric}_pval"]  = pval
            row[f"{metric}_sig"]   = sig
            parts.append(
                f"{metric}: {diff:+.3f} [{lo:+.3f},{hi:+.3f}] p={pval:.3f} {mark}"
            )
        diff_records.append(row)
        print(f"  {clf:<22}  " + "   ".join(parts))

    if not sig_found:
        print(f"\n  No significant A-B differences found at {ci*100:.0f}% level.")

    df_ci = pd.DataFrame(records)
    df_diff = pd.DataFrame(diff_records)

    if save_dir is not None:
        df_ci.to_csv(Path(save_dir) / "test2_bootstrap_ci.csv", index=False)
        df_diff.to_csv(Path(save_dir) / "test2_bootstrap_ci_diff.csv", index=False)
        print(f"\n  ✓ Saved test2_bootstrap_ci.csv  and  test2_bootstrap_ci_diff.csv")

    return df_ci, df_diff


def _plot_bootstrap_ci(df_ci: pd.DataFrame, metrics: list,
                       title: str, ref_line: float = None,
                       save_path: Path = None):
    """
    Plot bootstrap CI as horizontal error bars, one panel per metric.
    Each row = one classifier.
    """
    fig, axes = plt.subplots(1, len(metrics),
                             figsize=(4.5 * len(metrics), 4),
                             sharey=True)
    fig.suptitle(title, fontsize=12, fontweight="bold")

    y_pos = np.arange(len(CLF_NAMES))

    for ax, metric in zip(axes, metrics):
        for i, clf in enumerate(CLF_NAMES):
            row = df_ci[df_ci["classifier"] == clf]
            if row.empty or f"{metric}_mean" not in row.columns:
                continue
            mean = row[f"{metric}_mean"].values[0]
            lo   = row[f"{metric}_lo"].values[0]
            hi   = row[f"{metric}_hi"].values[0]
            xerr = np.array([[mean - lo], [hi - mean]])
            ax.errorbar(mean, i, xerr=xerr,
                        fmt="o", color=CLF_COLORS[clf],
                        markersize=8, capsize=5, capthick=1.8,
                        elinewidth=1.8, zorder=3)
            ax.text(hi + 0.005, i, f"{mean:.3f}", va="center",
                    fontsize=7, color=CLF_COLORS[clf])

        if ref_line is not None:
            ax.axvline(ref_line, color="gray", linewidth=1.4,
                       linestyle="--", alpha=0.7, label=f"ref={ref_line}")
            ax.axvspan(ref_line - 0.05, ref_line + 0.05,
                       alpha=0.06, color="green")

        ax.set_yticks(y_pos)
        ax.set_yticklabels(CLF_NAMES, fontsize=8)
        ax.set_xlabel(metric.replace("_", " ").title(), fontsize=9)
        ax.set_xlim(0, 1.1)
        ax.grid(True, alpha=0.25, axis="x")
        ax.set_title(metric.replace("_", " ").title(),
                     fontsize=9, fontweight="bold")
        if ref_line is not None:
            ax.legend(fontsize=7)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.show()


def _plot_bootstrap_diff(df_diff: pd.DataFrame, metrics: list,
                         title: str, save_path: Path = None):
    """
    Plot A-B diff CI as horizontal error bars. Red = A better, green = B better.
    Significant differences are marked with a star.
    """
    fig, axes = plt.subplots(1, len(metrics),
                             figsize=(4.5 * len(metrics), 4),
                             sharey=True)
    fig.suptitle(title, fontsize=12, fontweight="bold")
    y_pos = np.arange(len(CLF_NAMES))

    for ax, metric in zip(axes, metrics):
        for i, clf in enumerate(CLF_NAMES):
            row = df_diff[df_diff["classifier"] == clf]
            if row.empty or f"{metric}_diff" not in row.columns:
                continue
            diff = row[f"{metric}_diff"].values[0]
            lo   = row[f"{metric}_lo"].values[0]
            hi   = row[f"{metric}_hi"].values[0]
            sig  = row[f"{metric}_sig"].values[0] if f"{metric}_sig" in row.columns else False
            xerr = np.array([[diff - lo], [hi - diff]])
            color = "#c1121f" if diff > 0 else "#2d6a4f"
            ax.errorbar(diff, i, xerr=xerr,
                        fmt="o", color=color,
                        markersize=8, capsize=5, capthick=1.8,
                        elinewidth=1.8, zorder=3)
            if sig:
                ax.text(hi + 0.005, i, "★", va="center",
                        fontsize=10, color=color)
            ax.text(hi + 0.02, i, f"{diff:+.3f}", va="center",
                    fontsize=7, color=color)

        ax.axvline(0, color="black", linewidth=1.2, zorder=2)
        ax.axvspan(-0.02, 0.02, alpha=0.06, color="gray", zorder=0)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(CLF_NAMES, fontsize=8)
        ax.set_xlabel("Δ (A − B)", fontsize=9)
        ax.grid(True, alpha=0.25, axis="x")
        ax.set_title(metric.replace("_", " ").title(),
                     fontsize=9, fontweight="bold")

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────────────────────

def _plot_mean_roc(ax, roc_data: dict, title: str, random_label: str = "Random"):
    """Plot mean ROC curve per classifier + random classifier baseline."""
    # Random classifier baseline
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label=random_label, zorder=1)

    for clf_name in CLF_NAMES:
        runs = roc_data[clf_name]
        if not runs:
            continue
        # Interpolate all runs to common FPR grid then average
        fpr_grid = np.linspace(0, 1, 200)
        tprs     = []
        aucs     = []
        for fpr_arr, tpr_arr, auc_val in runs:
            tprs.append(np.interp(fpr_grid, fpr_arr, tpr_arr))
            aucs.append(auc_val)
        mean_tpr = np.mean(tprs, axis=0)
        std_tpr  = np.std(tprs, axis=0)
        mean_auc = np.mean(aucs)
        std_auc  = np.std(aucs)

        ax.plot(fpr_grid, mean_tpr,
                color=CLF_COLORS[clf_name], linewidth=2,
                label=f"{clf_name}  AUC={mean_auc:.3f}±{std_auc:.3f}", zorder=3)
        ax.fill_between(fpr_grid, mean_tpr - std_tpr, mean_tpr + std_tpr,
                        alpha=0.12, color=CLF_COLORS[clf_name], zorder=2)

    ax.set_xlabel("False Positive Rate", fontsize=9)
    ax.set_ylabel("True Positive Rate", fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.legend(fontsize=7, loc="lower right", framealpha=0.8)
    ax.grid(True, alpha=0.25)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)


def _plot_metric_bars(ax, df: pd.DataFrame, metric: str, title: str):
    """Bar chart with error bars for a single metric across classifiers."""
    means = df.groupby("classifier")[metric].mean()
    stds  = df.groupby("classifier")[metric].std()
    x     = np.arange(len(CLF_NAMES))
    vals  = [means.get(c, 0) for c in CLF_NAMES]
    errs  = [stds.get(c, 0)  for c in CLF_NAMES]
    colors = [CLF_COLORS[c] for c in CLF_NAMES]

    bars = ax.bar(x, vals, yerr=errs, color=colors, alpha=0.75,
                  capsize=5, error_kw=dict(elinewidth=1.5, capthick=1.5))
    ax.set_xticks(x)
    ax.set_xticklabels(CLF_NAMES, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel(metric.replace("_", " ").title(), fontsize=9)
    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.axhline(0.5, color="gray", linewidth=1, linestyle="--", alpha=0.6)
    ax.grid(True, alpha=0.25, axis="y")

    # Annotate bar tops
    for bar, val, err in zip(bars, vals, errs):
        ax.text(bar.get_x() + bar.get_width() / 2,
                min(val + err + 0.02, 1.0),
                f"{val:.3f}", ha="center", va="bottom", fontsize=7)


def _plot_test1(df: pd.DataFrame, roc_data: dict, cfg: dict):
    """
    Test 1 plots:
      Row 1: ROC curve (mean ± std) + random baseline
      Row 2: bar charts for accuracy, balanced_accuracy, f1, roc_auc
    """
    metrics_to_plot = ["accuracy", "balanced_accuracy", "f1", "roc_auc"]
    fig, axes = plt.subplots(2, len(metrics_to_plot),
                             figsize=(5 * len(metrics_to_plot), 9))
    fig.suptitle("Test 1 — Real vs Synthetic Classification\n"
                 "(lower discriminability = better synthetic data)",
                 fontsize=13, fontweight="bold")

    # Row 0: ROC (span all columns)
    ax_roc = fig.add_subplot(2, 1, 1)
    _plot_mean_roc(ax_roc, roc_data,
                   title="Mean ROC — Real vs Synthetic (lower AUC ≈ 0.5 is better)",
                   random_label="Random classifier (AUC=0.50)")

    # Hide the placeholder axes from the grid in row 0
    for ax in axes[0]:
        ax.set_visible(False)
    ax_roc.set_position([0.08, 0.55, 0.88, 0.35])

    # Row 1: one bar chart per metric
    for col, metric in enumerate(metrics_to_plot):
        _plot_metric_bars(axes[1, col], df, metric,
                          title=metric.replace("_", " ").title())
        # Shade the "good zone" (≈ random)
        axes[1, col].axhspan(0.45, 0.55, alpha=0.08, color="green",
                             label="Random zone (0.45–0.55)")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(cfg["results_dir"] / "test1_plots.png", dpi=130, bbox_inches="tight")
    plt.show()
    print("  ✓ Saved test1_plots.png")


def _plot_test2(df_a: pd.DataFrame, df_b: pd.DataFrame,
                roc_a: dict, roc_b: dict, cfg: dict):
    """
    Test 2 plots:
      Col 1: Experiment A (Train Real → Test Synthetic)
      Col 2: Experiment B (Train Synthetic → Test Real)
      Rows: ROC | F1 bar | Recall bar | Precision bar
    """
    metrics_rows = ["f1", "recall", "precision", "roc_auc"]
    n_rows = 1 + len(metrics_rows)   # ROC + metric bars
    fig, axes = plt.subplots(n_rows, 2, figsize=(12, 4 * n_rows))
    fig.suptitle("Test 2 — Cross-Domain Generalization\n"
                 "(higher = better; good generator → both directions perform well)",
                 fontsize=13, fontweight="bold")

    # ROC row
    _plot_mean_roc(axes[0, 0], roc_a,
                   title="[A] Train Real → Test Synthetic\nMean ROC")
    _plot_mean_roc(axes[0, 1], roc_b,
                   title="[B] Train Synthetic → Test Real\nMean ROC")

    # Metric bar rows
    for row_idx, metric in enumerate(metrics_rows, start=1):
        _plot_metric_bars(axes[row_idx, 0], df_a, metric,
                          title=f"[A] {metric.replace('_',' ').title()}")
        _plot_metric_bars(axes[row_idx, 1], df_b, metric,
                          title=f"[B] {metric.replace('_',' ').title()}")
        # Remove the 0.5 dashed line for downstream metrics (not a "random" reference)
        for col in [0, 1]:
            for line in axes[row_idx, col].lines:
                line.set_visible(False)

    # Side labels
    axes[0, 0].set_ylabel("True Positive Rate", fontsize=9)
    for row_idx, metric in enumerate(metrics_rows, start=1):
        axes[row_idx, 0].set_ylabel(metric.replace("_", " ").title(), fontsize=9)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(cfg["results_dir"] / "test2_plots.png", dpi=130, bbox_inches="tight")
    plt.show()
    print("  ✓ Saved test2_plots.png")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def run_quality_tests(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    X_synthetic: np.ndarray,       # pre-generated synthetic minority pool
    cfg: dict = None,
) -> dict:
    """
    Run all quality tests and return results as a dict of DataFrames.

    Parameters
    ----------
    X_tr, y_tr     : training data (full set, all classes)
    X_te, y_te     : held-out test data (full set, all classes)
    X_synthetic     : synthetic minority samples (N_synth, T, F)
    cfg             : config dict; defaults to QCFG

    Returns
    -------
    {
        "test1":  DataFrame,
        "test2a": DataFrame,
        "test2b": DataFrame,
    }
    """
    if cfg is None:
        cfg = QCFG
    cfg["results_dir"].mkdir(parents=True, exist_ok=True)

    X_real_minority = X_tr[y_tr == 1].astype(np.float32)

    print(f"\n{'='*80}")
    print("SYNTHETIC DATA QUALITY TESTS")
    print(f"{'='*80}")
    print(f"  Training set:       {X_tr.shape}  (minority: {len(X_real_minority)})")
    print(f"  Test set:           {X_te.shape}  (minority: {y_te.sum()})")
    print(f"  Synthetic pool:     {X_synthetic.shape}")
    print(f"  Runs per test:      {cfg['n_runs']}")
    print(f"  Initial RAM:        {_ram_gb():.2f} GB")

    df1        = test1_real_vs_synthetic(X_real_minority, X_synthetic, cfg)
    df2a, df2b = test2_cross_domain(X_tr, y_tr, X_te, y_te, X_synthetic, cfg)

    print(f"\n{'='*80}")
    print("✅ ALL QUALITY TESTS COMPLETE")
    print(f"   Results saved to: {cfg['results_dir'].resolve()}/")
    print(f"{'='*80}")

    return {
        "test1":       df1,
        "test2a":      df2a,
        "test2b":      df2b,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Smoke test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Smoke test with synthetic data …")

    rng = np.random.default_rng(0)
    N, T, F = 300, 10, 12
    X_tr = rng.random((N, T, F)).astype(np.float32)
    y_tr = (rng.random(N) < 0.15).astype(np.int8)
    X_te = rng.random((100, T, F)).astype(np.float32)
    y_te = (rng.random(100) < 0.15).astype(np.int8)
    X_syn = rng.random((50, T, F)).astype(np.float32)   # fake synthetic pool

    smoke_cfg = {
        **QCFG,
        "n_runs": 2,
        "num_kernels": 50,
        "rf_n_estimators": 50,
        "xgb_n_estimators": 50,
        "results_dir": Path("augmentation_results/quality_tests_smoke"),
    }

    results = run_quality_tests(X_tr, y_tr, X_te, y_te, X_syn, cfg=smoke_cfg)
    print("\nDataFrame shapes:")
    for k, v in results.items():
        print(f"  {k}: {v.shape}")