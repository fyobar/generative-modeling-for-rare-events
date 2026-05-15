"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  4 Different Feature Representations:                                      ║
║  1. MiniRocket+Ridge: Temporal kernel baseline (strong sequence repr)      ║
║  2. LogisticRegression: Linear temporal probe (global separability)        ║
║  3. RandomForest: Nonlinear static probe (local feature interactions)      ║
║  4. XGBoost: Gradient boosting on flattened temporal features              ║
║                                                                             ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import time, warnings, gc, os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import psutil

from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
)
from sktime.transformations.panel.rocket import MiniRocket
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
CFG = dict(
    aug_ratios=[0, 0.1, 0.5, 1.0, 2.0, 3.0, 4.0],
    n_runs=10,
    base_seed=42,
    num_kernels=500,
    rf_n_estimators=300,
    rf_max_depth=15,
    rf_min_samples_leaf=5,
    lr_C=10.0,
    lr_max_iter=1000,
    xgb_n_estimators=200,
    xgb_max_depth=5,
    xgb_learning_rate=0.05,
    xgb_subsample=0.8,
    xgb_colsample_bytree=0.8,
    results_dir=Path("augmentation_resultsMAY04"),
    batch_size=50,
    # Parallelism: None = use 1 job (safe); set >1 only if RAM allows
    n_jobs=1,
)
CFG["results_dir"].mkdir(exist_ok=True)

METHODS    = ["MCTimeGAN", "ROS", "Baseline"]
CLF_NAMES  = ["MiniRocket", "LogisticRegression", "RandomForest", "XGBoost"]
METRICS    = ["precision", "recall", "f1", "roc_auc", "pr_auc", "fpr", "tnr"]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _ram_gb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / 1e9


def compute_metrics(y_true, y_pred, y_score) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    try:
        roc = roc_auc_score(y_true, y_score)
    except Exception:
        roc = float("nan")
    try:
        pr = average_precision_score(y_true, y_score)
    except Exception:
        pr = float("nan")
    return dict(
        precision=precision_score(y_true, y_pred, zero_division=0),
        recall=recall_score(y_true, y_pred, zero_division=0),
        f1=f1_score(y_true, y_pred, zero_division=0),
        roc_auc=roc, pr_auc=pr,
        fpr=fp / (fp + tn + 1e-12),
        tnr=tn / (tn + fp + 1e-12),
    )


def build_temporal_features_inplace(X: np.ndarray, out: np.ndarray) -> None:
    """
    Write temporal features into a pre-allocated buffer `out`.
    X   : (N, T, F)  float32
    out : (N, T*F*2 + F*2)  float32  — must be pre-allocated by caller

    Layout: [raw(T*F) | diff(T*F) | mean(F) | std(F)]
    """
    N, T, d = X.shape
    raw_end  = T * d
    diff_end = 2 * T * d
    mean_end = diff_end + d

    # raw
    out[:, :raw_end] = X.reshape(N, T * d)

    # first-order diff (pad with 0 on left)
    diff = np.diff(X, axis=1)                         # (N, T-1, d)
    out[:, raw_end:raw_end + d] = 0                   # pad first timestep
    out[:, raw_end + d:diff_end] = diff.reshape(N, (T - 1) * d)

    # mean / std
    out[:, diff_end:mean_end] = X.mean(axis=1)
    out[:, mean_end:]         = X.std(axis=1)


def temporal_feature_width(T: int, d: int) -> int:
    return 2 * T * d + 2 * d


def build_rf_features_inplace(X: np.ndarray, out: np.ndarray) -> None:
    """
    Write RF features into a pre-allocated buffer.
    X   : (N, T, F)
    out : (N, T*F + 8*F)
    """
    N, T, d = X.shape
    flat_end = T * d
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


def rf_feature_width(T: int, d: int) -> int:
    return T * d + 8 * d


# ─────────────────────────────────────────────────────────────────────────────
# Main experiment class
# ─────────────────────────────────────────────────────────────────────────────

class AugmentationExperiment:
    """
    All large buffers are allocated ONCE in __init__.
    Feature matrices are reused across runs (written in-place).
    Test features are precomputed once per classifier type.
    No np.vstack / np.hstack inside the hot loop.
    """

    def __init__(
        self,
        X_tr: np.ndarray, y_tr: np.ndarray,
        X_te: np.ndarray, y_te: np.ndarray,
        best_model,           # generative model with .transform()
        cfg: dict,
    ):
        self.cfg       = cfg
        self.y_test    = y_te.astype(np.int8)
        self.n_test    = len(X_te)
        self.records: list[dict] = []

        # ── data ──────────────────────────────────────────────────────────────
        self.X_train = X_tr.astype(np.float32)
        self.y_train = y_tr.astype(np.int8)
        self.X_test  = X_te.astype(np.float32)

        self.N_tr, self.T, self.F = self.X_train.shape
        n_minority                = int((y_tr == 1).sum())
        self.n_minority           = n_minority
        max_ratio                 = max(cfg["aug_ratios"])
        max_extra                 = int(n_minority * max_ratio)
        self.max_aug_size         = self.N_tr + max_extra

        print(f"  Shape: train={self.X_train.shape}, test={self.X_test.shape}")
        print(f"  Minority: {n_minority}, max extra: {max_extra}")

        # ── synthetic pool ────────────────────────────────────────────────────
        if max_extra > 0:
            t0 = time.time()
            self.X_synthetic_pool = best_model.transform(
                (max_extra, self.T, self.F),
                cond=np.ones((max_extra, self.T, 1), dtype=np.float32),
            ).astype(np.float32)
            print(f"  ✓ Synthetic pool: {self.X_synthetic_pool.shape} ({time.time()-t0:.1f}s)")
        else:
            self.X_synthetic_pool = np.empty((0, self.T, self.F), dtype=np.float32)

        # ── reusable training buffers ─────────────────────────────────────────
        T, F, S = self.T, self.F, self.max_aug_size
        self.X_aug_buf = np.empty((S, T, F), dtype=np.float32)
        self.y_aug_buf = np.empty(S,         dtype=np.int8)

        # MiniRocket: transposed buffer + feature buffer.
        # MiniRocket output width is NOT simply num_kernels — it depends on
        # num_kernels and T (actual formula: num_kernels * 84, but can vary).
        # Probe the real width once with a 2-sample dry run to be safe.
        _probe_t = np.zeros((2, F, T), dtype=np.float32)
        _mr_probe = MiniRocket(num_kernels=cfg["num_kernels"], random_state=0)
        _mr_probe.fit(_probe_t)
        self.mr_feat_width = _mr_probe.transform(_probe_t).shape[1]
        del _mr_probe, _probe_t

        self.X_mr_buf     = np.empty((S, F, T),               dtype=np.float32)
        self.feats_mr_buf = np.empty((S, self.mr_feat_width),  dtype=np.float32)

        # LR feature buffer
        lr_w = temporal_feature_width(T, F)
        self.feats_lr_buf = np.empty((S, lr_w), dtype=np.float32)
        self.lr_norm_mean = np.empty(lr_w,      dtype=np.float64)
        self.lr_norm_std  = np.empty(lr_w,      dtype=np.float64)

        # RF feature buffer
        rf_w = rf_feature_width(T, F)
        self.feats_rf_buf = np.empty((S, rf_w), dtype=np.float32)

        # XGBoost: plain flatten (N, T*F) — most memory-efficient representation
        # Uses a view of X_aug_buf where possible; only test needs a permanent buffer
        xgb_w = T * F
        self.feats_xgb_buf = np.empty((S, xgb_w), dtype=np.float32)

        # ── precompute test features (done ONCE) ──────────────────────────────
        print("  Precomputing test features …", end=" ", flush=True)

        # LR test features (normalisation applied per-run, raw stored here)
        self.X_test_lr_raw = np.empty((self.n_test, lr_w), dtype=np.float32)
        build_temporal_features_inplace(self.X_test, self.X_test_lr_raw)

        # RF test features
        self.X_test_rf = np.empty((self.n_test, rf_w), dtype=np.float32)
        build_rf_features_inplace(self.X_test, self.X_test_rf)

        # XGBoost test features: plain flatten, computed once
        self.X_test_xgb = self.X_test.reshape(self.n_test, T * F).copy()

        # MiniRocket test: transposed only (kernel changes per seed, transform per run)
        self.X_test_mr_t = np.empty((self.n_test, F, T), dtype=np.float32)
        for i in range(0, self.n_test, 100):
            e = min(i + 100, self.n_test)
            self.X_test_mr_t[i:e] = self.X_test[i:e].transpose(0, 2, 1)

        self.X_test_feats_mr = np.empty((self.n_test, self.mr_feat_width), dtype=np.float32)
        print("done")
        print(f"  RAM after init: {_ram_gb():.2f} GB")

    # ── augmented dataset builder (in-place, no alloc) ───────────────────────

    def _build_augmented(self, method: str, n_extra: int, rng: np.random.Generator) -> tuple:
        """Fill self.X_aug_buf / y_aug_buf; return (X_aug, y_aug, actual_method)."""
        N = self.N_tr
        n_total = N + n_extra

        self.X_aug_buf[:N] = self.X_train
        self.y_aug_buf[:N] = self.y_train

        if method == "Baseline" or n_extra == 0:
            actual = "Baseline"
        elif method == "ROS":
            min_idx  = np.where(self.y_train == 1)[0]
            extra_ix = rng.choice(min_idx, size=n_extra, replace=True)
            self.X_aug_buf[N:n_total] = self.X_train[extra_ix]
            self.y_aug_buf[N:n_total] = 1
            actual = "ROS"
        else:  # MCTimeGAN
            pool_ix = rng.choice(
                len(self.X_synthetic_pool), size=n_extra,
                replace=(len(self.X_synthetic_pool) < n_extra),
            )
            self.X_aug_buf[N:n_total] = self.X_synthetic_pool[pool_ix]
            self.y_aug_buf[N:n_total] = 1
            actual = "MCTimeGAN"

        # In-place shuffle — use index array to avoid a temporary copy of the full buffer
        shuf = rng.permutation(n_total)
        # Write into a temporary view; only allocates the index array (tiny)
        X_view = self.X_aug_buf[:n_total]
        y_view = self.y_aug_buf[:n_total]
        X_view[:] = X_view[shuf]
        y_view[:] = y_view[shuf]

        return X_view, y_view, actual

    # ── classifier methods ────────────────────────────────────────────────────

    def _run_minirocket(self, X_aug: np.ndarray, y_aug: np.ndarray, seed: int) -> tuple:
        n_total = len(X_aug)
        bs      = self.cfg["batch_size"]
        nk      = self.cfg["num_kernels"]

        # Transpose in-place into pre-allocated buffer
        X_mr = self.X_mr_buf[:n_total]
        for i in range(0, n_total, 100):
            e = min(i + 100, n_total)
            X_mr[i:e] = X_aug[i:e].transpose(0, 2, 1)

        mr = MiniRocket(num_kernels=nk, random_state=seed)
        mr.fit(X_mr)

        # Transform train — write directly into pre-allocated buffer
        X_feats = self.feats_mr_buf[:n_total]
        idx = 0
        for i in range(0, n_total, bs):
            e     = min(i + bs, n_total)
            chunk = mr.transform(X_mr[i:e]).astype(np.float32)
            X_feats[idx:idx + len(chunk)] = chunk
            idx += len(chunk)

        sw  = compute_sample_weight('balanced', y=y_aug)
        clf = RidgeClassifier(alpha=1.0, class_weight='balanced', random_state=seed)
        clf.fit(X_feats, y_aug, sample_weight=sw)

        # Transform test — write into pre-allocated test feature buffer
        X_test_feats = self.X_test_feats_mr
        idx = 0
        for i in range(0, self.n_test, bs):
            e     = min(i + bs, self.n_test)
            chunk = mr.transform(self.X_test_mr_t[i:e]).astype(np.float32)
            X_test_feats[idx:idx + len(chunk)] = chunk
            idx += len(chunk)

        y_pred  = clf.predict(X_test_feats)
        y_score = clf.decision_function(X_test_feats)

        del mr, clf
        gc.collect()
        return y_pred, y_score

    def _run_logreg(self, X_aug: np.ndarray, y_aug: np.ndarray, seed: int) -> tuple:
        n_total = len(X_aug)

        # Build train features in-place
        X_lr = self.feats_lr_buf[:n_total]
        build_temporal_features_inplace(X_aug, X_lr)

        # Normalise — compute stats from training slice only
        np.mean(X_lr, axis=0, out=self.lr_norm_mean)
        np.std(X_lr,  axis=0, out=self.lr_norm_std)
        self.lr_norm_std += 1e-8
        X_lr -= self.lr_norm_mean
        X_lr /= self.lr_norm_std

        clf = LogisticRegression(
            C=self.cfg["lr_C"], max_iter=self.cfg["lr_max_iter"],
            class_weight="balanced", solver="lbfgs", penalty='l2',
            random_state=seed,
        )
        clf.fit(X_lr, y_aug)

        # Normalise test features using training stats (no recompute of raw)
        X_test_lr = (self.X_test_lr_raw - self.lr_norm_mean) / self.lr_norm_std

        y_pred  = clf.predict(X_test_lr)
        y_score = clf.predict_proba(X_test_lr)[:, 1]

        del clf, X_test_lr
        gc.collect()
        return y_pred, y_score

    def _run_rf(self, X_aug: np.ndarray, y_aug: np.ndarray, seed: int) -> tuple:
        n_total = len(X_aug)

        X_rf = self.feats_rf_buf[:n_total]
        build_rf_features_inplace(X_aug, X_rf)

        clf = RandomForestClassifier(
            n_estimators=self.cfg["rf_n_estimators"],
            max_depth=self.cfg["rf_max_depth"],
            min_samples_leaf=self.cfg["rf_min_samples_leaf"],
            class_weight="balanced_subsample",
            max_features="sqrt",
            min_samples_split=10,
            bootstrap=True,
            n_jobs=self.cfg["n_jobs"],
            random_state=seed,
        )
        clf.fit(X_rf, y_aug)

        y_score = clf.predict_proba(self.X_test_rf)[:, 1]
        y_pred  = (y_score >= 0.25).astype(int)

        del clf
        gc.collect()
        return y_pred, y_score

    def _run_xgb(self, X_aug: np.ndarray, y_aug: np.ndarray, seed: int) -> tuple:
        n_total = len(X_aug)

        # Flatten (N, T, F) → (N, T*F) in-place into pre-allocated buffer.
        # np.reshape on a C-contiguous array returns a view (zero-copy);
        # we only write to the buffer when the input is not contiguous.
        X_flat = X_aug.reshape(n_total, -1)          # view if contiguous
        X_xgb  = self.feats_xgb_buf[:n_total]
        np.copyto(X_xgb, X_flat, casting="same_kind") # single in-place copy

        # scale_pos_weight = majority / minority — tells XGBoost the imbalance ratio
        n_pos = int(y_aug.sum())
        n_neg = n_total - n_pos
        scale_pos_weight = n_neg / max(n_pos, 1)

        clf = XGBClassifier(
            n_estimators=self.cfg["xgb_n_estimators"],
            max_depth=self.cfg["xgb_max_depth"],
            learning_rate=self.cfg["xgb_learning_rate"],
            subsample=self.cfg["xgb_subsample"],
            colsample_bytree=self.cfg["xgb_colsample_bytree"],
            scale_pos_weight=scale_pos_weight,
            random_state=seed,
            eval_metric="logloss",
            use_label_encoder=False,
            nthread=self.cfg["n_jobs"],   # XGBoost uses nthread not n_jobs
            verbosity=0,
        )
        clf.fit(X_xgb, y_aug.astype(np.int32))

        y_score = clf.predict_proba(self.X_test_xgb)[:, 1]
        # Adaptive threshold: reflect training imbalance ratio
        threshold = max(n_pos / n_total, 0.05)
        y_pred    = (y_score >= threshold).astype(int)

        del clf
        gc.collect()
        return y_pred, y_score

    def run(self) -> pd.DataFrame:
        cfg      = self.cfg
        t_start  = time.time()
        total    = (
            sum(
                len(METHODS) if r != 0 else 1
                for r in cfg["aug_ratios"]
            )
            * len(CLF_NAMES)
            * cfg["n_runs"]
        )
        # Recount properly
        total = 0
        for r in cfg["aug_ratios"]:
            for m in METHODS:
                if m == "Baseline" and r != 0:
                    continue
                if m != "Baseline" and r == 0:
                    continue
                total += len(CLF_NAMES) * cfg["n_runs"]

        counter = 0

        for ratio in cfg["aug_ratios"]:
            n_extra = int(self.n_minority * ratio)
            n_total = self.N_tr + n_extra

            print(f"\n{'='*80}")
            print(f"RATIO ×{ratio}: {n_total} samples | RAM: {_ram_gb():.2f} GB")
            print(f"{'='*80}")

            for method in METHODS:
                if method == "Baseline" and ratio != 0:
                    continue
                if method != "Baseline" and ratio == 0:
                    continue

                print(f"\n  METHOD: {method}")

                for run_idx in range(cfg["n_runs"]):
                    seed = cfg["base_seed"] + run_idx * 97
                    rng  = np.random.default_rng(seed)

                    print(f"\n    Run {run_idx+1}/{cfg['n_runs']} (seed={seed})", end="")

                    X_aug, y_aug, actual = self._build_augmented(method, n_extra, rng)
                    print(f" | 0={np.sum(y_aug==0)}, 1={np.sum(y_aug==1)}")

                    clf_dispatch = {
                        "MiniRocket":         self._run_minirocket,
                        "LogisticRegression": self._run_logreg,
                        "RandomForest":       self._run_rf,
                        "XGBoost":            self._run_xgb,
                    }

                    for clf_name in CLF_NAMES:
                        t_clf = time.time()
                        print(f"      [{clf_name}] … ", end="", flush=True)

                        y_pred, y_score = clf_dispatch[clf_name](X_aug, y_aug, seed)
                        mets = compute_metrics(self.y_test, y_pred, y_score)

                        self.records.append(dict(
                            method=actual, ratio=ratio, classifier=clf_name,
                            run=run_idx, seed=seed,
                            n_extra=n_extra, n_train_aug=n_total,
                            **mets,
                        ))

                        counter += 1
                        elapsed = time.time() - t_start
                        eta     = (elapsed / counter) * (total - counter) if counter < total else 0
                        pct     = 100 * counter / total
                        done    = int(pct / 2)
                        bar     = "█" * done + "░" * (50 - done)
                        print(
                            f"F1={mets['f1']:.4f} Rec={mets['recall']:.4f} "
                            f"Prec={mets['precision']:.4f} AUC={mets['roc_auc']:.4f} PR-AUC={mets['pr_auc']:.4f}"
                            f"[{time.time()-t_clf:.1f}s] RAM={_ram_gb():.2f}GB"
                        )
                        print(
                            f"      ▶ [{bar}] "
                            f"{counter}/{total} ({pct:.1f}%) | "
                            f"Elapsed {elapsed:.0f}s | ETA {eta:.0f}s"
                        )

        return pd.DataFrame(self.records)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def run_experiment(X_tr, y_tr, X_te, y_te, best_model, cfg=None):
    """
    Drop-in replacement for the old script body.
    Pass your existing variables; returns a results DataFrame.
    """
    if cfg is None:
        cfg = CFG

    print("=" * 80)
    print("AUGMENTATION COMPARISON — 3 FEATURE REPRESENTATIONS (redesigned)")
    print("=" * 80)
    print(f"Config: ratios={cfg['aug_ratios']}, runs={cfg['n_runs']}, kernels={cfg['num_kernels']}")
    print(f"Initial RAM: {_ram_gb():.2f} GB")

    exp = AugmentationExperiment(X_tr, y_tr, X_te, y_te, best_model, cfg)
    df  = exp.run()

    # ── save ──────────────────────────────────────────────────────────────────
    rdir = cfg["results_dir"]
    df.to_csv(rdir / "raw_results.csv", index=False)

    agg = (
        df.groupby(["method", "ratio", "classifier"])[METRICS]
        .agg(["mean", "std"])
        .reset_index()
    )
    agg.columns = ["_".join(c).strip("_") for c in agg.columns]
    agg.to_csv(rdir / "aggregated_results.csv", index=False)

    # ── console summary ───────────────────────────────────────────────────────
    print("\nF1 Scores:")
    print(df.groupby(["method", "classifier"])["f1"].mean().unstack().round(3).to_string())

    print("\nBest per classifier:")
    for clf in CLF_NAMES:
        best = df[df["classifier"] == clf].nlargest(1, "f1").iloc[0]
        print(f"  {clf}: F1={best['f1']:.4f} ({best['method']}, ×{best['ratio']})")

    # ── summary table ─────────────────────────────────────────────────────────
    summary = []
    for clf in CLF_NAMES:
        for method in METHODS:
            for ratio in cfg["aug_ratios"]:
                sub = df[
                    (df["classifier"] == clf) &
                    (df["method"]     == method) &
                    (df["ratio"]      == ratio)
                ]
                if sub.empty:
                    continue
                summary.append({
                    "Clf": clf, "Method": method, "Ratio": ratio,
                    "F1":     f"{sub['f1'].mean():.3f}±{sub['f1'].std():.3f}",
                    "Recall": f"{sub['recall'].mean():.3f}±{sub['recall'].std():.3f}",
                    "Prec":   f"{sub['precision'].mean():.3f}±{sub['precision'].std():.3f}",
                    "PR-AUC": f"{sub['pr_auc'].mean():.3f}±{sub['pr_auc'].std():.3f}",
                })
    df_sum = pd.DataFrame(summary)
    df_sum.to_csv(rdir / "summary_table.csv", index=False)
    print("\n" + "=" * 80)
    print("FINAL SUMMARY")
    print("=" * 80)
    print(df_sum.to_string(index=False))

    # ── plot ──────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    for method in METHODS:
        for clf in CLF_NAMES:
            sub = df[(df["method"] == method) & (df["classifier"] == clf)]
            if sub.empty:
                continue
            grp = sub.groupby("ratio")["f1"].mean()
            ax.plot(grp.index, grp.values, marker='o', label=f"{method}-{clf}", alpha=0.7)
    ax.set_xlabel("Augmentation Ratio")
    ax.set_ylabel("F1 Score")
    ax.set_title("Augmentation Comparison — 3 Feature Representations")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)
    fig.savefig(rdir / "summary.png", dpi=100, bbox_inches="tight")
    plt.close(fig)

    print(f"\n✅ DONE | Results: {rdir.resolve()}/")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Quick smoke-test (runs if executed directly, not imported)
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Smoke-test with synthetic data …")

    class _FakeModel:
        def transform(self, shape, cond=None):
            return np.random.randn(*shape).astype(np.float32)

    rng = np.random.default_rng(0)
    N, T, F = 200, 24, 5
    X_tr = rng.random((N, T, F), dtype=None).astype(np.float32)
    y_tr = (rng.random(N) < 0.2).astype(np.int8)
    X_te = rng.random((50, T, F), dtype=None).astype(np.float32)
    y_te = (rng.random(50) < 0.2).astype(np.int8)

    smoke_cfg = {**CFG, "aug_ratios": [0, 0.5], "n_runs": 2, "num_kernels": 100}
    run_experiment(X_tr, y_tr, X_te, y_te, _FakeModel(), cfg=smoke_cfg)