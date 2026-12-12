"""训练与验证（开发期使用，需要 scikit-learn：pip install babycry[dev]）。"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from . import features as F
from .analyzer import rule_cry_score
from .audio import load
from .datasets import Sample
from .meanings import LABELS
from .model import LinearModel

DETECTOR_FEATURES = F.FEATURE_NAMES + ["rule_cry_score"]


def extract(samples: list[Sample], cache_dir: Path | None = None) -> np.ndarray:
    """提取 [FEATURE_NAMES..., rule_cry_score] 矩阵，可选缓存。"""
    key = hashlib.md5(("|".join(str(s.path) for s in samples) + "|".join(DETECTOR_FEATURES)).encode()).hexdigest()[:12]
    cache = cache_dir / f"feats_{key}.npy" if cache_dir else None
    if cache and cache.exists():
        return np.load(cache)
    rows = []
    for s in samples:
        x = load(s.path)
        ff = F.frame_features(x)
        d = F.clip_features(x, ff)
        d["rule_cry_score"] = rule_cry_score(ff)
        rows.append([d[k] for k in DETECTOR_FEATURES])
    X = np.array(rows)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, X)
    return X


def make_lr(C: float = 0.1, balanced: bool = True):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=C, max_iter=5000, class_weight="balanced" if balanced else None))


def grouped_cv_predict(make_model, X, y, groups, n_splits=5, seed=0):
    """按 group（app 实例）分层分组 K 折，返回样本外预测概率。"""
    from sklearn.model_selection import StratifiedGroupKFold
    classes = sorted(str(c) for c in set(y))
    proba = np.zeros((len(y), len(classes)))
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in cv.split(X, y, groups):
        m = make_model().fit(X[tr], y[tr])
        p = m.predict_proba(X[te])
        for j, c in enumerate(m.classes_):
            proba[te, classes.index(c)] = p[:, j]
    return classes, proba


def meaning_metrics(y_true, y_pred, classes) -> dict:
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=classes, zero_division=0)),
        "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        "per_class_recall": dict(zip(classes, map(float, recall_score(
            y_true, y_pred, labels=classes, average=None, zero_division=0)))),
        "confusion": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
    }


def evaluate_meaning(X, y, groups, C=0.1, seeds=(0, 1, 2, 3, 4), make_model=None) -> dict:
    """多次重复分组交叉验证，返回各指标均值与区间。"""
    make_model = make_model or (lambda: make_lr(C))
    runs = []
    for s in seeds:
        classes, proba = grouped_cv_predict(make_model, X, y, groups, seed=s)
        pred = np.array(classes)[proba.argmax(1)]
        runs.append(meaning_metrics(y, pred, classes))
    agg = {k: float(np.mean([r[k] for r in runs])) for k in ("balanced_accuracy", "macro_f1", "accuracy")}
    agg["balanced_accuracy_min"] = float(min(r["balanced_accuracy"] for r in runs))
    agg["balanced_accuracy_max"] = float(max(r["balanced_accuracy"] for r in runs))
    agg["per_class_recall"] = {c: float(np.mean([r["per_class_recall"][c] for r in runs])) for c in classes}
    agg["confusion_seed0"] = runs[0]["confusion"]
    agg["classes"] = classes
    return agg


def permutation_null(X, y, groups, C=0.1, n=50, seed=0) -> np.ndarray:
    """打乱标签（按组整体打乱，保持组内一致）得到的平衡准确率零分布。"""
    from sklearn.metrics import balanced_accuracy_score
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    # 每个组取其多数标签作为组标签，打乱组间对应关系
    out = []
    for i in range(n):
        perm = dict(zip(ug, rng.permutation(ug)))
        donor = {g: y[groups == g] for g in ug}
        y_perm = np.empty_like(y)
        for g in ug:
            src = donor[perm[g]]
            idx = np.where(groups == g)[0]
            y_perm[idx] = rng.choice(src, size=len(idx), replace=True)
        if len(set(y_perm)) < len(set(y)):
            continue
        classes, proba = grouped_cv_predict(lambda: make_lr(C), X, y_perm, groups, seed=i)
        out.append(balanced_accuracy_score(y_perm, np.array(classes)[proba.argmax(1)]))
    return np.array(out)


def fit_meaning_model(X, y, C=0.1, meta=None) -> LinearModel:
    names = F.FEATURE_NAMES
    pipe = make_lr(C).fit(X[:, :len(names)], y)
    return LinearModel.from_sklearn(pipe, names, meta)


def fit_detector(X, y_bin, C=0.1, meta=None) -> LinearModel:
    pipe = make_lr(C).fit(X, y_bin)
    m = LinearModel.from_sklearn(pipe, DETECTOR_FEATURES, meta)
    m.classes = ["not_cry", "cry"]
    return m


# 公开数据（Donate-a-Cry）只覆盖其中 5 类；diaper 由照护上下文给出
assert {"hungry", "burping", "belly_pain", "discomfort", "tired"} <= set(LABELS)
