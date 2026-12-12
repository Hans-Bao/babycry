"""可移植的线性模型：标准化 + 多项逻辑回归，参数存为 JSON，推理只需 numpy。

训练（scripts/train.py）用 scikit-learn，导出后运行时不依赖 sklearn。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class LinearModel:
    classes: list[str]
    feature_names: list[str]
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray        # (n_classes, n_features)；二分类时为 (1, n_features)
    intercept: np.ndarray
    prior_correction: np.ndarray | None = None  # 对数先验校正（可选）
    meta: dict | None = None

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        Z = (X - self.mean) / self.scale
        logits = Z @ self.coef.T + self.intercept
        if logits.shape[1] == 1:  # 二分类
            p1 = 1.0 / (1.0 + np.exp(-logits[:, 0]))
            return np.stack([1 - p1, p1], axis=1)
        if self.prior_correction is not None:
            logits = logits + self.prior_correction
        logits -= logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return e / e.sum(axis=1, keepdims=True)

    def to_dict(self) -> dict:
        return {
            "classes": self.classes,
            "feature_names": self.feature_names,
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "coef": self.coef.tolist(),
            "intercept": self.intercept.tolist(),
            "prior_correction": None if self.prior_correction is None else self.prior_correction.tolist(),
            "meta": self.meta or {},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "LinearModel":
        pc = d.get("prior_correction")
        return cls(d["classes"], d["feature_names"], np.array(d["mean"]), np.array(d["scale"]),
                   np.array(d["coef"]), np.array(d["intercept"]),
                   None if pc is None else np.array(pc), d.get("meta"))

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1))

    @classmethod
    def load(cls, path) -> "LinearModel":
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def from_sklearn(cls, pipeline, feature_names, meta=None) -> "LinearModel":
        scaler, clf = pipeline.steps[0][1], pipeline.steps[-1][1]
        return cls([str(c) for c in clf.classes_], list(feature_names), scaler.mean_.copy(),
                   scaler.scale_.copy(), clf.coef_.copy(), clf.intercept_.copy(), None, meta)
