"""对外主入口：一段音频 → 是否在哭 + 可能含义 + 照护建议。"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import features as F
from .audio import load, prepare
from .context import CareContext, context_weights
from .meanings import DISCLAIMER, LABELS, describe
from .model import LinearModel

MODEL_DIR = Path(__file__).parent / "models"
SCHEMA_VERSION = "1.0"
SILENCE_DBFS = -55.0   # 整段低于此电平视为静音


def rule_cry_score(ff: F.FrameFeatures) -> float:
    """基于规则的哭声分数（0..1），在无检测模型时兜底，也作为检测模型的一路特征。

    依据：婴儿哭声是高能量、强周期性（浊音）、F0 约 250–800 Hz 的成串发声。
    """
    act = F.active_mask(ff)
    if act.sum() < 10:
        return 0.0
    cryish = act & (ff.voicing >= 0.55) & (ff.f0 >= 250) & (ff.f0 <= 800)
    cry_sec = cryish.sum() * F.HOP / F.SR
    frac = cryish.sum() / act.sum()
    return float(np.clip(frac * 1.5, 0, 1) * np.clip(cry_sec / 0.6, 0, 1))


class Analyzer:
    def __init__(self, meaning_model: LinearModel | None = None, detector_model: LinearModel | None = None,
                 cry_threshold: float = 0.5, acoustic_weight: float | None = None):
        if meaning_model is None and (MODEL_DIR / "meaning_model.json").exists():
            meaning_model = LinearModel.load(MODEL_DIR / "meaning_model.json")
        if detector_model is None and (MODEL_DIR / "detector_model.json").exists():
            detector_model = LinearModel.load(MODEL_DIR / "detector_model.json")
        self.meaning_model = meaning_model
        self.detector_model = detector_model
        self.cry_threshold = cry_threshold
        # 声学含义模型与均匀分布的混合权重 λ：p' = λ·p + (1-λ)/K。
        # 未通过验证时默认 0.3，限制它对排序的影响，避免压过照护上下文。
        self.acoustic_weight = acoustic_weight if acoustic_weight is not None else (
            1.0 if self.meaning_validated() else 0.3)

    def cry_probability(self, x: np.ndarray, ff: F.FrameFeatures, feats: dict) -> float:
        rule = rule_cry_score(ff)
        if self.detector_model is None:
            return rule
        v = np.array([[feats[k] if k != "rule_cry_score" else rule for k in self.detector_model.feature_names]])
        return float(self.detector_model.predict_proba(v)[0, 1])

    def meaning_validated(self) -> bool:
        return bool(self.meaning_model and (self.meaning_model.meta or {}).get("validation", {}).get("validated"))

    def analyze_signal(self, x: np.ndarray, top_k: int = 3, context: dict | None = None) -> dict:
        ctx = CareContext.from_dict(context)
        duration = len(x) / F.SR
        result = {"schema_version": SCHEMA_VERSION, "duration_sec": round(duration, 2), "disclaimer": DISCLAIMER}
        if duration < 0.5:
            return {**result, "status": "too_short", "is_crying": False, "cry_probability": 0.0, "predictions": []}
        ff = F.frame_features(x)
        if np.percentile(ff.rms_db, 98) < SILENCE_DBFS:
            return {**result, "status": "no_cry_detected", "is_crying": False, "cry_probability": 0.0,
                    "predictions": []}
        feats = F.clip_features(x, ff)
        p_cry = self.cry_probability(x, ff, feats)
        result.update(cry_probability=round(p_cry, 3), is_crying=bool(p_cry >= self.cry_threshold))
        if not result["is_crying"]:
            return {**result, "status": "no_cry_detected", "predictions": []}

        # 声学（实验性）× 上下文先验
        if self.meaning_model is not None:
            v = np.array([[feats[k] for k in self.meaning_model.feature_names]])
            acoustic = dict(zip(self.meaning_model.classes, self.meaning_model.predict_proba(v)[0]))
            # 声学模型没学过的类别（如 diaper，公开数据中没有）给均匀份额后重新归一化
            missing = [k for k in LABELS if k not in acoustic]
            if missing:
                acoustic = {k: acoustic.get(k, 1.0 / len(LABELS)) for k in LABELS}
                tot = sum(acoustic.values())
                acoustic = {k: v / tot for k, v in acoustic.items()}
        else:
            acoustic = {k: 1.0 / len(LABELS) for k in LABELS}
        weights, reasons = context_weights(ctx)
        lam = self.acoustic_weight
        score = {k: (lam * acoustic.get(k, 0.0) + (1 - lam) / len(LABELS)) * weights[k] for k in LABELS}
        total = sum(score.values()) or 1.0
        proba = {k: v / total for k, v in score.items()}
        ranked = sorted(proba, key=proba.get, reverse=True)[:top_k]
        preds = [{**describe(k), "probability": round(float(proba[k]), 3),
                  "acoustic_probability": round(float(acoustic.get(k, 0.0)), 3)} for k in ranked]

        validated = self.meaning_validated()
        top = preds[0]["probability"]
        second = preds[1]["probability"] if len(preds) > 1 else 0.0
        if not validated and not reasons:
            confidence = "low"       # 仅声学且模型未通过验证：始终低置信
        elif top >= 0.6 and top - second >= 0.3:
            confidence = "high" if validated else "medium"
        else:
            confidence = "medium" if top >= 0.4 else "low"
        sources = ([("acoustic" if validated else "acoustic(experimental)")] if self.meaning_model is not None else []) + (["care_context"] if reasons else [])
        return {**result, "status": "ok", "confidence": confidence, "predictions": preds,
                "meaning_sources": sources, "meaning_model_validated": validated, "context_reasons": reasons}

    def analyze(self, source, sample_rate: int | None = None, top_k: int = 3, context: dict | None = None) -> dict:
        """source: 文件路径 / WAV bytes / numpy 数组（需同时给 sample_rate）。

        context（可选）: {"minutes_since_feed", "minutes_awake", "minutes_since_diaper", "age_weeks"}
        """
        if isinstance(source, np.ndarray):
            if sample_rate is None:
                raise ValueError("传入 numpy 数组时需要 sample_rate")
            x = prepare(source, sample_rate)
        else:
            x = load(str(source) if isinstance(source, Path) else source)
        return self.analyze_signal(x, top_k=top_k, context=context)


_default: Analyzer | None = None


def analyze(source, sample_rate: int | None = None, top_k: int = 3, context: dict | None = None) -> dict:
    global _default
    if _default is None:
        _default = Analyzer()
    return _default.analyze(source, sample_rate=sample_rate, top_k=top_k, context=context)


def analyze_file(path, top_k: int = 3, context: dict | None = None) -> dict:
    return analyze(Path(path), top_k=top_k, context=context)
