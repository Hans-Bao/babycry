"""照护上下文先验（可选）。

公开数据验证显示：仅凭声音判断哭声含义与随机水平无显著差异（见 reports/）。
BabyLens 这类应用本身记录了喂奶、睡眠、换尿布时间，这些信息往往比声音更能说明
宝宝为什么哭。这里用透明、保守的经验规则把上下文转成各类别的权重。

注意：这些规则来自常见育儿经验，**未经数据验证**，权重刻意设得温和。
"""
from __future__ import annotations

from dataclasses import dataclass, fields

from .meanings import LABELS

# 各月龄段的大致清醒时长上限（分钟），超过后容易困倦哭闹
_WAKE_WINDOWS = [(6, 60), (12, 90), (26, 150), (52, 210), (10_000, 300)]


@dataclass
class CareContext:
    minutes_since_feed: float | None = None     # 距上次喂奶开始
    minutes_awake: float | None = None          # 本次已醒时长
    minutes_since_diaper: float | None = None   # 距上次换尿布
    age_weeks: float | None = None

    @classmethod
    def from_dict(cls, d: dict | None) -> "CareContext":
        d = d or {}
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"未知的上下文字段: {sorted(unknown)}；支持: {sorted(names)}")
        return cls(**{k: (None if v is None else float(v)) for k, v in d.items()})

    def is_empty(self) -> bool:
        return all(getattr(self, f.name) is None for f in fields(self))


def wake_window(age_weeks: float | None) -> float:
    if age_weeks is None:
        return 90.0
    return next(w for limit, w in _WAKE_WINDOWS if age_weeks < limit)


def context_weights(ctx: CareContext) -> tuple[dict[str, float], list[str]]:
    """返回 (各类别权重, 触发的规则说明)。权重 1 表示无影响。"""
    w = {k: 1.0 for k in LABELS}
    reasons: list[str] = []
    f = ctx.minutes_since_feed
    if f is not None:
        if f >= 150:
            w["hungry"] *= 3.0
            reasons.append(f"距上次喂奶已 {f:.0f} 分钟，饿的可能性较大")
        elif f >= 90:
            w["hungry"] *= 1.8
            reasons.append(f"距上次喂奶 {f:.0f} 分钟，可能快饿了")
        elif f <= 30:
            w["hungry"] *= 0.4
            w["burping"] *= 2.5
            w["belly_pain"] *= 1.3
            reasons.append(f"刚喂完奶（{f:.0f} 分钟内），更可能是需要拍嗝或胀气")
    a = ctx.minutes_awake
    if a is not None:
        win = wake_window(ctx.age_weeks)
        if a >= win:
            w["tired"] *= 2.5
            reasons.append(f"已醒 {a:.0f} 分钟，超过该月龄常见清醒时长（约 {win:.0f} 分钟），可能困了")
        elif a <= 15:
            w["tired"] *= 0.5
    d = ctx.minutes_since_diaper
    if d is not None:
        if d >= 120:
            w["diaper"] *= 2.5
            reasons.append(f"{d:.0f} 分钟未换尿布，可能需要换尿布")
        elif d <= 20:
            w["diaper"] *= 0.4
    return w, reasons
