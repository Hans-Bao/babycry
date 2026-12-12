"""公开数据集读取（训练和验证使用，运行时不需要）。

- Donate-a-Cry corpus（ODbL）：https://github.com/gveres/donateacry-corpus
  使用 donateacry_corpus_cleaned_and_updated_data（KTH 清洗版，8 kHz WAV，457 条）。
  文件名：<uuid>-<timestamp>-<app版本>-<性别>-<月龄>-<原因>.wav，原因由家长自行标注。
- ESC-50（CC BY-NC 3.0）：https://github.com/karolpiczak/ESC-50
  其中 crying_baby 作为正样本，其余 49 类环境声作为"非哭声"负样本。
"""
from __future__ import annotations

import csv
import os
import re
from dataclasses import dataclass
from pathlib import Path

from .meanings import CODE_TO_LABEL

_NAME_RE = re.compile(
    r"^(?P<uuid>[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})"
    r"-(?P<ts>\d+)-(?P<ver>[\d.]+)-(?P<gender>[mf])-(?P<age>\d{2})-(?P<reason>[a-z]{2})\.\w+$")


@dataclass
class Sample:
    path: Path
    label: str
    group: str          # 同一 app 实例（≈ 同一家庭/宝宝），用于分组划分防止泄漏
    gender: str = ""
    age: str = ""
    fold: int = 0


def parse_donateacry_name(name: str) -> dict:
    m = _NAME_RE.match(name)
    if not m:
        raise ValueError(f"无法解析文件名: {name}")
    d = m.groupdict()
    d["label"] = CODE_TO_LABEL.get(d["reason"], d["reason"])
    d["uuid"] = d["uuid"].lower()
    return d


def data_root() -> Path:
    return Path(os.environ.get("BABYCRY_DATA", Path(__file__).resolve().parents[1] / "data"))


def load_donateacry(root: Path | None = None) -> list[Sample]:
    root = Path(root or data_root() / "donateacry-corpus")
    base = root / "donateacry_corpus_cleaned_and_updated_data"
    out = []
    for p in sorted(base.glob("*/*.wav")):
        d = parse_donateacry_name(p.name)
        if d["label"] != p.parent.name:
            raise ValueError(f"文件夹与文件名标签不一致: {p}")
        out.append(Sample(p, d["label"], d["uuid"], d["gender"], d["age"]))
    return out


def load_esc50(root: Path | None = None) -> list[Sample]:
    """返回已下载到 audio/ 的 ESC-50 片段，label 为 'cry' 或 'not_cry'，group 为类别名。"""
    root = Path(root or data_root() / "esc50")
    out = []
    with open(root / "esc50.csv") as f:
        for r in csv.DictReader(f):
            p = root / "audio" / r["filename"]
            if p.exists():
                out.append(Sample(p, "cry" if r["category"] == "crying_baby" else "not_cry",
                                  r["category"], fold=int(r["fold"])))
    return out
