"""BabyLens 组件契约（进程内调用）。

handle({"audio": <路径 | WAV bytes>, "context": {...}, "top_k": 3}) -> 结果 dict
任何错误都以 {"status": "error", "error": "..."} 返回，不抛异常，方便宿主处理。
"""
from __future__ import annotations

import json
from importlib import resources

from .analyzer import analyze


def get_manifest() -> dict:
    return json.loads(resources.files("babycry").joinpath("babylens-plugin.json").read_text(encoding="utf-8"))


def handle(request: dict) -> dict:
    try:
        if "audio" not in request:
            raise ValueError("缺少 audio 字段")
        return analyze(request["audio"], top_k=int(request.get("top_k", 3)), context=request.get("context"))
    except (ValueError, TypeError, FileNotFoundError, KeyError) as e:
        return {"status": "error", "error": str(e)}
