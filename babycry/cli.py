"""命令行：
    babycry analyze 录音.wav [--feed-min 120 --awake-min 80 --diaper-min 30 --age-weeks 8] [--json]
    babycry serve [--host 127.0.0.1 --port 8765]
    babycry manifest
"""
from __future__ import annotations

import argparse
import json
import sys

from .analyzer import analyze

_CONF = {"high": "高", "medium": "中", "low": "低"}


def _context(a) -> dict:
    ctx = {"minutes_since_feed": a.feed_min, "minutes_awake": a.awake_min,
           "minutes_since_diaper": a.diaper_min, "age_weeks": a.age_weeks}
    return {k: v for k, v in ctx.items() if v is not None}


def format_text(r: dict) -> str:
    lines = []
    if r["status"] == "too_short":
        return "录音太短（至少 0.5 秒），请录 3–10 秒宝宝的声音。"
    if not r["is_crying"]:
        return f"没有检测到宝宝哭声（哭声概率 {r['cry_probability']:.0%}）。"
    lines.append(f"检测到宝宝哭声（概率 {r['cry_probability']:.0%}）")
    lines.append(f"可能原因（置信度：{_CONF[r['confidence']]}）：")
    for i, p in enumerate(r["predictions"], 1):
        lines.append(f"  {i}. {p['title']}  {p['probability']:.0%}")
        if i == 1:
            lines += [f"     · {a}" for a in p["advice"]]
    for reason in r.get("context_reasons", []):
        lines.append(f"  依据：{reason}")
    if not r.get("meaning_model_validated"):
        lines.append("  注：仅凭声音判断原因的模型尚未通过公开数据验证，结果仅作参考；提供喂奶/睡眠时间会更有用。")
    lines.append(r["disclaimer"])
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="babycry", description="宝宝哭声识别")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze", help="分析一段录音（WAV；'-' 表示从标准输入读取）")
    a.add_argument("audio")
    a.add_argument("--json", action="store_true", help="输出 JSON")
    a.add_argument("--top", type=int, default=3)
    a.add_argument("--feed-min", type=float, help="距上次喂奶（分钟）")
    a.add_argument("--awake-min", type=float, help="本次已醒（分钟）")
    a.add_argument("--diaper-min", type=float, help="距上次换尿布（分钟）")
    a.add_argument("--age-weeks", type=float, help="宝宝周龄")
    s = sub.add_parser("serve", help="启动 HTTP 服务（供 BabyLens 等应用调用）")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    sub.add_parser("manifest", help="打印 BabyLens 组件清单")
    args = ap.parse_args(argv)

    if args.cmd == "analyze":
        src = sys.stdin.buffer.read() if args.audio == "-" else args.audio
        try:
            r = analyze(src, top_k=args.top, context=_context(args))
        except (ValueError, FileNotFoundError) as e:
            err = {"status": "error", "error": str(e)}
            print(json.dumps(err, ensure_ascii=False) if args.json else f"错误：{e}", file=sys.stdout if args.json else sys.stderr)
            return 2
        print(json.dumps(r, ensure_ascii=False, indent=1) if args.json else format_text(r))
    elif args.cmd == "serve":
        from .server import serve
        serve(args.host, args.port)
    elif args.cmd == "manifest":
        from .plugin import get_manifest
        print(json.dumps(get_manifest(), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
