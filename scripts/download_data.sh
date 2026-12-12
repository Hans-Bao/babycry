#!/usr/bin/env bash
# 下载验证用公开数据到 ./data（约 230 MB）。可用 BABYCRY_DATA 指定其他目录。
set -euo pipefail
DATA="${BABYCRY_DATA:-$(cd "$(dirname "$0")/.." && pwd)/data}"
mkdir -p "$DATA/esc50/audio"

if [ ! -d "$DATA/donateacry-corpus" ]; then
  git clone --depth 1 https://github.com/gveres/donateacry-corpus.git "$DATA/donateacry-corpus"
fi

BASE=https://raw.githubusercontent.com/karolpiczak/ESC-50/master
curl -sSf -o "$DATA/esc50/esc50.csv" "$BASE/meta/esc50.csv"
# crying_baby 全部 40 条 + 其他 49 类每类每折 2 条
python3 - "$DATA/esc50/esc50.csv" > "$DATA/esc50/list.txt" <<'EOF'
import csv, sys, collections
rows = list(csv.DictReader(open(sys.argv[1])))
per = collections.defaultdict(list)
for r in rows:
    per[r["category"]].append(r)
for c, rs in per.items():
    rs.sort(key=lambda r: (r["fold"], r["filename"]))
    take = rs if c == "crying_baby" else [r for f in "12345" for r in [x for x in rs if x["fold"] == f][:2]]
    for r in take:
        print(r["filename"])
EOF
cd "$DATA/esc50/audio"
xargs -P 16 -I{} sh -c '[ -f "{}" ] || curl -sSf --retry 3 -o "{}" "'"$BASE"'/audio/{}"' < ../list.txt
echo "完成：$(ls | wc -l) 个 ESC-50 片段，数据目录 $DATA"
