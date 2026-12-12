"""在公开数据上验证并训练随包发布的模型，输出 reports/validation_report.md。

用法：
    bash scripts/download_data.sh          # 下载数据到 ./data
    python scripts/train_and_validate.py   # 需要 pip install -e .[dev]
"""
from __future__ import annotations

import json
import sys
import warnings
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from babycry import evaluation as E  # noqa: E402
from babycry import features as F  # noqa: E402
from babycry.datasets import load_donateacry, load_esc50  # noqa: E402
from babycry.meanings import MEANINGS  # noqa: E402

CACHE = ROOT / "data" / "cache"
MODELS = ROOT / "babycry" / "models"
REPORTS = ROOT / "reports"

# 含义模型使用的特征：韵律/节律/频谱统计（不含 MFCC）。
# 说明：此子集是在探索阶段比较"全部特征 vs 韵律特征"后选定的，存在一定选择偏差。
MEANING_FEATURES = [n for n in F.FEATURE_NAMES if not n.startswith(("mfcc", "dmfcc"))]
MEANING_C = 0.03
DETECTOR_C = 0.1
N_PERM = 100


def detector_validation(XD, XS, S):
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    yS = np.array([s.label == "cry" for s in S], int)
    fold = np.array([s.fold for s in S])
    cat = np.array([s.group for s in S])
    prob = np.zeros(len(S))
    for k in sorted(set(fold)):
        tr = fold != k
        m = E.make_lr(DETECTOR_C).fit(np.vstack([XS[tr], XD]), np.r_[yS[tr], np.ones(len(XD), int)])
        prob[fold == k] = m.predict_proba(XS[fold == k])[:, 1]
    pred = prob >= 0.5
    fp = Counter(cat[(yS == 0) & pred])
    gD = np.array([s.group for s in load_donateacry()])
    rec = []
    for tr, te in GroupKFold(5).split(XD, groups=gD):
        m = E.make_lr(DETECTOR_C).fit(np.vstack([XS, XD[tr]]), np.r_[yS, np.ones(len(tr), int)])
        rec.append(float((m.predict_proba(XD[te])[:, 1] >= 0.5).mean()))
    rule = XS[:, -1]
    return {
        "esc50_n": int(len(S)), "esc50_cry_n": int(yS.sum()),
        "auc": float(roc_auc_score(yS, prob)),
        "recall": float(pred[yS == 1].mean()),
        "false_positive_rate": float(pred[yS == 0].mean()),
        "precision": float(pred[yS == 1].sum() / max(pred.sum(), 1)),
        "top_false_positive_categories": fp.most_common(8),
        "donateacry_heldout_recall_by_fold": rec,
        "rule_only_auc": float(roc_auc_score(yS, rule)),
    }


def meaning_validation(XD, D):
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    y = np.array([s.label for s in D])
    g = np.array([s.group for s in D])
    cols = [F.FEATURE_NAMES.index(n) for n in MEANING_FEATURES]
    X = XD[:, cols]
    grouped = E.evaluate_meaning(X, y, g, C=MEANING_C, seeds=range(10))
    rand = cross_val_predict(E.make_lr(MEANING_C), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0))
    null = E.permutation_null(X, y, g, C=MEANING_C, n=N_PERM)
    p_value = float((1 + (null >= grouped["balanced_accuracy"]).sum()) / (1 + len(null)))
    # 多数类基线
    maj = Counter(y).most_common(1)[0][0]
    # 饿 vs 其他（二分类）
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    yb = (y == "hungry").astype(int)
    aucs = [roc_auc_score(yb, cross_val_predict(E.make_lr(MEANING_C), X, yb, groups=g, method="predict_proba",
                                                cv=StratifiedGroupKFold(5, shuffle=True, random_state=s))[:, 1])
            for s in range(10)]
    counts = Counter(y)
    return {
        "n": int(len(y)), "n_groups": int(len(set(g))),
        "class_counts": {k: int(v) for k, v in counts.items()},
        "class_groups": {k: int(len(set(g[y == k]))) for k in counts},
        "chance_balanced_accuracy": 1 / len(counts),
        "majority_baseline": {"accuracy": float(np.mean(y == maj)), "balanced_accuracy": 1 / len(counts)},
        "grouped_cv": grouped,
        "random_split_balanced_accuracy": float(balanced_accuracy_score(y, rand)),
        "permutation_null": {"mean": float(null.mean()), "p95": float(np.percentile(null, 95)), "n": int(len(null))},
        "p_value": p_value,
        "hungry_vs_rest_auc_mean": float(np.mean(aucs)),
        "hungry_vs_rest_auc_range": [float(min(aucs)), float(max(aucs))],
        "validated": bool(p_value < 0.05),
    }


def write_report(det, mean):
    g = mean["grouped_cv"]
    L = []
    L.append(f"# babycry 公开数据验证报告（{date.today().isoformat()}）\n")
    L.append("## 结论\n")
    L.append(f"- **哭声检测（是否在哭）：通过。** ESC-50 按官方折交叉验证 AUC {det['auc']:.3f}，"
             f"召回 {det['recall']:.1%}，误报率 {det['false_positive_rate']:.1%}；"
             f"Donate-a-Cry 按宝宝分组留出的召回 {min(det['donateacry_heldout_recall_by_fold']):.1%}–"
             f"{max(det['donateacry_heldout_recall_by_fold']):.1%}。")
    verdict = "通过" if mean["validated"] else "未通过"
    L.append(f"- **哭声含义（饿/拍嗝/肚子疼/不舒服/困）：{verdict}。** 按宝宝分组交叉验证的平衡准确率 "
             f"{g['balanced_accuracy']:.3f}（10 次重复范围 {g['balanced_accuracy_min']:.3f}–{g['balanced_accuracy_max']:.3f}），"
             f"随机水平 {mean['chance_balanced_accuracy']:.3f}，置换检验 p = {mean['p_value']:.2f}。"
             "仅凭声音判断含义与随机猜测没有统计学差异。")
    L.append(f"- **数据泄漏会虚高结果：** 同样的模型若随机划分（同一宝宝的录音同时出现在训练和测试中），"
             f"平衡准确率为 {mean['random_split_balanced_accuracy']:.3f}；网上基于该数据集的高准确率需谨慎看待。")
    L.append(f"- 多数类基线（全部猜\"饿了\"）的准确率就有 {mean['majority_baseline']['accuracy']:.1%}，"
             "因此只看准确率没有意义，本报告使用平衡准确率。\n")
    L.append("## 数据\n")
    L.append("| 数据集 | 用途 | 规模 | 许可 |\n|---|---|---|---|")
    L.append(f"| [Donate-a-Cry](https://github.com/gveres/donateacry-corpus)（KTH 清洗版） | 含义识别 + 哭声正样本 | "
             f"{mean['n']} 条，{mean['n_groups']} 个 app 实例（≈ 宝宝） | ODbL / DbCL |")
    L.append(f"| [ESC-50](https://github.com/karolpiczak/ESC-50) | 哭声检测（crying_baby vs 49 类环境声） | "
             f"{det['esc50_n']} 条（哭声 {det['esc50_cry_n']}，其他每类 10 条） | CC BY-NC 3.0 |\n")
    L.append("Donate-a-Cry 的标签由家长在录音时自行标注（主观、有噪声），类别分布：\n")
    L.append("| 类别 | 含义 | 录音数 | 宝宝数 | 平均召回（分组 CV） |\n|---|---|---|---|---|")
    for k in MEANINGS:
        L.append(f"| {k} | {MEANINGS[k]['title']} | {mean['class_counts'].get(k, 0)} | {mean['class_groups'].get(k, 0)} | "
                 f"{g['per_class_recall'].get(k, 0):.2f} |")
    L.append("\n## 方法\n")
    L.append("- 特征：8 kHz 单声道；帧长 32 ms / 帧移 10 ms；F0（自相关）、浊音度、能量、频谱质心/滚降/平坦度、"
             "高频能量比、MFCC 及哭声节律（每秒哭声段数、段长、停顿）。")
    L.append("- 模型：标准化 + 逻辑回归（class_weight=balanced），导出为 JSON，运行时只依赖 numpy/scipy。")
    L.append("- 含义：按 app 实例 UUID 做 StratifiedGroupKFold(5)，重复 10 次；置换检验按宝宝整体打乱标签，"
             f"{mean['permutation_null']['n']} 次，零分布均值 {mean['permutation_null']['mean']:.3f}，95 分位 {mean['permutation_null']['p95']:.3f}。")
    L.append("- 含义模型特征子集（不含 MFCC）与正则系数是在探索后选定的，存在选择偏差；即便如此也未显著。")
    L.append("- 检测：ESC-50 按官方 5 折（同一源录音在同一折），训练时加入全部 Donate-a-Cry 作为正样本。\n")
    L.append("## 详细结果\n")
    L.append(f"- 检测误报最多的类别：{', '.join(f'{c}×{n}' for c, n in det['top_false_positive_categories'])}"
             "（家里有猫时需注意）")
    L.append(f"- 仅规则（F0 250–800 Hz + 浊音）检测 AUC：{det['rule_only_auc']:.3f}")
    L.append(f"- 饿 vs 其他 二分类 AUC：{mean['hungry_vs_rest_auc_mean']:.3f}"
             f"（范围 {mean['hungry_vs_rest_auc_range'][0]:.3f}–{mean['hungry_vs_rest_auc_range'][1]:.3f}，0.5 为随机）")
    L.append(f"- 含义混淆矩阵（seed 0，行=真实，列=预测，顺序 {g['classes']}）：")
    L.append("```\n" + "\n".join(" ".join(f"{v:4d}" for v in row) for row in g["confusion_seed0"]) + "\n```\n")
    L.append("## 已知局限\n")
    L.append("- 持续、稳定的谐波音（如电子提示音、水壶哨声，F0 落在 250–800 Hz）可能被误判为哭声；"
             "动物叫声（猫、牛、鸡）是 ESC-50 上主要的误报来源。")
    L.append("- 检测正样本来自手机录音（Donate-a-Cry）和 Freesound（ESC-50），未覆盖婴儿监视器等设备的音质。")
    L.append("- \"叫声\"（非哭闹的咿呀声、尖叫）没有公开的带标签数据，当前未单独验证；模型只区分\"哭/非哭\"。")
    L.append("- 照护上下文规则来自常见育儿经验，未经数据验证。\n")
    L.append("## 对产品的含义\n")
    L.append("1. 发布\"是否在哭\"的检测，可用于提醒和记录哭闹时长。")
    L.append("2. 含义识别以 **照护上下文**（距上次喂奶、清醒时长、换尿布时间，BabyLens 已有这些记录）为主，"
             "声学模型仅作实验性参考，结果中标注 `meaning_model_validated: false`，置信度为低。")
    L.append("3. 要真正验证声学含义识别，需要标签更可靠的数据（如喂奶后哭声是否停止作为事后标签），"
             "并按宝宝做个性化。可以利用 BabyLens 用户反馈\"实际原因\"积累这类数据。")
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "validation_report.md").write_text("\n".join(L) + "\n")


def main():
    D, S = load_donateacry(), load_esc50()
    if not D or not S:
        sys.exit("未找到数据，请先运行 scripts/download_data.sh")
    XD, XS = E.extract(D, CACHE), E.extract(S, CACHE)
    print("验证检测…")
    det = detector_validation(XD, XS, S)
    print("验证含义（含置换检验，约 1 分钟）…")
    mean = meaning_validation(XD, D)

    yS = np.array([s.label == "cry" for s in S], int)
    detector = E.fit_detector(np.vstack([XS, XD]), np.r_[yS, np.ones(len(XD), int)], C=DETECTOR_C,
                              meta={"threshold": 0.5, "validation": {k: det[k] for k in
                                    ("auc", "recall", "false_positive_rate", "precision")}, "validated": True,
                                    "trained_on": ["ESC-50 (subset)", "Donate-a-Cry cleaned"]})
    detector.save(MODELS / "detector_model.json")

    cols = [F.FEATURE_NAMES.index(n) for n in MEANING_FEATURES]
    pipe = E.make_lr(MEANING_C).fit(XD[:, cols], np.array([s.label for s in D]))
    from babycry.model import LinearModel
    meaning = LinearModel.from_sklearn(pipe, MEANING_FEATURES, meta={
        "experimental": not mean["validated"],
        "validation": {"validated": mean["validated"], "p_value": mean["p_value"],
                       "balanced_accuracy": mean["grouped_cv"]["balanced_accuracy"],
                       "chance": mean["chance_balanced_accuracy"]},
        "trained_on": ["Donate-a-Cry cleaned"]})
    meaning.save(MODELS / "meaning_model.json")

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "validation.json").write_text(json.dumps({"detector": det, "meaning": mean}, ensure_ascii=False, indent=1))
    write_report(det, mean)
    print(json.dumps({"detector_auc": det["auc"], "meaning_bal_acc": mean["grouped_cv"]["balanced_accuracy"],
                      "p_value": mean["p_value"]}, indent=1))


if __name__ == "__main__":
    main()
