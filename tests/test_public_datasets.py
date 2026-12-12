"""在网上公开的宝宝哭声数据上验证功能与宣称是否相符。

数据：Donate-a-Cry（家长标注的哭声原因）、ESC-50（crying_baby vs 49 类环境声）。
下载：bash scripts/download_data.sh；未下载时本文件全部跳过。

划分原则：Donate-a-Cry 按 app 实例 UUID（≈同一宝宝）分组，避免同一宝宝的录音
同时出现在训练集和测试集；ESC-50 用官方 5 折（同一源录音在同一折）。
"""
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

import sys

from conftest import needs_data

pytestmark = [needs_data, pytest.mark.dataset]
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache"
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture(scope="module")
def donateacry():
    from babycry import evaluation as E
    from babycry.datasets import load_donateacry
    D = load_donateacry()
    return D, E.extract(D, CACHE)


@pytest.fixture(scope="module")
def esc50():
    from babycry import evaluation as E
    from babycry.datasets import load_esc50
    S = load_esc50()
    return S, E.extract(S, CACHE)


# ---------- 数据完整性 ----------

def test_donateacry_integrity(donateacry):
    D, X = donateacry
    counts = Counter(s.label for s in D)
    assert len(D) == 457
    assert counts == {"hungry": 382, "discomfort": 27, "tired": 24, "belly_pain": 16, "burping": 8}
    assert len({s.group for s in D}) == 221
    assert np.all(np.isfinite(X))


def test_esc50_subset_integrity(esc50):
    S, _ = esc50
    cats = Counter(s.group for s in S)
    assert cats["crying_baby"] == 40 and len(cats) == 50
    assert {s.fold for s in S} == {1, 2, 3, 4, 5}


# ---------- 哭声检测：应当可靠 ----------

@pytest.fixture(scope="module")
def detector_cv(donateacry, esc50):
    from babycry import evaluation as E
    _, XD = donateacry
    S, XS = esc50
    y = np.array([s.label == "cry" for s in S], int)
    fold = np.array([s.fold for s in S])
    prob = np.zeros(len(S))
    for k in range(1, 6):
        tr = fold != k
        m = E.make_lr(0.1).fit(np.vstack([XS[tr], XD]), np.r_[y[tr], np.ones(len(XD), int)])
        prob[fold == k] = m.predict_proba(XS[fold == k])[:, 1]
    return y, prob, np.array([s.group for s in S])


def test_detector_heldout_auc(detector_cv):
    from sklearn.metrics import roc_auc_score
    y, prob, _ = detector_cv
    assert roc_auc_score(y, prob) >= 0.95


def test_detector_heldout_recall_and_false_alarms(detector_cv):
    y, prob, _ = detector_cv
    pred = prob >= 0.5
    assert pred[y == 1].mean() >= 0.85, "漏报太多"
    assert pred[y == 0].mean() <= 0.15, "误报太多"


def test_detector_no_category_systematically_confused(detector_cv):
    """任何一种环境声被误判为哭声的比例都不应超过 70%。"""
    y, prob, cat = detector_cv
    for c in set(cat[y == 0]):
        rate = (prob[cat == c] >= 0.5).mean()
        assert rate <= 0.7, f"{c} 误报率 {rate:.0%}"


def test_detector_generalizes_to_unseen_babies(donateacry, esc50):
    from sklearn.model_selection import GroupKFold
    from babycry import evaluation as E
    D, XD = donateacry
    S, XS = esc50
    yS = np.array([s.label == "cry" for s in S], int)
    g = np.array([s.group for s in D])
    for tr, te in GroupKFold(5).split(XD, groups=g):
        m = E.make_lr(0.1).fit(np.vstack([XS, XD[tr]]), np.r_[yS, np.ones(len(tr), int)])
        assert (m.predict_proba(XD[te])[:, 1] >= 0.5).mean() >= 0.9


def test_rule_based_fallback_is_informative(esc50):
    """不依赖训练的规则检测（F0 + 浊音）也应明显优于随机。"""
    from sklearn.metrics import roc_auc_score
    S, XS = esc50
    y = np.array([s.label == "cry" for s in S], int)
    assert roc_auc_score(y, XS[:, -1]) >= 0.85


def test_bundled_analyzer_on_real_cries(donateacry):
    """随包模型在真实哭声录音上应检出哭声（训练集内，作冒烟测试）。"""
    from babycry import Analyzer
    D, _ = donateacry
    a = Analyzer()
    rng = np.random.default_rng(0)
    picks = [D[i] for i in rng.choice(len(D), 40, replace=False)]
    detected = [a.analyze(s.path)["is_crying"] for s in picks]
    assert np.mean(detected) >= 0.9


# ---------- 哭声含义：如实反映证据 ----------

@pytest.fixture(scope="module")
def meaning_data(donateacry):
    from babycry import features as F
    from train_and_validate import MEANING_C, MEANING_FEATURES
    D, XD = donateacry
    cols = [F.FEATURE_NAMES.index(n) for n in MEANING_FEATURES]
    return XD[:, cols], np.array([s.label for s in D]), np.array([s.group for s in D]), MEANING_C


def test_accuracy_is_misleading_on_this_data(meaning_data):
    """全部猜"饿了"就有 83% 准确率：必须用平衡准确率评估。"""
    _, y, _, _ = meaning_data
    assert np.mean(y == "hungry") > 0.8


def test_random_split_leaks_and_inflates_scores(donateacry):
    """同一宝宝录音跨训练/测试会虚高结果——这是验证网上宣称时要注意的陷阱。

    用全部特征（含 MFCC，会"记住"宝宝/手机的音色）+ 1 近邻最能暴露泄漏。
    """
    from babycry import features as F
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from babycry import evaluation as E
    D, XD = donateacry
    X = XD[:, :len(F.FEATURE_NAMES)]
    y, g = np.array([s.label for s in D]), np.array([s.group for s in D])
    knn = lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(1))
    rand = balanced_accuracy_score(y, cross_val_predict(knn(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0)))
    classes, proba = E.grouped_cv_predict(knn, X, y, g)
    grouped = balanced_accuracy_score(y, np.array(classes)[proba.argmax(1)])
    assert rand > grouped + 0.1, (rand, grouped)
    assert grouped < 0.25  # 分组后接近随机（0.2）


def test_meaning_model_claims_match_evidence(meaning_data):
    """随包含义模型的 validated 标记必须与分组交叉验证 + 置换检验的结果一致。

    当前结论：仅凭声音判断含义与随机水平无显著差异，模型必须标记为未验证。
    若将来换了更好的数据/模型使检验显著，需要重新训练并更新标记，此测试才会通过。
    """
    from babycry import Analyzer
    from babycry import evaluation as E
    X, y, g, C = meaning_data
    res = E.evaluate_meaning(X, y, g, C=C, seeds=range(5))
    null = E.permutation_null(X, y, g, C=C, n=40)
    p = (1 + (null >= res["balanced_accuracy"]).sum()) / (1 + len(null))
    significant = p < 0.05 and res["balanced_accuracy"] > 0.3
    assert Analyzer().meaning_validated() == significant, (res["balanced_accuracy"], p)


def test_meaning_model_not_worse_than_chance(meaning_data):
    """未验证也不能比随机还差（否则说明管线有 bug）。"""
    from babycry import evaluation as E
    X, y, g, C = meaning_data
    res = E.evaluate_meaning(X, y, g, C=C, seeds=range(5))
    assert res["balanced_accuracy"] >= 0.18


def test_parent_labels_are_inconsistent_within_babies(donateacry):
    """同一 app 实例下出现多种原因标签，说明标签本身噪声大（对结论的解释）。"""
    D, _ = donateacry
    by = {}
    for s in D:
        by.setdefault(s.group, set()).add(s.label)
    multi = [k for k, v in by.items() if len(v) > 1]
    assert len(multi) >= 10
