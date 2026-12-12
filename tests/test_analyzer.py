"""端到端分析流程（合成信号 + 随包模型）。"""
import numpy as np
import pytest

from babycry import Analyzer, analyze, analyze_file
from babycry.meanings import LABELS
from conftest import SR, synthetic_cry, tone

REQUIRED = {"schema_version", "status", "is_crying", "cry_probability", "predictions", "disclaimer", "duration_sec"}


@pytest.fixture(scope="module")
def analyzer():
    return Analyzer()


def test_bundled_models_load(analyzer):
    assert analyzer.detector_model is not None
    assert analyzer.meaning_model is not None
    assert set(analyzer.meaning_model.classes) <= set(LABELS)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_synthetic_cry_detected(analyzer, seed):
    r = analyzer.analyze(synthetic_cry(seed=seed), sample_rate=SR)
    assert REQUIRED <= r.keys()
    assert r["is_crying"] and r["status"] == "ok"
    assert len(r["predictions"]) == 3
    probs = [p["probability"] for p in r["predictions"]]
    assert probs == sorted(probs, reverse=True)


@pytest.mark.parametrize("name,x", [
    ("silence", np.zeros(SR * 3, np.float32)),
    ("white_noise", np.random.default_rng(0).normal(0, 0.1, SR * 3).astype(np.float32)),
    ("mains_hum_100hz", tone(100, 3.0)),
])
def test_non_cry_not_detected(analyzer, name, x):
    r = analyzer.analyze(x, sample_rate=SR)
    assert not r["is_crying"], (name, r["cry_probability"])
    assert r["predictions"] == []


def test_too_short(analyzer):
    r = analyzer.analyze(np.zeros(1000, np.float32), sample_rate=SR)
    assert r["status"] == "too_short" and not r["is_crying"]


def test_probabilities_sum_to_one(analyzer):
    r = analyzer.analyze(synthetic_cry(), sample_rate=SR, top_k=len(LABELS))
    assert abs(sum(p["probability"] for p in r["predictions"]) - 1) < 0.01
    assert {p["label"] for p in r["predictions"]} == set(LABELS)


def test_unvalidated_acoustic_model_reports_low_confidence(analyzer):
    """声学含义模型未通过验证时，不能对外宣称高/中置信度。"""
    if analyzer.meaning_validated():
        pytest.skip("模型已通过验证")
    for seed in range(5):
        r = analyzer.analyze(synthetic_cry(seed=seed), sample_rate=SR)
        assert r["confidence"] == "low"
        assert r["meaning_model_validated"] is False
        assert "acoustic(experimental)" in r["meaning_sources"]


@pytest.mark.parametrize("ctx,expected", [
    ({"minutes_since_feed": 200}, "hungry"),
    ({"minutes_since_feed": 10}, "burping"),
    ({"minutes_awake": 150, "age_weeks": 6}, "tired"),
    ({"minutes_since_diaper": 180}, "diaper"),
])
def test_context_drives_ranking(analyzer, ctx, expected):
    for seed in range(3):
        r = analyzer.analyze(synthetic_cry(seed=seed), sample_rate=SR, context=ctx)
        assert r["predictions"][0]["label"] == expected
        assert r["context_reasons"]
        assert "care_context" in r["meaning_sources"]


def test_numpy_requires_sample_rate(analyzer):
    with pytest.raises(ValueError):
        analyzer.analyze(synthetic_cry())


def test_module_level_helpers(cry_wav):
    assert analyze_file(cry_wav)["is_crying"]
    assert analyze(cry_wav.read_bytes())["is_crying"]


def test_custom_threshold():
    strict = Analyzer(cry_threshold=0.999)
    assert not strict.analyze(synthetic_cry(), sample_rate=SR)["is_crying"]
