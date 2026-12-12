"""含义映射、文件名解析与照护上下文规则。"""
import pytest

from babycry.context import CareContext, context_weights, wake_window
from babycry.datasets import parse_donateacry_name
from babycry.meanings import CODE_TO_LABEL, DISCLAIMER, LABELS, MEANINGS, describe


def test_required_meanings_covered():
    # 需求中的：饿了、需要安抚、身体不舒服、胀气需要拍嗝
    titles = " ".join(m["title"] + m["group"] for m in MEANINGS.values())
    for kw in ("饿", "安抚", "不舒服", "拍嗝", "胀气", "困", "尿布"):
        assert kw in titles, kw


@pytest.mark.parametrize("label", LABELS)
def test_each_meaning_has_actionable_advice(label):
    d = describe(label)
    assert d["title"] and d["description"] and len(d["advice"]) >= 2


def test_belly_pain_advice_mentions_seeing_doctor():
    assert any("就医" in a for a in MEANINGS["belly_pain"]["advice"])
    assert "就医" in DISCLAIMER


def test_label_vocabulary_matches_babylens_feedback():
    """与 BabyLens quicklog 的反馈词表保持一致。"""
    from babycry.meanings import FEEDBACK_LABELS, FEEDBACK_ONLY_LABELS
    assert set(FEEDBACK_LABELS) == {"hungry", "burping", "belly_pain", "discomfort", "tired",
                                    "diaper", "other", "not_crying"}
    assert not set(FEEDBACK_ONLY_LABELS) & set(LABELS)


def test_unknown_label_raises():
    with pytest.raises(KeyError):
        describe("bored")


@pytest.mark.parametrize("name,label,gender,age", [
    ("02c3b725-26e4-4a2c-9336-04ddc58836d9-1430726196216-1.7-m-04-hu.wav", "hungry", "m", "04"),
    ("0D1AD73E-4C5E-45F3-85C4-9A3CB71E8856-1430742197-1.0-f-26-bu.caf", "burping", "f", "26"),
    ("999bf14b-e417-4b44-b746-9253f81efe38-1430844958178-1.7-m-04-ch.wav", "discomfort", "m", "04"),
])
def test_parse_dataset_filename(name, label, gender, age):
    d = parse_donateacry_name(name)
    assert (d["label"], d["gender"], d["age"]) == (label, gender, age)
    assert d["uuid"] == d["uuid"].lower()


def test_parse_bad_filename():
    with pytest.raises(ValueError):
        parse_donateacry_name("random.wav")


def test_all_codes_map_to_known_labels():
    assert set(CODE_TO_LABEL.values()) <= set(LABELS)


def _top(ctx):
    w, _ = context_weights(CareContext(**ctx))
    return max(w, key=w.get)


def test_context_rules():
    assert _top({"minutes_since_feed": 180}) == "hungry"
    assert _top({"minutes_since_feed": 15}) == "burping"
    assert _top({"minutes_awake": 120, "age_weeks": 4}) == "tired"
    assert _top({"minutes_since_diaper": 180}) == "diaper"


def test_empty_context_is_neutral():
    w, reasons = context_weights(CareContext())
    assert set(w.values()) == {1.0} and reasons == []


def test_wake_window_grows_with_age():
    assert wake_window(2) < wake_window(10) < wake_window(20) < wake_window(40)


def test_context_rejects_unknown_fields():
    with pytest.raises(ValueError):
        CareContext.from_dict({"mood": 3})
