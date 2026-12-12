"""特征提取单元测试（合成信号，无需数据集）。"""
import numpy as np
import pytest

from babycry import features as F
from babycry.audio import load, prepare
from conftest import SR, synthetic_cry, to_wav_bytes, tone


@pytest.mark.parametrize("f0", [250, 350, 450, 600, 800])
def test_pitch_tracking_accuracy(f0):
    ff = F.frame_features(tone(f0))
    est = np.median(ff.f0[ff.f0 > 0])
    assert abs(est - f0) / f0 < 0.02


def test_unvoiced_noise_has_little_pitch():
    x = np.random.default_rng(0).normal(0, 0.1, SR * 2).astype(np.float32)
    ff = F.frame_features(x)
    assert (ff.f0 > 0).mean() < 0.1


def test_feature_vector_shape_and_finite():
    for x in (synthetic_cry(), np.zeros(SR * 2, np.float32), tone(300, 0.6)):
        v = F.feature_vector(x)
        assert v.shape == (len(F.FEATURE_NAMES),)
        assert np.all(np.isfinite(v))


def test_rhythm_features_count_cry_bursts():
    d = F.clip_features(synthetic_cry(sec=7.0))  # 1.4 s 周期 → 约 5 声
    assert 4 <= d["bursts_per_sec"] * 7 <= 6
    assert 0.6 <= d["burst_len_mean"] <= 1.1
    assert 300 <= d["f0_mean"] <= 600


def test_short_input_does_not_crash():
    v = F.feature_vector(np.zeros(100, np.float32))
    assert np.all(np.isfinite(v))


def test_load_resamples_and_downmixes(tmp_path):
    from scipy.io import wavfile
    x = tone(440, 1.0, sr=44100)
    stereo = np.stack([x, x], axis=1)
    p = tmp_path / "s.wav"
    wavfile.write(p, 44100, (stereo * 32767).astype(np.int16))
    y = load(p)
    assert abs(len(y) - SR) <= 2
    ff = F.frame_features(y)
    assert abs(np.median(ff.f0[ff.f0 > 0]) - 440) < 10


def test_load_from_bytes_matches_path(tmp_path):
    b = to_wav_bytes(synthetic_cry())
    p = tmp_path / "c.wav"
    p.write_bytes(b)
    np.testing.assert_allclose(load(b), load(p))


def test_prepare_removes_dc():
    y = prepare(np.full(SR, 0.5, np.float32) + tone(400, 1.0), SR)
    assert abs(y.mean()) < 1e-3


def test_load_rejects_non_audio():
    with pytest.raises(ValueError):
        load(b"this is not audio")
