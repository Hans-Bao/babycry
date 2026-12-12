import io
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from babycry.datasets import data_root  # noqa: E402

SR = 8000


def tone(f0=440.0, sec=2.0, sr=SR, amp=0.3, harmonics=(1.0, 0.5, 0.25)):
    t = np.arange(int(sec * sr)) / sr
    return sum(amp * a * np.sin(2 * np.pi * f0 * (i + 1) * t) for i, a in enumerate(harmonics)).astype(np.float32)


def synthetic_cry(sec=5.0, sr=SR, f0=450.0, seed=0):
    """类哭声：F0≈450 Hz 带颤音和下滑的谐波串，1 秒哭、0.4 秒换气，叠加少量噪声。"""
    rng = np.random.default_rng(seed)
    n = int(sec * sr)
    t = np.arange(n) / sr
    cycle = 1.4
    phase_t = t % cycle
    on = phase_t < 1.0
    f = f0 * (1 + 0.04 * np.sin(2 * np.pi * 6 * t)) * (1.15 - 0.3 * np.clip(phase_t, 0, 1))
    ph = 2 * np.pi * np.cumsum(f) / sr
    x = sum(a * np.sin(k * ph) for k, a in zip((1, 2, 3, 4), (1.0, 0.6, 0.35, 0.2)))
    env = on * np.sin(np.pi * np.clip(phase_t, 0, 1)) ** 0.5
    return (0.25 * x * env + 0.003 * rng.normal(size=n)).astype(np.float32)


def to_wav_bytes(x, sr=SR):
    buf = io.BytesIO()
    wavfile.write(buf, sr, (np.clip(x, -1, 1) * 32767).astype(np.int16))
    return buf.getvalue()


@pytest.fixture
def cry_wav(tmp_path):
    p = tmp_path / "cry.wav"
    p.write_bytes(to_wav_bytes(synthetic_cry()))
    return p


@pytest.fixture
def silence_wav(tmp_path):
    p = tmp_path / "silence.wav"
    p.write_bytes(to_wav_bytes(np.zeros(SR * 3, np.float32)))
    return p


DONATEACRY = data_root() / "donateacry-corpus" / "donateacry_corpus_cleaned_and_updated_data"
ESC50 = data_root() / "esc50" / "esc50.csv"
needs_data = pytest.mark.skipif(not (DONATEACRY.exists() and ESC50.exists()),
                                reason="公开数据集未下载，运行 scripts/download_data.sh")
