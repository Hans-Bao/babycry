"""声学特征提取（仅依赖 numpy / scipy）。

帧级特征：能量、过零率、频谱质心/滚降/平坦度、基频 F0 与浊音度、MFCC。
片段级特征：在"有声帧"上统计均值/方差，并加入哭声节律（每秒哭的次数、
每声持续时长、停顿时长）等与哭声含义相关的描述量。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import dct

from .audio import TARGET_SR

SR = TARGET_SR
FRAME = 256          # 32 ms
HOP = 80             # 10 ms
NFFT = 256
N_MELS = 40
N_MFCC = 13
F0_MIN, F0_MAX = 150.0, 1000.0   # 婴儿哭声 F0 一般 250–700 Hz，留余量
EPS = 1e-10


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10 ** (np.asarray(m) / 2595.0) - 1.0)


def mel_filterbank(n_mels=N_MELS, nfft=NFFT, sr=SR, fmin=50.0, fmax=None):
    fmax = fmax or sr / 2
    mels = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    bins = np.floor((nfft + 1) * _mel_to_hz(mels) / sr).astype(int)
    fb = np.zeros((n_mels, nfft // 2 + 1))
    for i in range(1, n_mels + 1):
        l, c, r = bins[i - 1], bins[i], bins[i + 1]
        c = max(c, l + 1)
        r = max(r, c + 1)
        fb[i - 1, l:c] = (np.arange(l, c) - l) / (c - l)
        fb[i - 1, c:r] = (r - np.arange(c, r)) / (r - c)
    return fb


_FB = mel_filterbank()
_WIN = np.hanning(FRAME).astype(np.float32)
_FREQS = np.fft.rfftfreq(NFFT, 1.0 / SR)


def frame_signal(x: np.ndarray) -> np.ndarray:
    if len(x) < FRAME:
        x = np.pad(x, (0, FRAME - len(x)))
    n = 1 + (len(x) - FRAME) // HOP
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]
    return x[idx]


@dataclass
class FrameFeatures:
    rms_db: np.ndarray
    zcr: np.ndarray
    centroid: np.ndarray
    rolloff: np.ndarray
    flatness: np.ndarray
    hf_ratio: np.ndarray       # >2 kHz 能量占比
    f0: np.ndarray             # Hz，非浊音帧为 0
    voicing: np.ndarray        # 归一化自相关峰值 0..1
    mfcc: np.ndarray           # (n_frames, N_MFCC)

    @property
    def n(self) -> int:
        return len(self.rms_db)


def frame_features(x: np.ndarray) -> FrameFeatures:
    frames = frame_signal(np.asarray(x, dtype=np.float32))
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + EPS)
    rms_db = 20 * np.log10(rms + EPS)
    signs = np.signbit(frames)
    zcr = np.mean(signs[:, 1:] != signs[:, :-1], axis=1)

    spec = np.abs(np.fft.rfft(frames * _WIN, n=NFFT)) ** 2
    psum = spec.sum(axis=1) + EPS
    centroid = (spec * _FREQS).sum(axis=1) / psum
    cum = np.cumsum(spec, axis=1)
    rolloff = _FREQS[np.argmax(cum >= 0.85 * cum[:, -1:], axis=1)]
    flatness = np.exp(np.mean(np.log(spec + EPS), axis=1)) / (np.mean(spec, axis=1) + EPS)
    hf_ratio = spec[:, _FREQS >= 2000].sum(axis=1) / psum

    mel = np.log(spec @ _FB.T + EPS)
    mfcc = dct(mel, type=2, axis=1, norm="ortho")[:, :N_MFCC]

    # F0：归一化自相关（FFT 实现）
    fr = frames - frames.mean(axis=1, keepdims=True)
    ac = np.fft.irfft(np.abs(np.fft.rfft(fr, n=2 * FRAME)) ** 2)[:, :FRAME]
    ac = ac / (ac[:, :1] + EPS)
    lag_min, lag_max = int(SR / F0_MAX), int(SR / F0_MIN)
    seg = ac[:, lag_min:lag_max + 1]
    peak_idx = np.argmax(seg, axis=1)
    voicing = np.clip(seg[np.arange(len(seg)), peak_idx], 0, 1)
    lag = peak_idx + lag_min
    # 抛物线插值细化
    i = np.clip(lag, 1, FRAME - 2)
    a, b, c = ac[np.arange(len(ac)), i - 1], ac[np.arange(len(ac)), i], ac[np.arange(len(ac)), i + 1]
    denom = a - 2 * b + c
    shift = np.where(np.abs(denom) > EPS, 0.5 * (a - c) / np.where(np.abs(denom) > EPS, denom, 1), 0)
    f0 = SR / (lag + np.clip(shift, -0.5, 0.5))
    f0 = np.where(voicing >= 0.45, f0, 0.0)

    return FrameFeatures(rms_db, zcr, centroid, rolloff, flatness, hf_ratio, f0, voicing, mfcc)


def active_mask(ff: FrameFeatures, rel_db: float = 12.0, abs_floor_db: float = -55.0) -> np.ndarray:
    """有声帧：比噪声底（10 分位）高 rel_db，且高于绝对下限。"""
    if ff.n == 0:
        return np.zeros(0, bool)
    floor = np.percentile(ff.rms_db, 10)
    peak = np.percentile(ff.rms_db, 98)
    thr = max(floor + rel_db, peak - 35.0, abs_floor_db)
    return ff.rms_db >= thr


def _segments(mask: np.ndarray, min_len: int = 5, merge_gap: int = 5):
    """把布尔帧序列合并为 (start, end) 段（帧索引），合并短间隙、丢弃过短段。"""
    segs = []
    start = None
    for i, m in enumerate(np.append(mask, False)):
        if m and start is None:
            start = i
        elif not m and start is not None:
            segs.append([start, i])
            start = None
    merged = []
    for s in segs:
        if merged and s[0] - merged[-1][1] <= merge_gap:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    return [tuple(s) for s in merged if s[1] - s[0] >= min_len]


def _stats(v: np.ndarray, prefix: str, out: dict):
    if v.size == 0:
        v = np.zeros(1)
    out[f"{prefix}_mean"] = float(np.mean(v))
    out[f"{prefix}_std"] = float(np.std(v))


def clip_features(x: np.ndarray, ff: FrameFeatures | None = None) -> dict:
    """片段级特征字典（键顺序固定，可直接转向量）。"""
    ff = ff or frame_features(x)
    act = active_mask(ff)
    if act.sum() < 3:
        act = np.ones(ff.n, bool)
    dur = max(len(x) / SR, 1e-3)
    out: dict[str, float] = {}

    out["active_ratio"] = float(act.mean())
    voiced = act & (ff.f0 > 0)
    out["voiced_ratio"] = float(voiced.sum() / max(act.sum(), 1))
    f0v = ff.f0[voiced]
    _stats(f0v, "f0", out)
    out["f0_p10"] = float(np.percentile(f0v, 10)) if f0v.size else 0.0
    out["f0_p90"] = float(np.percentile(f0v, 90)) if f0v.size else 0.0
    df0 = np.abs(np.diff(ff.f0))[voiced[1:] & voiced[:-1]]
    out["f0_jitter"] = float(np.mean(df0 / (ff.f0[1:][voiced[1:] & voiced[:-1]] + EPS))) if df0.size else 0.0
    _stats(ff.voicing[act], "voicing", out)

    rd = ff.rms_db[act]
    _stats(rd - ff.rms_db.max(), "rms_rel", out)
    out["dyn_range_db"] = float(np.percentile(ff.rms_db, 95) - np.percentile(ff.rms_db, 5))
    for name in ("zcr", "centroid", "rolloff", "flatness", "hf_ratio"):
        _stats(getattr(ff, name)[act], name, out)

    # 节律：哭声段（每一声）
    segs = _segments(act)
    seg_lens = np.array([(e - s) * HOP / SR for s, e in segs]) if segs else np.zeros(0)
    gaps = np.array([(segs[i + 1][0] - segs[i][1]) * HOP / SR for i in range(len(segs) - 1)]) if len(segs) > 1 else np.zeros(0)
    out["bursts_per_sec"] = float(len(segs) / dur)
    out["burst_len_mean"] = float(seg_lens.mean()) if seg_lens.size else 0.0
    out["burst_len_std"] = float(seg_lens.std()) if seg_lens.size else 0.0
    out["gap_len_mean"] = float(gaps.mean()) if gaps.size else 0.0
    out["gap_len_std"] = float(gaps.std()) if gaps.size else 0.0

    mf = ff.mfcc[act]
    dmf = np.diff(ff.mfcc, axis=0)[act[1:]] if ff.n > 1 else np.zeros((1, N_MFCC))
    for k in range(N_MFCC):
        out[f"mfcc{k}_mean"] = float(mf[:, k].mean())
        out[f"mfcc{k}_std"] = float(mf[:, k].std())
        out[f"dmfcc{k}_std"] = float(dmf[:, k].std()) if len(dmf) else 0.0
    return out


FEATURE_NAMES = list(clip_features(np.random.default_rng(0).normal(0, 0.1, SR).astype(np.float32)).keys())


def feature_vector(x: np.ndarray) -> np.ndarray:
    d = clip_features(x)
    return np.array([d[k] for k in FEATURE_NAMES], dtype=np.float64)
