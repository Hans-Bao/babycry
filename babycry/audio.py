"""音频读取与预处理：统一为单声道、8 kHz、float32 [-1, 1]。"""
from __future__ import annotations

import io
from math import gcd

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

TARGET_SR = 8000


def _to_float(x: np.ndarray) -> np.ndarray:
    if x.dtype.kind == "f":
        return x.astype(np.float32)
    if x.dtype == np.uint8:
        return ((x.astype(np.float32) - 128.0) / 128.0)
    info = np.iinfo(x.dtype)
    return (x.astype(np.float32) / max(abs(info.min), info.max))


def resample(x: np.ndarray, sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    if sr == target_sr:
        return x.astype(np.float32)
    g = gcd(int(sr), int(target_sr))
    return resample_poly(x, target_sr // g, sr // g).astype(np.float32)


def prepare(x: np.ndarray, sr: int) -> np.ndarray:
    """单声道 + 重采样 + 去直流。"""
    x = np.asarray(x)
    if x.ndim == 2:
        # (n, ch) 或 (ch, n)，取较短维度作为通道
        x = x.mean(axis=1) if x.shape[0] >= x.shape[1] else x.mean(axis=0)
    x = _to_float(x) if x.dtype.kind != "f" else x.astype(np.float32)
    x = resample(x, sr)
    return (x - x.mean()).astype(np.float32) if x.size else x


def load(source) -> np.ndarray:
    """读取 WAV（路径、bytes 或文件对象），返回 8 kHz 单声道 float32。

    非 WAV 格式（m4a/3gp/caf 等）若安装了 soundfile 会尝试使用它。
    """
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    try:
        sr, x = wavfile.read(source)
    except ValueError:
        try:
            import soundfile as sf  # 可选依赖
        except ImportError as e:  # pragma: no cover
            raise ValueError("仅支持 WAV；其他格式请安装 soundfile 或先转码") from e
        if hasattr(source, "seek"):
            source.seek(0)
        try:
            x, sr = sf.read(source, dtype="float32", always_2d=False)
        except Exception as e:  # soundfile 的各类格式错误统一为 ValueError
            raise ValueError(f"无法识别的音频格式: {e}") from e
    return prepare(x, sr)
