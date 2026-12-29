"""Bounded, model-free checks for persistent noise at 32 kHz."""

import numpy as np

_WINDOW = 1024  # 32 ms at 32 kHz
_HANN = np.hanning(_WINDOW)
_MAX_WINDOWS = 64
_MIN_ACTIVE = 5
_MIN_POWER = 10 ** (-45 / 10)
_MIN_FLOOR_WINDOWS = 16
_MIN_RELATIVE_DB = -32.0
_MIN_ABSOLUTE_DBFS = -65.0
_POWER_SCALE = 2.0 / (_WINDOW * np.sum(_HANN**2))


def _sample_windows(audio: np.ndarray, minimum: int) -> np.ndarray | None:
    if not isinstance(audio, np.ndarray) or audio.ndim != 1 or (audio.dtype != np.int16 and audio.dtype.kind != "f"):
        raise ValueError("宽带噪声检查需要单声道 PCM16 或归一化浮点音频")
    count = len(audio) // _WINDOW
    if count < minimum:
        return None

    # Fancy indexing copies only the sampled windows, even for a long, read-only master.
    indices = np.linspace(0, count - 1, min(count, _MAX_WINDOWS), dtype=np.intp)
    blocks = audio[: count * _WINDOW].reshape(count, _WINDOW)[indices].astype(np.float64, copy=False)
    if audio.dtype == np.int16:
        blocks /= 32768.0
    elif not np.isfinite(blocks).all() or np.max(np.abs(blocks)) > 1:
        raise ValueError("归一化音频采样值必须介于 -1 到 1")
    blocks -= blocks.mean(axis=1, keepdims=True)
    return blocks


def strong_broadband(audio: np.ndarray) -> bool:
    """Screen mono PCM16 or normalized float audio for review.

    A positive result can also reflect sustained sibilance or percussion.
    Band-limited noise and brief events may be missed.
    """
    blocks = _sample_windows(audio, _MIN_ACTIVE)
    if blocks is None:
        return False
    active = blocks[np.mean(blocks**2, axis=1) > _MIN_POWER]
    if len(active) < _MIN_ACTIVE:
        return False

    # At 31.25 Hz per bin, compare the 8–15 kHz band with the full 187.5 Hz–15 kHz band.
    power = np.abs(np.fft.rfft(active * _HANN, axis=1)[:, 6:480]) ** 2
    total = power.sum(axis=1)
    geometric = np.exp(np.log(power + 1e-18).mean(axis=1))
    # Cross-multiply the flatness and high-band ratios to avoid dividing by zero.
    flat = geometric >= 0.35 * power.mean(axis=1)
    high = power[:, 250:].sum(axis=1) >= 0.20 * total
    return 2 * np.count_nonzero((total > 0) & flat & high) >= len(active)


def weak_noise(audio: np.ndarray) -> dict | None:
    """Flag persistent noise-like energy without assuming silent gaps or a specific bandwidth.

    The relative floor is a screening statistic. Actual SNR cannot be recovered from
    this measurement. Long fricatives can trigger it and intermittent noise may escape.
    """
    blocks = _sample_windows(audio, _MIN_FLOOR_WINDOWS)
    if blocks is None:
        return None
    total = np.mean(blocks**2)
    if total < 10 ** (_MIN_ABSOLUTE_DBFS / 10):
        return None

    # 30 bands of 500 Hz, from 250 to 15250 Hz. Scale the one-sided spectrum
    # by the Hann window energy so the band powers are comparable with mean square.
    power = np.abs(np.fft.rfft(blocks * _HANN, axis=1)[:, 8:488]) ** 2 * _POWER_SCALE
    power = power.reshape(len(blocks), 30, 16)
    bands = power.sum(axis=2)
    low, typical = np.quantile(bands, (0.20, 0.50), axis=0)
    # Require a persistent floor, even during softer speech. Ignore negligible bands.
    persistent = (low >= 0.20 * typical) & (low >= total * 10 ** (-52 / 10))
    if not (persistent[:-1] & persistent[1:]).any():
        return None

    flatness = np.exp(np.log(power + 1e-18).mean(axis=2)) / (power.mean(axis=2) + 1e-18)
    # Dense stationary harmonics may also look flat. Compare the normalized
    # distribution inside each band between successive sampled windows.
    shape = power / (bands[:, :, None] + 1e-18)
    change = np.abs(np.diff(shape, axis=0)).sum(axis=2)
    support = persistent & (np.median(flatness, axis=0) >= 0.36) & (np.median(change, axis=0) >= 0.50)
    if not (support[:-1] & support[1:]).any():
        return None
    floor = low[support].sum()
    absolute = 10 * np.log10(floor)
    relative = 10 * np.log10(floor / total)
    if absolute < _MIN_ABSOLUTE_DBFS or relative < _MIN_RELATIVE_DB:
        return None

    count = int(support.sum())
    return {
        "value": round(float(relative), 2),
        "threshold": _MIN_RELATIVE_DB,
        "floor_dbfs": round(float(absolute), 2),
        "min_dbfs": _MIN_ABSOLUTE_DBFS,
        "bands": count,
        "windows": len(blocks),
        "reason": (
            f"疑似持续底噪，{count} 个频带呈噪声特征，低分位能量相对段均能量 {relative:.1f} dB"
            f"（阈值 ≥ {_MIN_RELATIVE_DB:g} dB），请试听核对"
        ),
    }
