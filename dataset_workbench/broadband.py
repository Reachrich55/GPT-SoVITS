"""Bounded, model-free hint for persistent, strong, white-like noise at 32 kHz."""

import numpy as np

_WINDOW = 1024  # 32 ms at 32 kHz
_HANN = np.hanning(_WINDOW)
_MAX_WINDOWS = 64
_MIN_ACTIVE = 5
_MIN_POWER = 10 ** (-45 / 10)


def strong_broadband(audio: np.ndarray) -> bool:
    """Screen mono PCM16 or normalized float audio for review.

    A positive result can also reflect sustained sibilance or percussion.
    Band-limited noise and brief events may be missed.
    """
    if not isinstance(audio, np.ndarray) or audio.ndim != 1 or (audio.dtype != np.int16 and audio.dtype.kind != "f"):
        raise ValueError("宽带噪声检查需要单声道 PCM16 或归一化浮点音频")
    count = len(audio) // _WINDOW
    if count < _MIN_ACTIVE:
        return False

    # Fancy indexing copies only the sampled windows, even for a long, read-only master.
    indices = np.linspace(0, count - 1, min(count, _MAX_WINDOWS), dtype=np.intp)
    blocks = audio[: count * _WINDOW].reshape(count, _WINDOW)[indices].astype(np.float64, copy=False)
    if audio.dtype == np.int16:
        blocks /= 32768.0
    elif not np.isfinite(blocks).all() or np.max(np.abs(blocks)) > 1:
        raise ValueError("归一化音频采样值必须介于 -1 到 1")
    blocks -= blocks.mean(axis=1, keepdims=True)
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
