"""Locate intermittent, noise-like energy near 900–1500 Hz in 32 kHz speech."""

import numpy as np

from .intermittent import MAX_SAMPLES, MIN_SAMPLES

_FRAME = 1536  # 48 ms
_HOP = 512  # 16 ms
_HANN = np.hanning(_FRAME)
_SCALE = 2 / (_FRAME * np.sum(_HANN**2))
_CONTRAST_DB = 10.0
_PEAK_DB = 20.0
_MIN_ANCHORS = 6


def _counts(mask, width):
    return np.convolve(mask, np.ones(width, dtype=np.int8), mode="valid")


def _candidates(core, floor, anchor, active, contrast):
    # Three supporting windows out of four, or two with twice the dB contrast.
    strong = anchor & (contrast >= 10 ** (_PEAK_DB / 10))
    seed = (_counts(anchor, 4) >= 3) | (_counts(strong, 4) >= 2)
    if not seed.any():
        return seed

    # Allow one weak boundary window, but reject an isolated spike.
    envelope = np.sort(np.lib.stride_tricks.sliding_window_view(floor, 4), axis=1)
    seed &= envelope[:, 1] >= 0.16 * envelope[:, -1]
    # Compare normalized spectra 32 ms apart. A sustained vowel or a group of
    # harmonics can be strong and wide enough, yet repeat the same spectral shape.
    profile = core / (core.sum(axis=1, keepdims=True) + 1e-20)
    change = np.abs(profile[2:] - profile[:-2]).sum(axis=1)
    seed &= np.maximum(change[:-1], change[1:]) >= 0.60
    stationary = (change < 0.35) & active[2:] & active[:-2]
    seed &= _counts(np.pad(stationary, 3), 8) == 0
    return seed


def _confirmed(marked, support, contrast, samples):
    """A short, modest resonance must not borrow evidence from another burst."""
    edges = np.flatnonzero(np.diff(np.r_[False, marked, False])).reshape(-1, 2)
    intervals = []
    peak = 0.0
    for a, b in edges:
        values = contrast[a:b][support[a:b]]
        if len(values) < _MIN_ANCHORS and not np.any(values >= 10 ** (_PEAK_DB / 10)):
            continue
        peak = max(peak, float(values.max()))
        # Use the central hop of each window. Extend edge detections to the input bounds.
        start = (int(a) + 1) * _HOP if a else 0
        end = (int(b) + 1) * _HOP if b < len(marked) else samples
        intervals.append([start, end])
    return intervals, peak


def detect(audio: np.ndarray) -> dict | None:
    """Return review evidence and relative half-open sample ranges, or None.

    Use the same length limits as the general intermittent detector. Mark clips
    outside those limits unchecked. Very brief or heavily masked bursts may be missed.
    """
    if not isinstance(audio, np.ndarray) or audio.ndim != 1 or (audio.dtype != np.int16 and audio.dtype.kind != "f"):
        raise ValueError("窄带噪声检查需要单声道 PCM16 或归一化浮点音频")
    if not MIN_SAMPLES <= len(audio) <= MAX_SAMPLES:
        return None
    samples = audio.astype(np.float64, copy=False)
    if audio.dtype == np.int16:
        samples /= 32768.0
    elif not np.isfinite(samples).all() or np.max(np.abs(samples)) > 1:
        raise ValueError("归一化音频采样值必须介于 -1 到 1")

    total = np.mean(samples**2)
    if total < 10**-6.5:
        return None
    frames = np.lib.stride_tricks.sliding_window_view(samples, _FRAME)[::_HOP]
    power = np.abs(np.fft.rfft(frames * _HANN, axis=1)[:, :92]) ** 2 * _SCALE
    # At 20.83 Hz per bin, leave guards at the edges. Lower quartiles reduce
    # the influence of pitch harmonics in both the target and reference bands.
    core = power[:, 46:70]  # 958–1438 Hz
    floor, upper = np.quantile(core, (0.25, 0.75), axis=1)
    left = np.quantile(power[:, 24:42], 0.25, axis=1)  # 500–854 Hz
    right = np.quantile(power[:, 74:92], 0.25, axis=1)  # 1542–1896 Hz
    contrast = floor / np.maximum(np.maximum(left, right), 1e-18)
    minimum = max(np.quantile(floor, 0.20) * 10, total * 10**-3.8 / 24, 10**-6.5 / 24)
    shape = floor / np.maximum(upper, 1e-20)
    active = (floor > minimum) & (contrast > 4) & (shape > 0.03)
    if not active.any():
        return None
    texture = floor / np.maximum(core.max(axis=1), 1e-18)
    clipped = (np.abs(frames) > 0.999).sum(axis=1) > 1
    anchor = active & (contrast > 10 ** (_CONTRAST_DB / 10)) & (shape > 0.085) & (texture > 0.018) & ~clipped
    seed = _candidates(core, floor, anchor, active, contrast)
    if not seed.any():
        return None

    # Extend a confirmed region by at most three active steps on either side.
    marked = np.convolve(seed, np.ones(4, dtype=np.int8)) > 0
    support = marked & anchor
    for _ in range(3):
        marked |= active & (np.r_[False, marked[:-1]] | np.r_[marked[1:], False])
    intervals, peak = _confirmed(marked, support, contrast, len(audio))
    if not intervals:
        return None
    peak_db = 10 * np.log10(peak)
    return {
        "intervals": intervals,
        "value": round(float(peak_db), 2),
        "threshold": _CONTRAST_DB,
        "reason": (
            f"疑似 900–1500 Hz 窄带噪声 {len(intervals)} 处，带内低四分位功率最高比两侧频带高 {peak_db:.1f} dB"
            f"（阈值 {_CONTRAST_DB:g} dB）。每处至少有 {_MIN_ANCHORS} 个有效窗或峰值达到 {_PEAK_DB:g} dB。"
            "人声共振也可能触发，请试听核对"
        ),
    }
