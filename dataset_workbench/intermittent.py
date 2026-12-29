"""Locate intermittent noise in 32 kHz speech using short-time spectral evidence."""

import numpy as np

_FRAME = 512  # 16 ms
_HANN = np.hanning(_FRAME)
_SCALE = 2 / (_FRAME * np.sum(_HANN**2))
MIN_SAMPLES = 8 * _FRAME
MAX_SAMPLES = 32 * 32000


def _successive(mask):
    """Keep members of runs of two or more adjacent observations."""
    pair = mask[1:] & mask[:-1]
    return np.r_[pair, False] | np.r_[False, pair]


def _support(frames, total):
    # 30 bands of 500 Hz, starting at 250 Hz. The reference is local to this clip.
    power = np.abs(np.fft.rfft(frames * _HANN, axis=1)[:, 4:244]) ** 2 * _SCALE
    power = power.reshape(len(frames), 30, 8)
    energy = power.sum(axis=2)
    geometric = np.exp(np.log(power + 1e-18).mean(axis=2))
    flatness = geometric / (power.mean(axis=2) + 1e-18)
    # Require a 10 dB rise above the band floor and reject negligible components.
    floor = np.maximum(10 * np.quantile(energy, 0.20, axis=0), max(total * 10**-4.4, 10**-6.7))
    raised = (flatness >= 0.35) & (energy > floor)

    # Each observation covers three frames. Reject short clicks and rapid level changes.
    lo = np.minimum(np.minimum(energy[:-2], energy[1:-1]), energy[2:])
    hi = np.maximum(np.maximum(energy[:-2], energy[1:-1]), energy[2:])
    support = raised[:-2] & raised[1:-1] & raised[2:] & (lo > 0.18 * hi)
    texture = flatness * energy
    levels = np.minimum(np.minimum(texture[:-2], texture[1:-1]), texture[2:])
    return support, levels


def detect(audio: np.ndarray) -> dict | None:
    """Return a review hint with relative, half-open sample intervals, or None.

    Callers must mark clips outside [MIN_SAMPLES, MAX_SAMPLES] as unchecked.
    Valid inputs are mono PCM16 and normalized floating point. Boundaries have
    16 ms resolution. A narrow or very short disturbance may leave too little evidence.
    """
    if not isinstance(audio, np.ndarray) or audio.ndim != 1 or (audio.dtype != np.int16 and audio.dtype.kind != "f"):
        raise ValueError("间歇噪声检查需要单声道 PCM16 或归一化浮点音频")
    if not MIN_SAMPLES <= len(audio) <= MAX_SAMPLES:
        return None
    if audio.dtype.kind == "f" and (not np.isfinite(audio).all() or np.max(np.abs(audio)) > 1):
        raise ValueError("归一化音频采样值必须介于 -1 到 1")
    count = len(audio) // _FRAME
    frames = audio[: count * _FRAME].reshape(count, _FRAME).astype(np.float64)
    if audio.dtype == np.int16:
        frames /= 32768.0
    clipped = (np.abs(frames) > 0.999).sum(axis=1) > 1
    frames -= frames.mean(axis=1, keepdims=True)
    total = np.mean(frames**2)
    if total < 10**-6.7:
        return None
    support, levels = _support(frames, total)
    bands = support.sum(axis=1)
    low = support[:, :7].sum(axis=1)
    middle = support[:, 7:15].sum(axis=1)
    high = support[:, 18:].sum(axis=1)
    top = support[:, 24:].sum(axis=1)
    lower = levels[:, :8].min(axis=1)
    center = np.median(levels[:, 8:15], axis=1)
    upper = np.median(levels[:, 18:], axis=1)

    # Balance the low and high portions to suppress high-pass fricatives. For
    # band-limited disturbances require extra persistence and a smooth spectral floor.
    broad = (bands >= 12) & (high >= 4) & (top >= 3) & (lower > 0.15 * upper) & (upper > 0.05 * center)
    # One quiet band can hide a strong speech roll-off when the minimum is
    # used alone. Require the two band medians to be within 20 dB on that side.
    low_median = np.median(levels[:, :7], axis=1)
    medium = _successive(
        (low + middle >= 11)
        & (low >= 4)
        & (lower > 0.2 * center)
        & (center > 0.15 * lower)
        & (center > 0.01 * low_median)
        & (high <= 1)
    )
    bottom = levels[:, :6]
    uniform = bottom.max(axis=1) < 6 * bottom.min(axis=1)
    narrow = _successive((support[:, :6].sum(axis=1) >= 5) & uniform) & (high <= 1)
    hit = (broad | medium | narrow) & ~(clipped[:-2] | clipped[1:-1] | clipped[2:])
    if not hit.any():
        return None

    # Expand each three-frame observation and merge overlaps, preserving real gaps.
    covered = np.convolve(hit, np.ones(3, dtype=np.int8)) > 0
    if covered.mean() > 0.70:
        return None
    edges = np.flatnonzero(np.diff(np.r_[False, covered, False])).reshape(-1, 2)
    intervals = [[int(a) * _FRAME, len(audio) if b == count else int(b) * _FRAME] for a, b in edges]
    peak = int(np.argmax(bands * hit))
    threshold = 12 if broad[peak] else 11 if medium[peak] else 5
    value = int(bands[peak])
    return {
        "intervals": intervals,
        "value": value,
        "threshold": threshold,
        "reason": (
            f"疑似间歇噪声 {len(intervals)} 处，最多 {value} 个频带同时高于各自底噪 10 dB"
            f"（对应判据至少 {threshold} 个频带）。气声也可能触发，请试听核对"
        ),
    }
