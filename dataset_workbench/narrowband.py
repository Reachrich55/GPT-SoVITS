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


def _runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def _bounds(a, b, count, samples):
    # Use the central hop of each window. Extend edge detections to the input bounds.
    start = (int(a) + 1) * _HOP if a else 0
    end = (int(b) + 1) * _HOP if b < count else samples
    return [start, end]


def _motion(core, active, contrast, width, min_change):
    # Compare normalized spectra 32 ms apart. A sustained vowel or a group of
    # harmonics can be strong and wide enough, yet repeat the same spectral shape.
    profile = core / (core.sum(axis=1, keepdims=True) + 1e-20)
    change = np.abs(profile[2:] - profile[:-2]).sum(axis=1)
    # Even the harmonics that fail the shape gate can expose a steady pitch.
    salient = active | (contrast >= 10 ** (_PEAK_DB / 10))
    stationary = (change < min_change) & salient[2:] & salient[:-2]
    # Include three neighboring starting positions at each edge in the veto.
    moving = _counts(np.pad(stationary, 3), width + 4) == 0
    varying = np.lib.stride_tricks.sliding_window_view(change, width - 2).max(axis=1) >= 0.60
    return moving & varying


def _candidates(core, floor, anchor, active, contrast):
    # Three supporting windows out of four, or two with twice the dB contrast.
    strong = anchor & (contrast >= 10 ** (_PEAK_DB / 10))
    seed = (_counts(anchor, 4) >= 3) | (_counts(strong, 4) >= 2)
    if not seed.any():
        return seed

    # Allow one weak boundary window, but reject an isolated spike.
    envelope = np.sort(np.lib.stride_tricks.sliding_window_view(floor, 4), axis=1)
    seed &= envelope[:, 1] >= 0.16 * envelope[:, -1]
    seed &= _motion(core, active, contrast, 4, 0.35)
    return seed


def _confirmed(marked, support, contrast, samples):
    """A short, modest resonance must not borrow evidence from another burst."""
    intervals = []
    peak = 0.0
    for a, b in _runs(marked):
        values = contrast[a:b][support[a:b]]
        if len(values) < _MIN_ANCHORS and not np.any(values >= 10 ** (_PEAK_DB / 10)):
            continue
        peak = max(peak, float(values.max()))
        intervals.append(_bounds(a, b, len(marked), samples))
    return intervals, peak


def _localize(intervals, samples, support, contrast, floor, shape, texture, clipped, total):
    """Recover masked parts of recurring bursts only in clips with a confirmed detection."""
    confirmed = np.zeros_like(support)
    for start, end in intervals:
        a = max(0, start // _HOP - 1)
        b = len(confirmed) if end == samples else end // _HOP - 1
        confirmed[a:b] = True

    # The lower quartile within the band is relatively insensitive to isolated harmonics.
    # Only the original high-confidence frames define its typical level. A newly found
    # burst never becomes a reference for another one.
    reference = np.median(floor[confirmed & support])
    relative = floor / reference
    # With a very low in-band floor, a little speech can dominate both sidebands.
    # Relax the local search only after a burst at this level has been confirmed.
    weak = reference * 24 <= total * 0.006
    ceiling, isolation, flatness, max_gap = (6, 0.18, 0.02, 5) if weak else (5, 0.25, 0.03, 3)
    similar = (
        (relative >= 0.20)
        & (relative <= ceiling)
        & (contrast > isolation)
        & (shape > flatness)
        & (texture > 0.001)
        & ~clipped
    )
    marked = confirmed | (np.convolve(similar, np.ones(5, dtype=np.int8), mode="same") >= 2)
    # Bridge 48 ms of masking (80 ms for weak noise), but preserve quiet gaps.
    for a, b in _runs(~marked):
        if a > 0 and b < len(marked) and b - a <= max_gap and np.all(relative[a:b] >= 0.05):
            marked[a:b] = True

    # A separate, weaker interval still needs its own contrast and texture evidence.
    min_shape, min_texture, low, high = (0.056, 0.008, 2, 4) if weak else (0.07, 0.01, 3, 6)
    evidence = similar & (relative >= 0.25) & (relative <= 4) & (shape > min_shape) & (texture > min_texture)
    localized = []
    for a, b in _runs(marked):
        if not confirmed[a:b].any():
            values = contrast[a:b][evidence[a:b]]
            if b - a < 4 or (np.count_nonzero(values > low) < 3 and np.count_nonzero(values >= high) < 2):
                continue
        # The five-frame vote can overhang a quiet boundary by a hop on either side.
        if relative[a] < 0.20:
            a += 1
        if relative[b - 1] < 0.20:
            b -= 1
        localized.append(_bounds(a, b, len(marked), samples))
    return localized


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
    # A voiced resonance can occupy much of the clip power. Require a more
    # isolated band to accept such a strong window as evidence of noise.
    anchor &= (floor * core.shape[1] < total * 0.25) | (contrast >= 10**2.5)
    seed = _candidates(core, floor, anchor, active, contrast)

    # Extend a confirmed region by at most three active steps on either side.
    marked = np.convolve(seed, np.ones(4, dtype=np.int8)) > 0
    support = marked & anchor
    for _ in range(3):
        marked |= active & (np.r_[False, marked[:-1]] | np.r_[marked[1:], False])
    intervals, peak = _confirmed(marked, support, contrast, len(audio))
    rule = f"先找至少有 {_MIN_ANCHORS} 个有效窗或峰值达到 {_PEAK_DB:g} dB 的区间，"
    if not intervals:
        # A weak burst may surface for just a few frames between syllables.
        # Require a flatter, less peaky spectrum than on the normal path.
        weak = active & (floor * core.shape[1] < total * 0.025) & (texture >= 0.065) & (contrast >= 6) & (shape >= 0.15)
        weak &= ~clipped
        seed = _counts(weak, 5) >= 3
        if not seed.any():
            return None
        seed &= _motion(core, active, contrast, 5, 0.50)
        marked = np.convolve(seed, np.ones(5, dtype=np.int8)) > 0
        support = marked & weak
        if not np.any(support & (contrast > 10 ** (_CONTRAST_DB / 10))):
            return None
        intervals = [_bounds(a, b, len(marked), len(audio)) for a, b in _runs(marked)]
        peak = float(contrast[support].max())
        rule = "弱信号先找 5 个窗中至少有 3 个窗呈平坦谱且带内功率突出的区间，"
    intervals = _localize(intervals, len(audio), support, contrast, floor, shape, texture, clipped, total)
    peak_db = 10 * np.log10(peak)
    return {
        "intervals": intervals,
        "value": round(float(peak_db), 2),
        "threshold": _CONTRAST_DB,
        "reason": (
            f"疑似 900–1500 Hz 窄带噪声 {len(intervals)} 处，带内低四分位功率最高比两侧频带高 {peak_db:.1f} dB"
            f"（阈值 {_CONTRAST_DB:g} dB）。{rule}"
            "再按本句相近的带内功率补查其他疑点。"
            "人声共振也可能触发，请试听核对"
        ),
    }
