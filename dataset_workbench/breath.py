"""Conservative review of high-frequency noise whose envelope follows speech."""

import numpy as np

_FRAME = 512
_HANN = np.hanning(_FRAME)


def coupled(audio: np.ndarray) -> dict | None:
    """Return evidence for discounting a breath-like candidate, never an audio edit.

    Called only for bounded mono PCM16 segments with an existing weak-floor or
    intermittent hint. A separate narrowband alert must never be discounted here.
    """
    count = len(audio) // _FRAME
    if count < 24 or count > 2000:
        return None
    blocks = audio[: count * _FRAME].reshape(count, _FRAME).astype(np.float64) / 32768.0
    blocks -= blocks.mean(axis=1, keepdims=True)
    power = np.abs(np.fft.rfft(blocks * _HANN, axis=1)) ** 2

    # 125–1812.5 Hz, 4–10 kHz and 11.25–15.25 kHz at 62.5 Hz per bin.
    voice = power[:, 2:29].sum(axis=1)
    active = voice > 0.01 * voice.mean()
    if active.sum() < 18:
        return None
    low = 10 * np.log10(voice[active] + 1e-14)
    lower, upper = np.quantile(low, (0.20, 0.80))
    dynamic = upper - lower
    if dynamic < 4:
        return None

    high = 10 * np.log10(power[:, 64:160].sum(axis=1) + 1e-14)
    hiss = high[active]
    p20, ratio, p80 = np.quantile(hiss - low, (0.20, 0.50, 0.80))
    if not -22 <= ratio <= 0 or p80 - p20 > 5:
        return None
    loud, quiet = low >= upper, low <= lower
    tracking = (np.median(hiss[loud]) - np.median(hiss[quiet])) / (np.median(low[loud]) - np.median(low[quiet]))
    if not 0.55 <= tracking <= 1.45:
        return None

    # With less loudness variation the two level groups alone are
    # inconclusive. Require close agreement across the full envelope.
    extra = {}
    if dynamic < 6:
        if len(low) < 32 or p80 - p20 > 3:
            return None
        x = low - low.mean()
        y = hiss - hiss.mean()
        norm = np.linalg.norm(x) * np.linalg.norm(y)
        if norm <= 1e-12 or x @ y < 0.9 * norm:
            return None
        extra = {
            "dynamic_db": round(float(dynamic), 2),
            "envelope_correlation": round(float(x @ y / norm), 3),
        }

    # Protect independent wideband bursts (including those in speech gaps).
    top = 10 * np.log10(power[:, 180:244].sum(axis=1) + 1e-14)
    distinct = (top > high - 12) & (top > np.median(hiss) - 22)
    if (distinct[:-2] & distinct[1:-1] & distinct[2:]).any():
        return None

    return {
        "reason": "高频能量随人声同步起伏，可能是气声。已保留原始疑点供抽听，不计入噪声风险。",
        "active_frames": int(active.sum()),
        "tracking": round(float(tracking), 3),
        "median_ratio_db": round(float(ratio), 2),
        "spread_db": round(float(p80 - p20), 2),
        **extra,
    }
