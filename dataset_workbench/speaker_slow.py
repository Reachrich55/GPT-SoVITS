"""Conservative speed compensation for 0.5 to <0.6 s noise-masked speech."""

import numpy as np

from . import speaker
from .speaker_adaptive import AdaptiveEnrollment, _consensus
from .speaker_enhanced import EnhancedEnrollment, _persistent_hiss

_REFERENCE_SNR = 9
_MIN_SCORE = 0.60


def _masked(clip, index):
    # Work on an independent, bounded center excerpt. No query audio is
    # mixed into the reference, even when enrollment contains long pauses.
    length = min(len(clip), 4 * speaker.RATE)
    start = (len(clip) - length) // 2
    pcm = clip[start : start + length].astype(np.float64)
    pcm -= pcm.mean()
    if np.std(pcm) < 32768 * 10 ** (-60 / 20):
        return None
    noise = np.random.default_rng(23489 + index).standard_normal(length)
    pcm += noise * (np.linalg.norm(pcm) / np.linalg.norm(noise)) * 10 ** (-_REFERENCE_SNR / 20)
    pcm *= min(1.0, 30000 / np.max(np.abs(pcm)))
    return np.rint(pcm).astype("<i2")


class _MaskedReferences(AdaptiveEnrollment):
    """Separate from T7's 20 dB profile. Reuse its single-attempt lifecycle."""

    def _build(self, row):
        views = []
        for index, (clip, clean) in enumerate(zip(self.clips, self.references, strict=True)):
            self.checkpoint()
            pcm = _masked(clip, index)
            if pcm is None:
                return None
            self.checkpoint()
            row["robust_attempts"] += 1
            row["adaptive_reference_attempts"] += 1
            noisy = speaker._embed(self.engine, pcm)
            self.checkpoint()
            if noisy @ clean < self.threshold:
                return None
            views.append(speaker._unit(clean + 3 * noisy))
        refs = np.stack(views)
        if np.any((refs @ refs.T)[np.triu_indices(len(refs), 1)] < self.threshold):
            return None
        return speaker._unit(refs.mean(axis=0)), refs


class SlowEnrollment(EnhancedEnrollment):
    def __init__(self, *args):
        super().__init__(*args)
        self.masked = _MaskedReferences(*args)

    def recheck(self, row, clip, variant):
        if len(clip) >= 3 * speaker.RATE // 5:
            return super().recheck(row, clip, variant)
        views = {}

        def cached(rate):
            if rate not in views:
                views[rate] = variant(rate)
            return views[rate]

        original = super().recheck(row, clip, cached)
        if original[1] or 104 not in views or not 0 < self.threshold < 1:
            return original
        # Use the upward probe already computed by T8. Do not search both
        # directions again or infer the actual speed of the recording.
        floor = max(0.45, self.threshold - 0.15)
        upward = views[104] @ self.target
        if upward < floor - 0.05 or upward - views[96] @ self.target < speaker.REVIEW_MARGIN:
            return original
        if not _persistent_hiss(clip):
            return original

        before = row["robust_attempts"]
        try:
            fast = cached(107)
            if fast @ self.target < floor:
                return original
            for other in (104, 106):
                side = cached(other)
                if side @ self.target < floor or max(fast @ self.target, side @ self.target) < floor + 0.05:
                    continue
                profile = self.masked._profile(row)
                if profile is None or fast @ profile[0] < self.threshold:
                    break
                pair = np.stack((side, fast))
                score = _consensus(pair, *profile, self.threshold)
                # Neighboring speeds share more evidence than the wider
                # 104/107 pair. Require the stricter preset for that case.
                minimum = speaker.MANDARIN_THRESHOLD if other == 106 else _MIN_SCORE
                if score is not None and score > max(self.threshold, minimum) + 1e-12:
                    row["adaptive_profile"] = "slow"
                    return score, [other, 107]
        finally:
            row["slow_attempts"] = row["robust_attempts"] - before
        return original
