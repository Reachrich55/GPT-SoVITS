"""T7 short-clip rechecks. All derived audio and enrollment data stay local to one verify call."""

import numpy as np

from . import broadband, speaker

MAX_DEFICIT = 0.20
RATES = ((96, 95), (104, 105))


def _noisy_copy(clip, index):
    # Bound additional CPU time on long references. Use the same noise level
    # for all clips, independent of any guessed playback speed or speaker.
    duration = min(len(clip), 4 * speaker.RATE)
    offset = (len(clip) - duration) // 2
    samples = clip[offset : offset + duration].astype(np.float64)
    samples -= samples.mean()
    if np.std(samples) < 32768 * 10 ** (-60 / 20):
        return None
    white = np.random.default_rng(23489 + index).standard_normal(duration)
    samples += white * (np.linalg.norm(samples) / (10 * np.linalg.norm(white)))
    samples *= min(1.0, 30000 / np.max(np.abs(samples)))
    return np.rint(samples).astype("<i2")


def _consensus(pair, center, refs, threshold):
    # No threshold discount. Both rates must pass the center. At least one
    # must pass every enrollment on its own, as must the pooled embedding.
    if np.any(pair @ center < threshold):
        return None
    if not np.any(np.all(pair @ refs.T >= threshold, axis=1)):
        return None
    combined = speaker._unit(pair.sum(axis=0))
    if np.any(refs @ combined < threshold):
        return None
    score = float(np.clip(combined @ center, -1, 1))
    return score if score >= threshold else None


class AdaptiveEnrollment:
    max_deficit = MAX_DEFICIT

    def __init__(self, engine, clips, target, references, threshold, checkpoint):
        self.engine = engine
        self.clips = clips
        self.target = target
        self.references = references
        self.threshold = threshold
        self.checkpoint = checkpoint
        self.attempted = False
        self.failed = False
        self.mixed = None

    def _build(self, row):
        views = []
        for i, (clip, clean) in enumerate(zip(self.clips, self.references, strict=True)):
            self.checkpoint()
            samples = _noisy_copy(clip, i)
            if samples is None:
                return None
            self.checkpoint()
            row["robust_attempts"] += 1
            row["adaptive_reference_attempts"] += 1
            augmented = speaker._embed(self.engine, samples)
            self.checkpoint()
            if augmented @ clean < self.threshold:
                return None
            views.append(speaker._unit(clean + augmented))
        mixed = np.stack(views)
        if np.any((mixed @ mixed.T)[np.triu_indices(len(mixed), 1)] < self.threshold):
            return None
        return speaker._unit(mixed.mean(axis=0)), mixed

    def _profile(self, row):
        # No global cache. An unsuitable or failed reference is not retried
        # for every sentence, nor are partial enrollments ever returned.
        if self.failed:
            raise ValueError("本次参考音增强失败")
        if not self.attempted:
            self.attempted = True
            self.failed = True
            self.mixed = self._build(row)
            self.failed = False
        return self.mixed

    def recheck(self, row, clip, variant):
        # This floor only controls additional work. A single high score can
        # never reverse the verdict, even if both directions are plausible.
        floor = self.threshold - speaker.REVIEW_MARGIN
        for first, second in RATES:
            a = variant(first)
            if a @ self.target < floor:
                continue
            b = variant(second)
            if b @ self.target < floor:
                break
            pair = np.stack((a, b))
            score = _consensus(pair, self.target, self.references, self.threshold)
            if score is not None:
                row["adaptive_profile"] = "clean"
                return score, [first, second]
            self.checkpoint()
            if broadband.weak_noise(clip) is not None:
                profile = self._profile(row)
                if profile is not None:
                    score = _consensus(pair, *profile, self.threshold)
                    # An augmented reference must not promote a borderline
                    # match. Retain the T6 confirmation margin for this path.
                    if score is not None and score > self.threshold + speaker.REVIEW_MARGIN + 1e-12:
                        row["adaptive_profile"] = "mixed"
                        return score, [first, second]
            break
        return None, []
