"""Bounded, opt-in checks for noise-masked short clips and unstable positive matches."""

import numpy as np

from . import speaker
from .speaker_adaptive import RATES, AdaptiveEnrollment, _consensus

_FRAME = 512
_WINDOW = np.hanning(_FRAME)


def _persistent_hiss(clip):
    """Require a sustained, spectrally flat upper band. This is not an SNR estimate.

    16 ms windows work down to the verifier's 500 ms limit. Never pad the
    query, or change the separate duration requirements of the QC detectors.
    """
    blocks = clip[: len(clip) // _FRAME * _FRAME].reshape(-1, _FRAME).astype(np.float64)
    blocks -= blocks.mean(axis=1, keepdims=True)
    power = np.abs(np.fft.rfft(blocks * _WINDOW, axis=1)) ** 2
    high = power[:, 96:192]  # 6–12 kHz at 32 kHz
    floor = np.quantile(high.sum(axis=1), 0.25)
    if floor <= 0.001 * np.mean(power.sum(axis=1)):
        return False
    flatness = np.exp(np.mean(np.log(high + 1e-12), axis=1)) / (high.mean(axis=1) + 1e-12)
    return bool(np.median(flatness) >= 0.35)


class EnhancedEnrollment(AdaptiveEnrollment):
    def confirm_match(self, row, clip):
        """Require stability only in the review band. Never promote a low score here."""
        # Do not veto an original match that already clears the stricter
        # calibration preset. A small speed change can destabilize true
        # short matches even when both raw thresholds were satisfied.
        if self.threshold <= 0 or row["score"] >= speaker.MANDARIN_THRESHOLD:
            return
        if row["score"] > self.threshold + speaker.REVIEW_MARGIN:
            return
        if len(clip) > 6 * speaker.RATE:
            return
        rates = []
        try:
            if _persistent_hiss(clip):
                return
            # Both directions must keep the original match. Stop at the first
            # contradiction. An inference error is not negative evidence.
            for rate in (98, 102):
                query = speaker._variant(row, clip, self.engine, self.checkpoint, rate)
                rates.append(rate)
                score = float(np.clip(query @ self.target, -1, 1))
                if score < self.threshold:
                    row.update(
                        robust_status="guarded",
                        robust_rates=rates,
                        robust_reason=f"{rate}% 变速时低于阈值，保留原始分数供复听，未改动审核决定",
                        score=score,
                        match=False,
                        review_hint=True,
                    )
                    row["warning_codes"].append("unstable_match")
                    row["warnings"].append(speaker._WARNINGS["unstable_match"])
                    row["reason"] = "。".join(row["warnings"]) + "。"
                    return
            row.update(
                robust_status="unchanged",
                robust_rates=rates,
                robust_reason="98% 与 102% 两档均达标，保留原判",
            )
        except InterruptedError:
            raise
        except Exception:  # noqa: BLE001 - do not expose reference data or native paths
            note = "临界复核失败，保留原判，请复听"
            row.update(robust_status="failed", robust_reason=note, review_hint=True)
            row["warning_codes"].append("robust_failed")
            row["warnings"].append(note)
            row["reason"] = "。".join(row["warnings"]) + "。"

    def recheck(self, row, clip, variant):
        # Keep T7's successful decisions and only retain these vectors for
        # this call. A third rate costs at most one extra query embedding.
        views = {}

        def remember(rate):
            views[rate] = variant(rate)
            return views[rate]

        original = super().recheck(row, clip, remember)
        if original[1]:
            return original
        for first, second in RATES:
            if second not in views:
                continue
            floor = self.threshold - speaker.REVIEW_MARGIN
            eligible = [rate for rate in (first, second) if views[rate] @ self.target >= floor]
            if not eligible or not _persistent_hiss(clip):
                return original
            # The standard weak-noise screen needs 512 ms. A flat floor
            # also permits mixed-reference confirmation for 500–512 ms.
            if len(eligible) == 2:
                found = self._confirm(row, views, first, second)
                if found:
                    return found
            third = second + (second - first)
            if remember(third) @ self.target >= floor:
                for rate in eligible:
                    found = self._confirm(row, views, rate, third)
                    if found:
                        return found
            break
        return original

    def _confirm(self, row, views, first, second):
        pair = np.stack((views[first], views[second]))
        score = _consensus(pair, self.target, self.references, self.threshold)
        if score is not None:
            row["adaptive_profile"] = "clean"
            return score, [first, second]
        profile = self._profile(row)
        if profile is not None:
            score = _consensus(pair, *profile, self.threshold)
            if score is not None and score > self.threshold + speaker.REVIEW_MARGIN + 1e-12:
                row["adaptive_profile"] = "mixed"
                return score, [first, second]
        return None
