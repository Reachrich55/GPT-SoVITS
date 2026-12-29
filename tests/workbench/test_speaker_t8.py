"""Model-free tests for T8 recovery, guarded positives and work bounds."""

import io
import json
import threading
import unittest
from unittest.mock import patch

import numpy as np

from dataset_workbench import speaker, speaker_enhanced
from dataset_workbench.server import Workspace


def vector(score):
    return np.array([score, np.sqrt(1 - score**2)])


class EnhancedTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(842)
        self.noisy = rng.integers(-6000, 6000, 32000, dtype=np.int16)
        self.dry = np.rint(7000 * np.sin(2 * np.pi * 210 * np.arange(32000) / 32000)).astype("<i2")
        self.refs = [rng.integers(-4000, 4000, 64000, dtype=np.int16) for _ in range(2)]
        self.cancel = threading.Event()

    def verify(self, audio, values, threshold=0.55, count=1, enhanced=True):
        answers = iter([1, 1, *values])
        rates = []

        def resample(x, up, down):
            rates.append(down)
            return np.resize(x, len(x) * up // down)

        def embed(engine, clip):
            item = next(answers)
            if isinstance(item, Exception):
                raise item
            if callable(item):
                item = item()
            return vector(item)

        length = len(audio) // count
        before = audio.copy()
        audio.flags.writeable = False
        with (
            patch.object(speaker, "capability", return_value={"available": True}),
            patch.object(speaker, "_load", return_value=(None, resample)),
            patch.object(speaker, "_embed", side_effect=embed) as calls,
        ):
            rows = speaker.verify(
                audio,
                [(i * length, (i + 1) * length) for i in range(count)],
                references=self.refs,
                threshold=threshold,
                cancel=self.cancel,
                progress=lambda *_: None,
                robust=True,
                adaptive=True,
                enhanced=enhanced,
            )
        np.testing.assert_array_equal(before, audio)
        json.dumps(rows, allow_nan=False)
        for row in rows:
            self.assertEqual(row["status"], "ok")
            self.assertEqual(row["match"], row["score"] >= threshold)
            self.assertEqual(row["raw_match"], row["raw_score"] >= threshold)
            if row["match"] != row["raw_match"]:
                self.assertTrue(row["review_hint"])
        self.assertEqual(calls.call_count, 2 + count + sum(r["robust_attempts"] for r in rows))
        return rows, rates

    def test_guarded_match_stops_on_contradiction(self):
        for values, rates in [([0.57, 0.49], [98]), ([0.57, 0.6, 0.47], [98, 102])]:
            (row,), tested = self.verify(self.dry, values)
            self.assertEqual(tested, rates)
            self.assertEqual(row["robust_rates"], rates)
            self.assertEqual(row["robust_status"], "guarded")
            self.assertIn("unstable_match", row["warning_codes"])
            self.assertFalse(row["match"])
            self.assertTrue(row["raw_match"])

    def test_stable_match_keeps_original_not_maximum(self):
        (row,), rates = self.verify(self.dry, [0.57, 0.7, 0.9])
        self.assertEqual(rates, [98, 102])
        self.assertAlmostEqual(row["score"], 0.57)
        self.assertTrue(row["match"])

    def test_guard_limits_and_existing_modes(self):
        for clip, score, threshold, enhanced in [
            (self.dry, 0.57, 0.55, False),
            (self.dry, 0.61, 0.55, True),
            (self.dry, 0.625, 0.62, True),
            (self.noisy, 0.56, 0.55, True),
            (np.tile(self.dry, 7), 0.56, 0.55, True),
        ]:
            (row,), rates = self.verify(clip, [score], threshold, enhanced=enhanced)
            self.assertEqual(rates, [])
            self.assertEqual(row["robust_status"], "skipped")
            self.assertTrue(row["match"])

    def test_invalid_configuration_fails_before_upload(self):
        for opts in (
            {"enhanced": True},
            {"enhanced": 1, "robust": True, "adaptive": True},
            {"enhanced": True, "robust": True},
        ):
            body = io.BytesIO(b"test")
            with self.assertRaises(ValueError):
                Workspace.enroll(None, body, 4, {"lengths": [2, 2], **opts})
            self.assertEqual(body.tell(), 0)

    def test_failure_is_not_negative_evidence(self):
        (row,), _ = self.verify(self.dry, [0.58, 0.57, RuntimeError("private")])
        self.assertEqual(row["robust_status"], "failed")
        self.assertTrue(row["match"])
        self.assertNotIn("private", json.dumps(row))

        def cancel():
            self.cancel.set()
            return 0.48

        with self.assertRaises(InterruptedError):
            self.verify(self.dry, [0.58, cancel])

    def test_500ms_floor_does_not_require_padding_or_neighboring_speech(self):
        for n in (16000, 16383, 16384, 19200):
            self.assertTrue(speaker_enhanced._persistent_hiss(self.noisy[:n]))
            self.assertFalse(speaker_enhanced._persistent_hiss(self.dry[:n]))
        burst = self.dry[:16000].copy()
        burst[:4000] = self.noisy[:4000]
        self.assertFalse(speaker_enhanced._persistent_hiss(burst))

    def test_short_fallback_reuses_adjacent_results(self):
        (row,), rates = self.verify(self.noisy[:16000], [0.46, 0.3, 0.66, 0.42, 0.68])
        self.assertEqual(rates, [96, 104, 105, 106])
        self.assertEqual(row["robust_rates"], [104, 106])
        self.assertEqual(row["adaptive_profile"], "clean")
        self.assertTrue(row["match"])
        self.assertEqual(row["adaptive_reference_attempts"], 0)

    def test_only_one_supported_rate_never_promotes_and_dry_skips_fallback(self):
        for audio, expected in [(self.dry, [96, 95]), (self.noisy, [96, 95, 94])]:
            (row,), rates = self.verify(audio[:16000], [0.5, 0.65, 0.35, 0.4])
            self.assertEqual(rates, expected)
            self.assertFalse(row["match"])

    def test_mixed_profile_once_per_call_and_margin_still_applies(self):
        for augmented, match in [(0.9, True), (0.999, False)]:
            values = [0.43, 0.53, 0.53, augmented, augmented]
            if not match:
                values.append(0.25)
            values.extend([0.43, 0.53, 0.53])
            if not match:
                values.append(0.25)
            rows, _ = self.verify(self.noisy, values, count=2)
            self.assertEqual([r["adaptive_reference_attempts"] for r in rows], [2, 0])
            self.assertEqual([r["match"] for r in rows], [match, match])

    def test_t7_success_and_no_supported_direction_have_no_extra_cost(self):
        for scores, accepted, rates in [
            ([0.47, 0.63, 0.69], True, [96, 95]),
            ([0.46, 0.4, 0.36], False, [96, 104]),
            ([0.23], False, []),
        ]:
            (row,), tried = self.verify(self.noisy[:16000], scores)
            self.assertEqual(row["match"], accepted)
            self.assertEqual(tried, rates)
