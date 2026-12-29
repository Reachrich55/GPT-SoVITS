"""No training, enrollment export, downloads or edits to test audio."""

import json
import runpy
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from dataset_workbench import speaker

RATE = speaker.RATE


def vector(cosine):
    return np.array([cosine, np.sqrt(1 - cosine**2)])


class RecheckTests(unittest.TestCase):
    def setUp(self):
        self.cancel = threading.Event()
        rng = np.random.default_rng(61)
        self.samples = rng.integers(-4096, 4096, 2 * RATE, dtype=np.int16)
        self.refs = [rng.integers(-4096, 4096, 2 * RATE, dtype=np.int16) for _ in range(2)]
        for x in [self.samples, *self.refs]:
            x.flags.writeable = False
        self.targets = [vector(1.0), vector(1.0)]
        self.resample = Mock(side_effect=lambda x, up, down: np.resize(x, len(x) * up // down))

    def predict(self, raw, attempts, *, threshold=0.55, robust=True, length=24000):
        with (
            patch.object(speaker, "capability", return_value={"available": True}),
            patch.object(speaker, "_load", return_value=(None, self.resample)),
            patch.object(speaker, "_embed", side_effect=[*self.targets, vector(raw), *attempts]),
        ):
            (row,) = speaker.verify(
                self.samples,
                [(0, length)],
                references=self.refs,
                cancel=self.cancel,
                progress=lambda *_: None,
                threshold=threshold,
                robust=robust,
            )
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["match"], row["score"] >= threshold)
        if robust:
            original = float(speaker._unit(np.mean(self.targets, axis=0)) @ vector(raw))
            self.assertAlmostEqual(row["raw_score"], original)
            self.assertEqual(row["raw_match"], original >= threshold)
            self.assertTrue(row["robust_reason"])
        json.dumps(row, allow_nan=False)
        return row

    def test_opt_in_and_unavailable_are_explicit(self):
        self.assertNotIn("raw_score", self.predict(0.5, [], robust=False))
        for bad in (1, "true", None):
            with self.assertRaises(ValueError):
                self.predict(0.5, [], robust=bad)
        with (
            patch.object(speaker, "capability", return_value={"available": False, "reason": "缺模型"}),
            patch.object(speaker, "_load") as load,
        ):
            (row,) = speaker.verify(
                self.samples,
                [(0, 24000)],
                references=self.refs,
                cancel=self.cancel,
                progress=lambda *_: None,
                robust=True,
            )
        self.assertEqual(row["robust_status"], "not_run")
        self.assertIsNone(row["raw_score"])
        self.assertIsNone(row["raw_match"])
        self.assertIsNone(row["match"])
        self.resample.assert_not_called()
        load.assert_not_called()

    def test_skips_existing_match_long_audio_and_problematic_references(self):
        self.assertEqual(self.predict(0.55, [])["robust_status"], "skipped")
        self.assertEqual(self.predict(0.5, [], length=RATE)["robust_status"], "skipped")
        self.assertEqual(self.predict(0.5, [], threshold=0.99)["robust_status"], "skipped")
        self.targets[1] = vector(0.0)
        self.assertIn("reference_conflict", self.predict(-0.5, [])["warning_codes"])
        self.targets[1] = vector(1.0)
        self.refs[0] = self.refs[0][:RATE]
        self.assertIn("reference_short", self.predict(0.50, [])["warning_codes"])
        self.resample.assert_not_called()

    def test_adjacent_rate_consensus_requires_relistening(self):
        row = self.predict(0.50, [vector(0.75), vector(0.81), vector(0.27)])
        self.assertFalse(row["raw_match"])
        self.assertTrue(row["match"])
        self.assertEqual(row["robust_status"], "adjusted")
        self.assertEqual(row["robust_rates"], [96, 94])
        self.assertEqual(row["robust_attempts"], 3)
        self.assertTrue(row["review_hint"])
        self.assertIn("原声比对时，分数", row["reason"])
        self.assertTrue({"short_clip", "robust_adjusted", "borderline"}.issubset(row["warning_codes"]))
        self.assertAlmostEqual(row["score"], speaker._unit(vector(0.75) + vector(0.81))[0])
        for call in self.resample.call_args_list:
            np.testing.assert_array_equal(call.args[0], self.samples[:24000])
        other = self.predict(0.52, [vector(0.3), vector(0.80), vector(0.71)], threshold=0.62)
        self.assertEqual(other["robust_rates"], [104, 106])
        self.assertTrue(other["match"])

    def test_no_maximum_cherry_picking_or_borderline_upgrade(self):
        for candidates in [(0.54, 0.50), (0.9, 0.31, 0.95, 0.4), (0.60, 0.60, 0.58, 0.58)]:
            row = self.predict(0.53, [vector(x) for x in candidates])
            self.assertEqual(row["robust_status"], "unchanged")
            self.assertEqual(row["robust_attempts"], len(candidates))
            self.assertEqual(row["robust_rates"], [])
            self.assertEqual(row["score"], row["raw_score"])
            self.assertFalse(row["match"])
        self.targets[1] = vector(0.90) * [1, -1]
        # The centroid passes but one enrollment disagrees at each first rate.
        row = self.predict(0.50, [vector(0.8), vector(0.8)])
        self.assertFalse(row["match"])
        self.assertEqual(row["robust_attempts"], 2)

    def test_retry_error_preserves_original_score_and_hides_paths(self):
        row = self.predict(0.53, [vector(0.71), vector(0.73), RuntimeError("private path")])
        self.assertEqual(row["robust_status"], "failed")
        self.assertFalse(row["match"])
        self.assertEqual(row["score"], row["raw_score"])
        self.assertIn("robust_failed", row["warning_codes"])
        self.assertNotIn("private path", json.dumps(row))

    def test_cancellation_before_extra_inference(self):
        def cancel(x, up, down):
            self.cancel.set()
            return x

        self.resample.side_effect = cancel
        with self.assertRaises(InterruptedError):
            self.predict(0.48, [])
        self.assertEqual(self.resample.call_count, 1)


@unittest.skipUnless(speaker.capability()["available"], "需要本地 ERes2NetV2 与依赖")
class CpuRecheckTests(unittest.TestCase):
    def test_development_speech_speed_and_noise(self):
        fixture = runpy.run_path(str(Path(__file__).with_name("speaker_benchmark.py")))
        rng = np.random.default_rng(fixture["CALIBRATION_SEED"])
        clips = []
        try:
            for label in fixture["VOICES"]:
                for i in (2, 3):
                    x = fixture["voice"](label, i)
                    noisy = fixture["noise"](x, rng.normal(size=len(x)), 20)
                    clips.append(fixture["center"](fixture["speed"](noisy, 105)))
            refs = [fixture["voice"]("kangkang", i) for i in (0, 1)]
        except FileNotFoundError:
            self.skipTest("需先生成 T3 合成样例")
        samples = np.concatenate(clips)
        before = samples.copy()
        rows = speaker.verify(
            samples,
            [(i * 24000, (i + 1) * 24000) for i in range(len(clips))],
            references=refs,
            threshold=0.55,
            robust=True,
            cancel=threading.Event(),
            progress=lambda *_: None,
        )
        np.testing.assert_array_equal(samples, before)
        self.assertTrue(all(row["status"] == "ok" and row["robust_status"] != "failed" for row in rows))
        self.assertFalse(any(row["match"] for row in rows[:4]))
        self.assertTrue(any(row["match"] and not row["raw_match"] and row["review_hint"] for row in rows[4:]))
