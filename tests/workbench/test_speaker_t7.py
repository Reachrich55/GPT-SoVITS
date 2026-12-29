"""T7 paired confirmation, short-circuiting and per-call enrollment lifetime."""

import json
import runpy
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from dataset_workbench import speaker, speaker_adaptive

RATE = speaker.RATE


def vector(cosine):
    return np.array([cosine, np.sqrt(1 - cosine**2)])


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(73)
        self.cancel = threading.Event()
        self.samples = rng.integers(-5000, 5001, 2 * RATE, dtype=np.int16)
        self.refs = [rng.integers(-6000, 6001, 2 * RATE, dtype=np.int16) for _ in range(2)]
        self.targets = [vector(1.0), vector(1.0)]
        for clip in [self.samples, *self.refs]:
            clip.flags.writeable = False
        self.resample = Mock(side_effect=lambda x, up, down: np.resize(x, len(x) * up // down))

    def verify(self, values, *, robust=True, adaptive=True, noisy=False, count=1, threshold=0.55):
        def embed(engine, pcm):
            value = next(answers)
            if callable(value):
                return value()
            if isinstance(value, Exception):
                raise value
            return value if isinstance(value, np.ndarray) else vector(value)

        answers = iter([*self.targets, *values])
        intervals = [(i * 24000, (i + 1) * 24000) for i in range(count)]
        with (
            patch.object(speaker, "capability", return_value={"available": True}),
            patch.object(speaker, "_load", return_value=(None, self.resample)),
            patch.object(speaker, "_embed", side_effect=embed) as extractor,
            patch.object(speaker_adaptive.broadband, "weak_noise", return_value={} if noisy else None),
        ):
            rows = speaker.verify(
                self.samples,
                intervals,
                references=self.refs,
                robust=robust,
                adaptive=adaptive,
                threshold=threshold,
                cancel=self.cancel,
                progress=lambda *_: None,
            )
        self.assertEqual(extractor.call_count, 2 + count + sum(r.get("robust_attempts", 0) for r in rows))
        for row in rows:
            self.assertEqual(row["status"], "ok")
            self.assertEqual(row["match"], row["score"] >= threshold)
            if adaptive:
                self.assertTrue(row["adaptive_enabled"])
                self.assertEqual(row["raw_match"], row["raw_score"] >= threshold)
                self.assertTrue(row["review_hint"])
                if row["robust_status"] == "adjusted":
                    self.assertIn("robust_adjusted", row["warning_codes"])
                    self.assertEqual(len(row["robust_rates"]), 2)
                    self.assertTrue(row["match"])
                    self.assertFalse(row["raw_match"])
                else:
                    self.assertEqual(row["score"], row["raw_score"])
                    self.assertEqual(row["adaptive_profile"], "none")
            else:
                self.assertNotIn("adaptive_enabled", row)
        json.dumps(rows, allow_nan=False)
        return rows

    def test_legacy_choices_and_invalid_options(self):
        (original,) = self.verify([0.50], robust=False, adaptive=False)
        self.assertNotIn("robust_attempts", original)
        (t6,) = self.verify([0.50, 0.65, 0.65, 0.3], adaptive=False)
        self.assertEqual(t6["robust_rates"], [96, 94])
        self.assertEqual(t6["robust_attempts"], 3)
        for enabled, adaptive in ((True, "yes"), (False, True), (True, 1)):
            with self.assertRaises(ValueError):
                self.verify([], robust=enabled, adaptive=adaptive)

    def test_low_original_or_bad_reference_skips_all_retries(self):
        for threshold, raw in [(0.55, 0.34), (0.62, 0.41), (0.55, 0.56)]:
            (row,) = self.verify([raw], noisy=True, threshold=threshold)
            self.assertEqual(row["robust_status"], "skipped")
            self.assertEqual(row["robust_attempts"], 0)
        self.refs[1] = self.refs[1][:RATE]
        (problem,) = self.verify([0.51], noisy=True)
        self.assertEqual(problem["robust_status"], "skipped")
        self.assertIn("reference_short", problem["warning_codes"])
        self.resample.assert_not_called()

    def test_missing_runtime_never_implies_a_match_or_builds_a_profile(self):
        with (
            patch.object(speaker, "capability", return_value={"available": False, "reason": "缺少声纹模型"}),
            patch.object(speaker, "_load") as load,
            patch.object(speaker_adaptive, "_noisy_copy") as augment,
        ):
            (row,) = speaker.verify(
                self.samples,
                [(0, 24000)],
                references=self.refs,
                robust=True,
                adaptive=True,
                cancel=self.cancel,
                progress=lambda *_: None,
            )
        self.assertTrue(row["adaptive_enabled"])
        self.assertEqual(row["robust_status"], "not_run")
        self.assertEqual(row["adaptive_reference_attempts"], 0)
        self.assertIsNone(row["raw_score"])
        self.assertIsNone(row["match"])
        load.assert_not_called()
        augment.assert_not_called()

    def test_accept_two_rates_with_clean_consensus_and_preserve_original(self):
        (row,) = self.verify([0.51, 0.56, 0.58], noisy=True)
        self.assertEqual(row["adaptive_profile"], "clean")
        self.assertEqual(row["robust_rates"], [96, 95])
        self.assertEqual(row["robust_attempts"], 2)
        self.assertEqual(row["adaptive_reference_attempts"], 0)
        self.assertEqual(row["raw_score"], 0.51)
        self.assertLess(row["score"], 0.60)
        (reverse,) = self.verify([0.48, 0.32, 0.59, 0.67])
        self.assertEqual(reverse["robust_rates"], [104, 105])
        self.assertEqual(reverse["robust_attempts"], 3)
        for call in self.resample.call_args_list:
            np.testing.assert_array_equal(call.args[0], self.samples[:24000])

    def test_no_single_vote_or_unconfirmed_adaptation(self):
        for values, noisy in [
            ([0.51, 0.54, 0.8], False),
            ([0.51, 0.8, 0.49], True),
            ([0.51, 0.49, 0.49], True),
        ]:
            (row,) = self.verify(values, noisy=noisy)
            self.assertEqual(row["robust_status"], "unchanged")
            self.assertEqual(row["adaptive_reference_attempts"], 0)
        self.targets[1] = vector(0.90) * [1, -1]
        # Both center scores pass but neither query satisfies the second enrollment.
        (row,) = self.verify([0.65, 0.80, 0.80])
        self.assertFalse(row["match"])

    def test_mixed_profile_must_clear_the_t6_review_margin(self):
        # Both rates pass the mixed references, but only the second case
        # has the additional confirmation margin for an augmented profile.
        (close,) = self.verify([0.5, 0.52, 0.53, 0.99, 0.99], noisy=True)
        self.assertEqual(close["robust_status"], "unchanged")
        self.assertEqual(close["adaptive_reference_attempts"], 2)
        (safe,) = self.verify([0.5, 0.52, 0.53, 0.98, 0.98], noisy=True)
        self.assertTrue(safe["match"])
        self.assertGreater(safe["score"], safe["threshold"] + speaker.REVIEW_MARGIN)

    def test_profile_used_once_per_call_and_metered(self):
        for _ in range(2):
            rows = self.verify([0.5, 0.52, 0.53, 0.94, 0.94, 0.5, 0.52, 0.53], noisy=True, count=2)
            self.assertEqual([r["robust_attempts"] for r in rows], [4, 2])
            self.assertEqual([r["adaptive_reference_attempts"] for r in rows], [2, 0])
            for row in rows:
                self.assertEqual(row["adaptive_profile"], "mixed")
                self.assertTrue(row["match"])
                self.assertEqual(row["raw_score"], 0.5)
                self.assertFalse({"references", "embeddings", "augmented", "samples"} & row.keys())

    def test_invalid_or_failed_enrollment_keeps_original_decisions(self):
        (row,) = self.verify([0.51, 0.54, 0.53, 0.94, 0.20], noisy=True)
        self.assertEqual(row["robust_status"], "unchanged")
        self.assertFalse(row["match"])
        rows = self.verify(
            [0.51, 0.54, 0.53, 0.94, RuntimeError("private path"), 0.51, 0.54, 0.53],
            noisy=True,
            count=2,
        )
        self.assertEqual([r["robust_status"] for r in rows], ["failed", "failed"])
        self.assertEqual([r["adaptive_reference_attempts"] for r in rows], [2, 0])
        self.assertNotIn("private path", json.dumps(rows))

    def test_mid_profile_cancellation_aborts(self):
        def stop():
            self.cancel.set()
            return vector(0.94)

        with self.assertRaises(InterruptedError):
            self.verify([0.51, 0.54, 0.53, stop], noisy=True)

    def test_reference_copy_is_bounded_and_reproducible(self):
        source = np.tile(self.refs[0], 4)
        before = source.copy()
        view = speaker_adaptive._noisy_copy(source, 0)
        self.assertEqual(len(view), 4 * RATE)
        np.testing.assert_array_equal(source, before)
        np.testing.assert_array_equal(view, speaker_adaptive._noisy_copy(source, 0))
        self.assertFalse(np.array_equal(view, speaker_adaptive._noisy_copy(source, 1)))
        self.assertIsNone(speaker_adaptive._noisy_copy(np.full(RATE, 30000, dtype=np.int16), 0))
        clean = source[2 * RATE : 6 * RATE].astype(float)
        clean -= clean.mean()
        ratio = 20 * np.log10(np.linalg.norm(clean) / np.linalg.norm(clean - view))
        self.assertAlmostEqual(ratio, 20.0, places=2)


@unittest.skipUnless(speaker.capability()["available"], "需本地 ERes2NetV2 和合成录音")
class AdaptiveCpuTests(unittest.TestCase):
    def test_development_pairs_keep_scores_and_reduce_work(self):
        setup = runpy.run_path(str(Path(__file__).with_name("speaker_benchmark.py")))
        try:
            labels, samples, spans = setup["trials"]((2, 3), setup["CALIBRATION_SEED"], stress=True)
            refs = [setup["voice"]("kangkang", i) for i in (0, 1)]
        except FileNotFoundError:
            self.skipTest("请先生成 T3 合成样例")
        intervals = [span for (case, _), span in zip(labels, spans, strict=True) if case.startswith("combined_")]
        before = samples.copy()

        def run(adaptive):
            return speaker.verify(
                samples,
                intervals,
                references=refs,
                cancel=threading.Event(),
                progress=lambda *_: None,
                robust=True,
                adaptive=adaptive,
            )

        prior, current = run(False), run(True)
        np.testing.assert_array_equal(samples, before)
        for old, new in zip(prior, current, strict=True):
            self.assertTrue(new["adaptive_enabled"])
            self.assertIn(new["robust_status"], {"skipped", "adjusted", "unchanged"})
            self.assertEqual(new["raw_match"], old["raw_match"])
            self.assertAlmostEqual(new["raw_score"], old["raw_score"], places=5)
            self.assertTrue(new["review_hint"])
        self.assertFalse(any(row["match"] for row in current[:4]))
        self.assertTrue(any(row["match"] for row in current[4:]))
        self.assertLess(sum(r["robust_attempts"] for r in current), sum(r["robust_attempts"] for r in prior))
