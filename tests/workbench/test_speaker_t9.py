"""Exercise T9 slow-speech fallback without any model, file uploads or stored vectors."""

import io
import json
import threading
import unittest
from unittest.mock import patch

import numpy as np

from dataset_workbench import speaker, speaker_slow
from dataset_workbench.server import Workspace


class SlowChecks(unittest.TestCase):
    def setUp(self):
        self.cancel = threading.Event()
        rng = np.random.default_rng(103)
        self.refs = [rng.integers(-5500, 5500, 72000, dtype=np.int16) for _ in range(2)]
        self.clip = rng.integers(-4000, 4000, 16000, dtype=np.int16)
        for clip in [self.clip, *self.refs]:
            clip.flags.writeable = False

    def verify(self, scores, *, clip=None, count=1, slow=True, threshold=0.55):
        audio = self.clip if clip is None else clip
        rates = []
        values = iter([1, 1, *scores])

        def resample(x, up, down):
            rates.append(down)
            return np.resize(x, len(x) * up // down)

        def embed(engine, data):
            v = next(values)
            if isinstance(v, Exception):
                raise v
            if callable(v):
                v = v()
            return np.array([v, np.sqrt(1 - v**2)])

        with (
            patch.object(speaker, "capability", return_value={"available": True}),
            patch.object(speaker, "_load", return_value=(None, resample)),
            patch.object(speaker, "_embed", side_effect=embed) as calls,
        ):
            samples = np.tile(audio, count)
            samples.flags.writeable = False
            rows = speaker.verify(
                samples,
                [(i * len(audio), (i + 1) * len(audio)) for i in range(count)],
                references=self.refs,
                threshold=threshold,
                cancel=self.cancel,
                progress=lambda *_: None,
                robust=True,
                adaptive=True,
                enhanced=True,
                slow=slow,
            )
        self.assertEqual(calls.call_count, 2 + count + sum(row["robust_attempts"] for row in rows))
        for row in rows:
            self.assertEqual(row["status"], "ok")
            self.assertEqual(row["match"], row["score"] >= threshold)
            if slow:
                self.assertTrue(row["slow_enabled"])
                self.assertLessEqual(row["slow_attempts"], 2 + len(self.refs))
        json.dumps(rows, allow_nan=False)
        return rows, rates

    def test_reuses_probe_and_registers_augmented_references_once(self):
        rows, rates = self.verify([0.41, 0.3, 0.47, 0.55, 0.9, 0.9, 0.41, 0.3, 0.47, 0.55], count=2)
        self.assertEqual(rates, [96, 104, 107] * 2)
        self.assertEqual([row["slow_attempts"] for row in rows], [3, 1])
        self.assertEqual([row["adaptive_reference_attempts"] for row in rows], [2, 0])
        for row in rows:
            self.assertFalse(row["raw_match"])
            self.assertTrue(row["match"])
            self.assertTrue(row["review_hint"])
            self.assertEqual(row["robust_rates"], [104, 107])
            self.assertEqual(row["adaptive_profile"], "slow")
            self.assertIn("减速补偿", row["robust_reason"])

    def test_secondary_pair_and_strict_threshold(self):
        (row,), rates = self.verify([0.46, 0.24, 0.44, 0.54, 0.51, 0.9, 0.9], threshold=0.62)
        self.assertEqual(rates, [96, 104, 107, 106])
        self.assertEqual(row["robust_rates"], [106, 107])
        self.assertGreater(row["score"], 0.62)

    def test_adjacent_rates_require_stronger_evidence(self):
        # The same two candidate vectors yield about 0.61 on the
        # masked center. 104/107 is allowed, 106/107 is too close.
        (wide,), _ = self.verify([0.41, 0.25, 0.49, 0.56, 0.991, 0.991])
        self.assertTrue(wide["match"])
        self.assertTrue(0.60 < wide["score"] < 0.62)
        (near,), rates = self.verify([0.41, 0.25, 0.43, 0.56, 0.49, 0.991, 0.991])
        self.assertEqual(rates, [96, 104, 107, 106])
        self.assertFalse(near["match"])
        self.assertEqual(near["score"], near["raw_score"])

    def test_no_compensation_without_directional_support(self):
        (row,), rates = self.verify([0.41, 0.45, 0.48])
        self.assertEqual(rates, [96, 104])
        self.assertEqual(row["slow_attempts"], 0)
        self.assertFalse(row["match"])

    def test_no_new_work_on_t8_success_or_unrelated_clips(self):
        dry = np.rint(4000 * np.sin(np.arange(16000) * np.pi / 40)).astype("<i2")
        for clip, scores in (
            (self.clip, [0.3]),
            (self.clip, [0.75]),
            (self.clip, [0.4, 0.7, 0.7]),
            (dry, [0.4, 0.3, 0.47]),
            (np.resize(self.clip, 19200), [0.4, 0.3, 0.47]),
            (self.clip, [0.4, 0.29, 0.34]),
        ):
            (row,), rates = self.verify(scores, clip=clip)
            self.assertEqual(row["slow_attempts"], 0)
            self.assertNotIn(107, rates)
        (row,), rates = self.verify([0.41, 0.3, 0.47], slow=False)
        self.assertNotIn("slow_enabled", row)
        self.assertEqual(rates, [96, 104])

    def test_reject_single_spike_and_insufficient_consensus(self):
        for seq in (
            [0.40, 0.30, 0.47, 0.35],
            [0.40, 0.3, 0.41, 0.85, 0.32],
            [0.40, 0.3, 0.47, 0.55, 0.9, 0.1],
            [0.40, 0.3, 0.47, 0.56, 1, 1, 0.56],
        ):
            (row,), _ = self.verify(seq)
            self.assertFalse(row["match"])
            self.assertEqual(row["score"], row["raw_score"])
            self.assertEqual(row["robust_status"], "unchanged")

    def test_error_keeps_raw_score_and_cancellation_stops(self):
        (row,), _ = self.verify([0.43, 0.30, 0.46, 0.56, RuntimeError("private data")])
        self.assertEqual(row["robust_status"], "failed")
        self.assertFalse(row["match"])
        self.assertNotIn("private data", json.dumps(row))

        def cancel():
            self.cancel.set()
            return 0.55

        with self.assertRaises(InterruptedError):
            self.verify([0.43, 0.3, 0.47, cancel])

    def test_config_rejected_before_reading_reference_bytes(self):
        for args in (
            {"slow": True},
            {"robust": True, "adaptive": True, "slow": True},
            {"robust": True, "adaptive": True, "enhanced": True, "slow": 1},
        ):
            handle = io.BytesIO(b"test")
            with self.assertRaises(ValueError):
                Workspace.enroll(None, handle, 4, {"lengths": [2, 2], **args})
            self.assertEqual(handle.tell(), 0)

    def test_masked_reference_is_centered_reproducible_and_bounded(self):
        audio = np.tile(self.refs[0], 3)
        before = audio.copy()
        noisy = speaker_slow._masked(audio, 0)
        offset = (len(audio) - 128000) // 2
        clean = audio[offset : offset + 128000].astype(float)
        clean -= clean.mean()
        self.assertAlmostEqual(20 * np.log10(np.linalg.norm(clean) / np.linalg.norm(noisy - clean)), 9, places=2)
        np.testing.assert_array_equal(audio, before)
        np.testing.assert_array_equal(noisy, speaker_slow._masked(audio, 0))
        self.assertIsNone(speaker_slow._masked(np.full(64000, 7000, dtype=np.int16), 0))
