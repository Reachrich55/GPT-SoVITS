"""T5 review hints and Mandarin preset. All fixtures are synthetic and local."""

import json
import threading
import unittest
import wave
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

import numpy as np

from dataset_workbench import speaker

DATA = Path(__file__).resolve().parents[2] / ".workbench-data" / "tests"
RATE = 32_000
VOICES = ("zh", "yaoyao", "kangkang")


def vector(cosine):
    return np.array([cosine, np.sqrt(1 - cosine**2)])


class SpeakerHintTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5573)
        self.samples = rng.integers(-5000, 5000, 2 * RATE, dtype=np.int16)
        self.refs = [rng.integers(-5000, 5000, 2 * RATE, dtype=np.int16) for _ in range(2)]

    def predict(self, targets, query, *, details=True, length=RATE, threshold=speaker.MANDARIN_THRESHOLD):
        with (
            patch.object(speaker, "capability", return_value={"available": True}),
            patch.object(speaker, "_load"),
            patch.object(speaker, "_embed", side_effect=[*targets, query]),
        ):
            (row,) = speaker.verify(
                self.samples,
                [(0, length)],
                references=self.refs,
                threshold=threshold,
                details=details,
                cancel=threading.Event(),
                progress=lambda *_: None,
            )
        json.dumps(row, allow_nan=False)
        if details:
            self.assertEqual(row["review_hint"], bool(row["warnings"]))
            self.assertEqual(len(row["warning_codes"]), len(row["warnings"]))
            for message in row["warnings"]:
                self.assertIn(message, row["reason"])
        return row

    def test_explicit_threshold_and_margin_do_not_change_score(self):
        self.assertEqual(speaker.DEFAULT_THRESHOLD, 0.55)
        self.assertEqual(speaker.MANDARIN_THRESHOLD, 0.62)
        refs = [vector(1), vector(1)]
        legacy = self.predict(refs, vector(0.60), threshold=0.55, details=False)
        preset = self.predict(refs, vector(0.60))
        custom = self.predict(refs, vector(0.60), threshold=0.60)
        self.assertTrue(legacy["match"])
        self.assertFalse(preset["match"])
        self.assertTrue(custom["match"])
        self.assertEqual(legacy["score"], preset["score"])
        self.assertEqual(set(preset) - set(legacy), {"review_hint", "warning_codes", "warnings"})
        self.assertEqual(preset["warning_codes"], ["borderline"])
        self.assertEqual(self.predict(refs, vector(0.67))["warning_codes"], ["borderline"])
        self.assertFalse(self.predict(refs, vector(0.671))["review_hint"])

    def test_disagreement_and_reference_conflict_are_separate(self):
        mixed = self.predict([vector(1), vector(0)], vector(1))
        self.assertTrue(mixed["match"])
        self.assertEqual(mixed["warning_codes"], ["reference_conflict", "disagreement"])
        close = self.predict([vector(1), vector(0.80)], vector(0.50))
        self.assertTrue(close["match"])
        self.assertEqual(close["warning_codes"], ["disagreement"])
        conflict = self.predict([vector(1), vector(0)], -vector(1))
        self.assertFalse(conflict["match"])
        self.assertEqual(conflict["warning_codes"], ["reference_conflict"])
        self.assertNotIn("embedding", json.dumps(mixed))

    def test_short_and_clipped_reference_and_short_query(self):
        self.refs[0] = self.refs[0][:RATE]
        self.refs[1][:320] = -32768
        self.refs[1][320:640] = 32767
        refs = [vector(1), vector(1)]
        row = self.predict(refs, vector(1), length=RATE // 2)
        self.assertTrue(row["match"])
        self.assertEqual(row["warning_codes"], ["reference_short", "reference_clipping", "short_clip"])
        self.refs[1][639] = 0
        self.assertEqual(self.predict(refs, vector(1))["warning_codes"], ["reference_short"])

    def test_unscored_does_not_report_a_vote(self):
        for length in (RATE // 2 - 1, RATE):
            row = self.predict([vector(1), vector(1)], RuntimeError("private"), length=length)
            self.assertIn(row["status"], ("not_run", "failed"))
            self.assertIsNone(row["score"])
            self.assertIsNone(row["match"])
            self.assertFalse(row["review_hint"])
            self.assertNotIn("private", json.dumps(row))

    def test_missing_or_excessive_references(self):
        for count in (1, 17):
            self.refs = [self.refs[0]] * count
            row = self.predict([], vector(1))
            self.assertEqual(row["status"], "not_run")
            self.assertIsNone(row["match"])
            self.assertFalse(row["review_hint"])


@unittest.skipUnless(speaker.capability()["available"], "需要本地 ERes2NetV2 与依赖")
class SpeakerMandarinTests(unittest.TestCase):
    def voice(self, label, index):
        path = DATA / f"t3-{label}-{index}.wav"
        if not path.is_file():
            self.skipTest("需要 make_t3_voices.ps1 的合成样例")
        with wave.open(str(path)) as wav:
            self.assertEqual(wav.getparams()[:3], (1, 2, RATE))
            return np.frombuffer(wav.readframes(wav.getnframes()), "<i2")

    def test_clean_held_out_scripts_with_frozen_threshold(self):
        labels = [(voice, i) for voice in VOICES for i in (4, 5)]
        clips = [self.voice(*label) for label in labels]
        intervals = list(pairwise(np.cumsum([0, *map(len, clips)]).tolist()))
        for target in VOICES:
            rows = speaker.verify(
                np.concatenate(clips),
                intervals,
                references=[self.voice(target, i) for i in (0, 1)],
                threshold=speaker.MANDARIN_THRESHOLD,
                details=True,
                cancel=threading.Event(),
                progress=lambda *_: None,
            )
            for (label, index), row in zip(labels, rows, strict=True):
                with self.subTest(target=target, voice=label, index=index):
                    self.assertEqual(row["status"], "ok", row["reason"])
                    self.assertEqual(row["match"], target == label)
                    self.assertEqual(row["match"], row["score"] >= row["threshold"])
