"""Small exact paths plus actual CPU alignment on independent local speech fixtures."""

import threading
import unittest
import wave
from unittest.mock import patch

import numpy as np

from dataset_workbench import forced, multilingual
from dataset_workbench.server import ROOT

DATA = ROOT / "tests"


def samples(filename):
    with wave.open(str(DATA / filename)) as wav:
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")


def align(audio, items, **kwargs):
    return forced.align(audio, items, trim=True, cancel=threading.Event(), progress=lambda *_: None, **kwargs)


def row(a, b, text, language="JA", **extra):
    return {"start": a, "end": b, "text": text, "language": language, **extra}


class ForcedTests(unittest.TestCase):
    def test_ctc_requires_blank_before_repeated_labels(self):
        scores = np.array([[0, -4, -4], [-9, 0, -1], [-3, 0, -9], [-9, 0, -9], [-8, -9, 0]])
        self.assertEqual(forced.viterbi(scores, [1, 1, 2]), [1, 3, 4])
        self.assertEqual(forced.viterbi(scores, [1, 2]), [1, 4])
        with self.assertRaises(ValueError):
            forced.viterbi(scores[:2], [1, 1])

    def test_training_text_is_only_target_and_script_matters(self):
        self.assertEqual(
            forced.transcript(row(0, 1, "明日は学校に行きます。", reference_only=True, subtitle="明天去学校")),
            "明日は学校に行きます",
        )
        self.assertEqual(forced.transcript(row(0, 1, "Good morning!", "EN")), "good▁morning")
        for text, language in [
            ("", "JA"),
            ("中文翻译", "JA"),
            ("英语", "EN"),
            ("ありがとう", "ZH"),
            ("你好", "KO"),
            ("3 apples", "EN"),
        ]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                forced.transcript(row(0, 1, text, language, subtitle="原字幕", asr="今日は"))
        with self.assertRaisesRegex(ValueError, "参考字幕"):
            forced.transcript(row(0, 1, "こんにちは", reference_only=True, subtitle="こんにちは"))

    def test_no_model_no_positions(self):
        with patch.object(multilingual, "MODEL_DIR", DATA / "absent"), patch.object(forced, "Engine") as engine:
            result = align(np.ones(32000, dtype=np.int16), [row(0, 32000, "こんにちは")])[0]
            self.assertEqual((result["status"], result["anchors"]), ("not_run", []))
            self.assertTrue(result["reason"])
            engine.assert_not_called()

    def test_no_inference_for_silence_invalid_bounds_translation_or_cancel(self):
        rows = [row(0, 32000, "こんにちは"), row(0, 0, "こんにちは"), row(0, 32000, "谢谢")]
        with patch.object(forced, "capability", return_value={"reason": ""}), patch.object(forced, "Engine") as engine:
            audio = np.zeros(32000, dtype=np.int16)
            self.assertTrue(all(r["status"] == "not_run" for r in align(audio, rows)))
            cancelled = threading.Event()
            cancelled.set()
            with self.assertRaises(InterruptedError):
                forced.align(audio, rows, trim=False, cancel=cancelled, progress=lambda *_: None)
            engine.assert_not_called()

    @unittest.skipUnless(
        forced.capability()["available"]
        and all((DATA / f).exists() for f in ("t3-ja.wav", "t3-en-0.wav", "t2-voice.wav")),
        "需本地合成语音与 SenseVoice",
    )
    def test_real_alignment_nonzero_origin_locked_cuts_bad_transcript_and_bpe(self):
        ja, zh, en = samples("t3-ja.wav"), samples("t2-voice.wav"), samples("t3-en-0.wav")
        audio = np.concatenate([ja, zh, en])
        part = len(ja) + len(zh)
        rows = [
            row(4800, 68113, "今日はいい天気ですね。"),
            row(77713, 147299, "明日は学校に行きます。", boundary_locked=True),
            row(156899, 217357, "ありがとうございます。"),
            row(len(ja), part, "你好，欢迎使用语音工作台。今天天气很好。我们一起去公园散步。", "ZH"),
            row(part, len(audio), "Today is a wonderful day for a walk in the park.", "EN"),
            row(0, len(ja), "ありがとうございます。"),
            row(4800, 68113, "明日は学校に行きます。"),
        ]
        results = align(audio, rows)
        for target, result in zip(rows[:-2], results[:-2], strict=True):
            self.assertEqual(result["status"], "ok", result["reason"])
            points = [p["sample"] for p in result["anchors"]]
            self.assertEqual(points, sorted(set(points)))
            self.assertTrue(
                target["start"] <= result["start"] <= points[0] <= points[-1] < result["end"] <= target["end"]
            )
            expected = forced.transcript(target)
            self.assertEqual("".join(p["piece"] for p in result["anchors"]).lower().lstrip("▁"), expected)
        self.assertGreater(results[0]["start"], 4800)
        self.assertLessEqual(results[0]["start"], 16000)
        self.assertGreaterEqual(results[0]["end"], 56913)
        self.assertLess(results[0]["end"], 68113)
        self.assertEqual([results[1]["start"], results[1]["end"]], results[1]["before"])
        self.assertEqual((results[-1]["status"], results[-1]["anchors"]), ("failed", []))
        self.assertEqual((results[-2]["status"], results[-2]["anchors"]), ("failed", []))
