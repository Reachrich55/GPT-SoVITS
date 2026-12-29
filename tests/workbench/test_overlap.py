"""Synthetic powerset regressions and opt-in local voice fixtures. No network."""

import io
import json
import tempfile
import threading
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from dataset_workbench import fetch_overlap, overlap

TESTS = Path(__file__).resolve().parents[2] / ".workbench-data" / "tests"
RATE = 32_000
HAVE_VOICES = all((TESTS / name).is_file() for name in ("t3-zh-0.wav", "t3-zh-1.wav", "t3-en-0.wav"))


def detect(audio, intervals, cancel=None, progress=None):
    return overlap.detect(
        audio,
        intervals,
        cancel=cancel or threading.Event(),
        progress=progress or (lambda *_: None),
    )


def posterior():
    frame = np.zeros((589, 7), dtype=np.float32)
    frame[:, 0] = 1
    return frame


class OverlapTests(unittest.TestCase):
    def setUp(self):
        TESTS.mkdir(exist_ok=True, parents=True)
        self.wave = np.zeros(11 * RATE, np.int16)

    def test_missing_weights_are_not_a_clean_result(self):
        with (
            patch.object(overlap, "MODEL_DIR", TESTS / "absent-overlap-model"),
            patch.object(overlap, "_load") as loader,
            patch.object(fetch_overlap, "urlopen") as fetch,
        ):
            self.assertFalse(overlap.capability()["available"])
            (row,) = detect(self.wave, [(20, 90000)])
            self.assertEqual(row["status"], "not_run")
            self.assertIsNone(row["duration_samples"])
            self.assertIsNone(row["ratio"])
            self.assertIsNone(row["turn_hint"])
            self.assertTrue(row["reason"])
            loader.assert_not_called()
            fetch.assert_not_called()

    def test_corrupt_archive_and_same_length_weights_are_rejected(self):
        with tempfile.TemporaryDirectory(dir=TESTS) as folder:
            path = Path(folder) / "model.onnx"
            with (
                patch.object(fetch_overlap, "MODEL_DIR", Path(folder)),
                patch.object(fetch_overlap, "urlopen", return_value=io.BytesIO(b"broken")),
                patch("builtins.print"),
                self.assertRaisesRegex(ValueError, "归档校验失败"),
            ):
                fetch_overlap.main()
            self.assertFalse(path.exists())
            path.write_bytes(b"0" * overlap.ASSETS[path.name][0])
            with self.assertRaisesRegex(ValueError, "校验失败"):
                overlap.check_asset(path)

    def test_bad_intervals_empty_and_cancellation(self):
        with patch.object(overlap, "_load") as loader:
            self.assertEqual(detect(self.wave, []), [])
            results = detect(self.wave, [(-1, 2), (8, 8), (1, len(self.wave) + 1), (1.0, 3000)])
            self.assertTrue(all(r["status"] == "failed" and r["ratio"] is None for r in results))
            with self.assertRaises(ValueError):
                detect(self.wave.astype(np.float32), [(0, 1000)])
            cancel = threading.Event()
            cancel.set()
            with self.assertRaises(InterruptedError):
                detect(self.wave, [(0, 10)], cancel)
            loader.assert_not_called()

    def test_midway_cancel_aborts_before_second_window(self):
        cancel = threading.Event()

        def progress(fraction, _):
            if fraction >= 0.1:
                cancel.set()

        with (
            patch.object(overlap, "capability", return_value={"available": True, "reason": ""}),
            patch.object(overlap, "_load"),
            patch.object(overlap, "_predict", return_value=posterior()) as predictor,
            self.assertRaises(InterruptedError),
        ):
            detect(self.wave, [(0, len(self.wave))], cancel, progress)
        self.assertEqual(predictor.call_count, 1)

    def test_bad_runtime_output_not_zero_risk(self):
        with (
            patch.object(overlap, "capability", return_value={"available": True, "reason": ""}),
            patch.object(overlap, "_load") as loader,
        ):
            loader.return_value.run.return_value = [np.full((1, 589, 7), np.nan)]
            (row,) = detect(self.wave, [(0, len(self.wave))])
            self.assertEqual(row["status"], "failed")
            self.assertIsNone(row["ratio"])
            self.assertIsNone(row["duration_samples"])
            self.assertTrue(row["reason"])

    def test_frame_grid_fusion_clipping_and_short_glitches(self):
        # The same physical interval is predicted by two overlapping windows.
        # Speaker identities are permuted and no individual pair exceeds 0.5.
        left, right = posterior(), posterior()
        left[300:400] = [0.1, 0.2, 0, 0, 0.4, 0.3, 0]
        right[4:104] = [0.1, 0, 0.2, 0, 0, 0.4, 0.3]
        left[10:12] = [0, 0, 0, 0, 0, 1, 0]  # 33.75 ms, below minimum
        left[90:100] = [0, 1, 0, 0, 0, 0, 0]
        left[100:110] = [0, 0, 1, 0, 0, 0, 0]
        begin, end = 721 + 300 * 540, 721 + 400 * 540
        cuts = [(end - 15, end + 15), (0, begin), (0, len(self.wave)), (begin, begin + 9), (0, 0)]
        with (
            patch.object(overlap, "capability", return_value={"available": True, "reason": ""}),
            patch.object(overlap, "_load"),
            patch.object(overlap, "_predict", side_effect=[left, right]),
        ):
            rows = detect(self.wave, cuts)
        self.assertEqual(rows[0]["intervals"], [[end - 15, end]])
        self.assertEqual(rows[0]["ratio"], 0.5)
        self.assertEqual(rows[1]["intervals"], [])
        self.assertEqual(rows[2]["intervals"], [[begin, end]])
        self.assertEqual(rows[2]["duration_samples"], 54000)
        self.assertEqual(rows[3]["ratio"], 1)
        self.assertEqual(rows[4]["status"], "failed")
        json.dumps(rows, allow_nan=False)


def load_voice(name):
    with wave.open(str(TESTS / f"t3-{name}.wav"), "rb") as wav:
        if wav.getparams()[:3] != (1, 2, RATE):
            raise ValueError("请重新运行 make_t3_voices.ps1")
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")


@unittest.skipUnless(overlap.capability()["available"] and HAVE_VOICES, "需本地分割模型与合成语音")
class RealOverlapTests(unittest.TestCase):
    def setUp(self):
        self.a = load_voice("zh-0")
        self.b = load_voice("en-0")
        self.mixed = np.zeros(max(len(self.a), len(self.b) + RATE), np.int16)
        self.mixed[: len(self.a)] = self.a // 2
        self.mixed[RATE : RATE + len(self.b)] += self.b // 2

    def test_solo_turns_and_simultaneous(self):
        same = np.r_[self.a, load_voice("zh-1")]
        sequence = np.r_[self.a, self.b]
        for audio, turn in [(same, False), (sequence, True)]:
            (row,) = detect(audio, [(0, len(audio))])
            self.assertEqual(row["status"], "ok")
            self.assertEqual(row["intervals"], [])
            self.assertEqual(row["turn_hint"], turn)
            self.assertEqual(row["ratio"], 0)
        separate = detect(sequence, [(0, len(self.a)), (len(self.a), len(sequence))])
        self.assertFalse(any(r["turn_hint"] for r in separate))
        (row,) = detect(self.mixed, [(0, len(self.mixed))])
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["music_status"], "not_run")
        self.assertGreater(row["ratio"], 0.45)
        self.assertLess(row["ratio"], 0.85)
        self.assertLess(abs(row["intervals"][0][0] - RATE), RATE // 5)
        self.assertLess(abs(row["intervals"][-1][1] - (len(self.b) + RATE)), RATE // 4)

    def test_long_signal_and_non_speech(self):
        x = np.tile(self.mixed, 6)
        cuts = [(i * len(self.mixed), (i + 1) * len(self.mixed)) for i in range(6)]
        rows = detect(x, [*cuts, (0, len(x))])
        self.assertEqual(len(rows), 7)
        for row in rows:
            self.assertEqual(row["status"], "ok")
            self.assertGreater(row["ratio"], 0.45)
            self.assertLess(row["ratio"], 0.85)
            self.assertTrue(all(row["start"] <= a < b <= row["end"] for a, b in row["intervals"]))
        self.assertEqual(sum(r["duration_samples"] for r in rows[:-1]), rows[-1]["duration_samples"])
        tone = (10000 * np.sin(2 * np.pi * 440 * np.arange(5 * RATE) / RATE)).astype(np.int16)
        (row,) = detect(tone, [(0, len(tone))])
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["music_status"], "not_run")
        self.assertEqual(row["duration_samples"], 0)
