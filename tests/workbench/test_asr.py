"""Offline ASR tests. Network responses are simulated; real local inference is opt-in by file presence."""

import hashlib
import io
import json
import tempfile
import threading
import unittest
import wave
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from dataset_workbench import asr, fetch_asr

DATA = Path(__file__).resolve().parents[2] / ".workbench-data" / "tests"
VOICE = DATA / "t2-voice.wav"
READY = {"available": True, "model": asr.MODEL, "reason": ""}


class TestASR(unittest.TestCase):
    def setUp(self):
        self.samples = np.ones(32_000, dtype=np.int16)
        self.samples[:4000] = 0
        self.samples.flags.writeable = False
        self.cancel = threading.Event()
        self.progress = []

    def run_batch(self, intervals, samples=None):
        rows = asr.recognize(
            self.samples if samples is None else samples,
            intervals,
            cancel=self.cancel,
            progress=lambda fraction, note: self.progress.append((fraction, note)),
        )
        self.assertEqual([(row["start"], row["end"]) for row in rows], intervals)
        self.assertTrue(all(row["elapsed_ms"] >= 0 and row["model"] == asr.MODEL for row in rows))
        fractions = [n for n, message in self.progress if message]
        self.assertTrue(all(0 <= n <= 1 for n in fractions))
        self.assertEqual(fractions[-1], 1.0)
        self.assertEqual(fractions, sorted(fractions))
        json.dumps(rows, ensure_ascii=False, allow_nan=False)
        return rows

    def test_absent_assets_and_dependency_do_not_trigger_load_or_download(self):
        with (
            patch.object(asr, "MODEL_DIR", DATA / "no-asr-installed"),
            patch.object(asr, "_load") as load,
            patch.object(fetch_asr, "urlopen") as download,
        ):
            self.assertFalse(asr.availability()["available"])
            rows = self.run_batch([(0, 8_000), (8_000, 32_000)])
            self.assertTrue(all(s["status"] == "not_run" and s["reason"] and not s["text"] for s in rows))
            with patch.object(asr, "check_asset"), patch.object(asr, "find_spec", return_value=None):
                self.assertIn("sherpa_onnx", asr.availability()["reason"])
            load.assert_not_called()
            download.assert_not_called()

    def test_load_failure_is_reported_for_each_sentence(self):
        for exc, status in ((ImportError("未安装"), "not_run"), (RuntimeError("损坏"), "failed")):
            with (
                self.subTest(status=status),
                patch.object(asr, "availability", return_value=READY),
                patch.object(asr, "_load", side_effect=exc),
            ):
                self.progress.clear()
                rows = self.run_batch([(0, 10_000), (10_000, 32_000)])
                self.assertTrue(all(row["status"] == status and str(exc) in row["reason"] for row in rows))

    def test_bad_interval_silence_empty_and_failure_keep_later_sentences(self):
        recognizer = Mock()
        stream = recognizer.create_stream.return_value
        empty = SimpleNamespace(text="  ")
        success = SimpleNamespace(text="你好", tokens=["你", "好"], timestamps=[0.0125, 0.05625])

        recognizer.decode_stream.side_effect = [RuntimeError("测试故障"), None, None]
        recognizer.create_stream.side_effect = [stream, Mock(result=empty), Mock(result=success)]
        engine = recognizer, lambda data, up, down: data[::down]
        original = self.samples.copy()
        intervals = [(-1, 200), (0, 4_000), (4_000, 12_000), (12_000, 20_000), (20_001, 32_000)]
        with patch.object(asr, "availability", return_value=READY), patch.object(asr, "_load", return_value=engine):
            rows = self.run_batch(intervals)
        self.assertEqual([s["status"] for s in rows], ["failed", "empty", "failed", "empty", "done"])
        self.assertFalse(rows[1]["inferred"])
        self.assertIn("测试故障", rows[2]["reason"])
        self.assertTrue(rows[3]["inferred"])
        self.assertTrue(all(row["reason"] and not row["text"] for row in rows[:-1]))
        self.assertEqual(recognizer.decode_stream.call_count, 3)
        self.assertEqual(rows[-1]["tokens"], ["你", "好"])
        self.assertEqual(rows[-1]["token_starts"], [20_401, 21_801])
        np.testing.assert_array_equal(self.samples, original)

    def test_cancellation_before_load_and_after_first_inference(self):
        self.cancel.set()
        with patch.object(asr, "_load") as load, self.assertRaises(InterruptedError):
            self.run_batch([(0, 32_000)])
        load.assert_not_called()
        self.cancel.clear()
        recognizer = Mock()
        recognizer.decode_stream.side_effect = lambda _: self.cancel.set()
        recognizer.create_stream.return_value.result.text = ""
        with (
            patch.object(asr, "availability", return_value=READY),
            patch.object(asr, "_load", return_value=(recognizer, lambda data, up, down: data[::down])),
            self.assertRaises(InterruptedError),
        ):
            self.run_batch([(4_000, 16_000), (16_000, 32_000)])
        self.assertEqual(recognizer.decode_stream.call_count, 1)

    def test_fetch_verifies_before_publish_and_preserves_existing_files(self):
        DATA.mkdir(parents=True, exist_ok=True)
        payload = b"1234"
        assets = {"tokens.txt": (4, hashlib.sha256(payload).hexdigest())}
        with (
            tempfile.TemporaryDirectory(dir=DATA) as tmp,
            patch.dict(asr.ASSETS, assets, clear=True),
            patch.object(fetch_asr, "MODEL_DIR", Path(tmp)),
            patch.object(fetch_asr, "urlopen", side_effect=[io.BytesIO(b"4321"), io.BytesIO(payload)]) as url,
            redirect_stdout(io.StringIO()),
        ):
            with self.assertRaisesRegex(ValueError, "校验失败"):
                fetch_asr.main()
            self.assertFalse(list(Path(tmp).iterdir()))
            fetch_asr.main()
            fetch_asr.main()
            self.assertEqual(url.call_count, 2)
            file = Path(tmp) / "tokens.txt"
            self.assertEqual(file.read_bytes(), payload)
            file.write_bytes(b"keep")
            with self.assertRaises(ValueError):
                fetch_asr.main()
            self.assertEqual(file.read_bytes(), b"keep")

    @unittest.skipUnless(asr.availability()["available"], "未安装本地 Paraformer 或依赖")
    def test_cpu_inference_on_synthetic_samples(self):
        if not VOICE.exists():
            # A clean checkout contains no speech files. Still exercise real inference.
            noise = np.random.default_rng(42).integers(-1000, 1001, size=32_000, dtype=np.int16)
            rows = self.run_batch([(0, len(noise))], noise)
            self.assertTrue(rows[0]["inferred"])
            self.assertIn(rows[0]["status"], {"done", "empty"})
            return
        with wave.open(str(VOICE), "rb") as wav:
            self.assertEqual(wav.getparams()[:4], (1, 2, 32_000, 290_405))
            samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
        intervals = [(16_000, 107_342), (132_942, 179_945), (205_545, 264_805)]
        rows = self.run_batch(intervals, samples)
        self.assertEqual([s["text"] for s in rows], ["你好欢迎使用语音工作台", "今天天气很好", "我们一起去公园散步"])
        for row in rows:
            self.assertEqual((row["status"], row["provider"], row["inferred"]), ("done", "cpu", True))
            self.assertEqual(len(row["token_starts"]), len(row["text"]))
            self.assertTrue(all(row["start"] <= s < row["end"] for s in row["token_starts"]))
