"""Offline-only DPDFNet-2 checks with optional make_voice.ps1 synthetic speech."""

import io
import json
import tempfile
import threading
import unittest
import wave
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from dataset_workbench import denoise, fetch_denoise

TESTS = Path(__file__).resolve().parents[2] / ".workbench-data" / "tests"
VOICE = TESTS / "t2-voice.wav"
MODEL_READY = denoise.capability()["available"]
RATE = 32_000


def write_wav(path, x, rate=RATE, channels=1):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((channels, 2, rate, 0, "NONE", ""))
        wav.writeframes(np.rint(x * 32768).clip(-32768, 32767).astype("<i2").tobytes())


def read_wav(path):
    with wave.open(str(path), "rb") as wav:
        return np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype(np.float32) / 32768


def snr(clean, y):
    return 20 * np.log10(np.linalg.norm(clean) / np.linalg.norm(clean - y))


def false_activations(x):
    # Only complete 10 ms windows fully inside known silences in make_voice.ps1.
    windows = x[: len(x) // 320 * 320].reshape(-1, 320)
    start = np.arange(len(windows)) * 320
    silent = np.ones(len(windows), bool)
    for a, b in [(16000, 107342), (132942, 179945), (205545, 264805)]:
        silent &= (start + 320 <= a) | (start >= b)
    return np.count_nonzero(np.mean(windows[silent] ** 2, axis=1) > 10 ** (-42 / 10))


class DenoiseTests(unittest.TestCase):
    def setUp(self):
        TESTS.mkdir(parents=True, exist_ok=True)
        folder = tempfile.TemporaryDirectory(dir=TESTS)
        self.addCleanup(folder.cleanup)
        self.src = Path(folder.name) / "原声.wav"
        self.dst = Path(folder.name) / "降噪.wav"
        self.cancel = threading.Event()

    def process(self, callback=None):
        before = self.src.read_bytes()
        steps = []
        try:
            stats = denoise.process(
                self.src,
                self.dst,
                cancel=self.cancel,
                progress=callback or (lambda fraction, _: steps.append(fraction)),
            )
        finally:
            self.assertEqual(before, self.src.read_bytes())
        self.assertEqual(steps, sorted(steps))
        self.assertEqual(steps[-1], 1)
        self.assertEqual(stats["status"], "done")
        self.assertEqual(stats["delay_samples"], 0)
        self.assertEqual(stats["compensation_samples"], 0)
        json.dumps(stats, allow_nan=False)
        with wave.open(str(self.dst), "rb") as wav:
            self.assertEqual(wav.getparams()[:4], (1, 2, RATE, len(read_wav(self.src))))
            self.assertEqual(stats["frames"], wav.getnframes())
        return stats

    def test_missing_and_invalid_assets_no_implicit_download(self):
        folder = self.src.parent / "model"
        write_wav(self.src, np.zeros(RATE))
        with (
            patch.object(denoise, "MODEL_DIR", folder),
            patch.object(fetch_denoise, "MODEL_DIR", folder),
            patch.object(fetch_denoise, "urlopen") as fetch,
            patch.object(denoise, "_load") as load,
            patch("builtins.print"),
        ):
            self.assertFalse(denoise.capability()["available"])
            with self.assertRaisesRegex(ValueError, "未找到"):
                self.process()
            load.assert_not_called()
            fetch.assert_not_called()
            self.assertFalse(folder.exists())
            fetch.return_value = io.BytesIO(b"!" * denoise.ASSETS["LICENSE"][0])
            with self.assertRaisesRegex(ValueError, "校验失败"):
                fetch_denoise.main()
            self.assertFalse(list(folder.iterdir()))
            fake = folder / denoise.FILENAME
            with fake.open("xb") as f:
                f.truncate(denoise.ASSETS[fake.name][0])
            with self.assertRaisesRegex(ValueError, "校验失败"):
                denoise.check_asset(fake)
        self.assertFalse(self.dst.exists())

    @patch.object(denoise, "capability", return_value={"available": True})
    def test_reject_wrong_format_truncation_and_overwrite(self, _):
        with patch.object(denoise, "_load", return_value=(None, "test")) as load:
            for rate, channels, size in [(16000, 1, 1000), (RATE, 2, 1000), (RATE, 1, 0)]:
                write_wav(self.src, np.zeros(size), rate, channels)
                with self.assertRaisesRegex(ValueError, "PCM16"):
                    self.process()
                self.assertFalse(self.dst.exists())
            load.assert_not_called()
            write_wav(self.src, np.zeros(RATE))
            self.src.write_bytes(self.src.read_bytes()[:-20])
            with self.assertRaisesRegex(ValueError, "截断"):
                self.process()
            self.assertFalse(self.dst.exists())
            self.dst.write_bytes(b"keep")
            with self.assertRaisesRegex(ValueError, "已存在"):
                self.process()
            self.assertEqual(self.dst.read_bytes(), b"keep")

    @unittest.skipUnless(find_spec("scipy"), "需要 scipy")
    @patch.object(denoise, "capability", return_value={"available": True})
    def test_cancel_at_entry_midway_or_finish_no_partial_and_retry(self, _):
        # A final block only one sample longer than the crossfade.
        x = np.random.default_rng(24).uniform(-0.5, 0.5, 2 * denoise._STEP + denoise._BLEND + 1)
        write_wav(self.src, x)
        with (
            patch.object(denoise, "_load", return_value=(None, "test")) as load,
            patch.object(denoise, "_enhance", side_effect=lambda _, block: block.copy()) as enhance,
        ):
            self.cancel.set()
            with self.assertRaises(InterruptedError):
                self.process()
            load.assert_not_called()
            for threshold, blocks in [(0.1, 1), (1.0, 3)]:
                self.cancel.clear()
                enhance.reset_mock()
                with self.assertRaises(InterruptedError):
                    self.process(lambda f, _, limit=threshold: self.cancel.set() if f >= limit else None)
                self.assertFalse(self.dst.exists())
                self.assertEqual(enhance.call_count, blocks)
            self.cancel.clear()
            stats = self.process()
            self.assertEqual(stats["blocks"], 3)
            self.assertEqual(stats["observed_delay_samples"], 0)
            self.assertEqual(self.dst.read_bytes(), self.src.read_bytes())

    @unittest.skipUnless(find_spec("scipy"), "需要 scipy")
    @patch.object(denoise, "capability", return_value={"available": True})
    def test_reject_invalid_output_and_unexpected_shift(self, _):
        write_wav(self.src, np.random.default_rng(7).uniform(-0.4, 0.4, RATE))
        with patch.object(denoise, "_load") as load:
            for bad in [lambda x: x[:-1], lambda x: np.full_like(x, np.nan)]:

                def run(x, rate, corrupt=bad):
                    return SimpleNamespace(samples=corrupt(x), sample_rate=rate)

                load.return_value = SimpleNamespace(run=run), "test"
                with self.assertRaisesRegex(ValueError, "数值异常"):
                    self.process()
                self.assertFalse(self.dst.exists())
            with (
                patch.object(denoise, "_enhance", side_effect=lambda _, block: np.roll(block, 160)),
                self.assertRaisesRegex(ValueError, "时间偏移"),
            ):
                self.process()
            self.assertFalse(self.dst.exists())

    @unittest.skipUnless(MODEL_READY, "需要本地 DPDFNet-2")
    def test_cpu_digital_silence_and_incomplete_hop(self):
        write_wav(self.src, np.zeros(RATE + 1))
        stats = self.process()
        self.assertFalse(np.any(read_wav(self.dst)))
        self.assertIsNone(stats["observed_delay_samples"])
        self.assertTrue(stats["warnings"])
        self.assertGreater(stats["tail_padding_samples"], 0)

    @unittest.skipUnless(MODEL_READY and VOICE.is_file(), "需要本地 DPDFNet-2 与合成普通话")
    def test_cpu_speech_clean_and_white_noise(self):
        from scipy.signal import correlate

        dry = read_wav(VOICE)
        noise = np.random.default_rng(4217).normal(size=len(dry)).astype(np.float32)
        wet = dry + noise * (np.linalg.norm(dry) / (np.linalg.norm(noise) * 10 ** (5 / 20)))
        for label, audio in [("clean", dry), ("noisy", wet)]:
            with self.subTest(case=label):
                self.dst = self.src.parent / f"{label}.wav"
                write_wav(self.src, audio)
                stats = self.process()
                self.assertEqual(stats["provider"], "cpu")
                self.assertEqual(stats["blocks"], 2)
                self.assertEqual(stats["clipped"], 0)
                self.assertEqual(stats["observed_delay_samples"], 0)
                out = read_wav(self.dst)
                for span in [slice(None), slice(150000, 175000)]:
                    lag = int(np.argmax(correlate(out[span], dry[span]))) + 1 - len(dry[span])
                    self.assertEqual(lag, 0)
                self.assertGreater(np.corrcoef(dry, out)[0, 1], 0.98)
                self.assertLessEqual(false_activations(out), 2)
                if label == "clean":
                    self.assertGreater(snr(dry, out), 18)
                else:
                    noisy = read_wav(self.src)
                    self.assertEqual(false_activations(noisy), 287)
                    self.assertGreater(snr(dry, out) - snr(dry, noisy), 8)
                    quiet = slice(110000, 130000)
                    self.assertLess(np.linalg.norm(out[quiet]), 0.2 * np.linalg.norm(noisy[quiet]))
