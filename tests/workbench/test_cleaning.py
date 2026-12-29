"""No downloads. Full separation regression requires the local synthetic T2 voice fixture."""

import json
import subprocess
import tempfile
import threading
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from dataset_workbench import cleaning, media

TESTS = Path(__file__).resolve().parents[2] / ".workbench-data" / "tests"
VOICE = TESTS / "t2-voice.wav"
AVAILABLE = cleaning.availability()


def write_wav(path, samples):
    samples = np.asarray(samples).reshape(len(samples), -1)
    with wave.open(str(path), "wb") as wav:
        wav.setparams((samples.shape[1], 2, 32000, 0, "NONE", ""))
        wav.writeframes((samples * 32768).clip(-32768, 32767).astype("<i2").tobytes())


def read_wav(path):
    with wave.open(str(path), "rb") as wav:
        return np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype(np.float32) / 32768


def corr(x, y):
    return np.corrcoef(x, y)[0, 1]


def echo(x):
    signal = x.copy()
    for delay, gain in [(2230, 0.6), (3348, 0.4), (4956, 0.27), (7006, 0.18), (9202, 0.12)]:
        signal[delay:] += x[:-delay] * gain
    return signal * 0.72


class CleaningTests(unittest.TestCase):
    def setUp(self):
        TESTS.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=TESTS)
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.input = self.folder / "原声.wav"
        self.output = self.folder / "净化.wav"
        self.cancel = threading.Event()
        self.frames = 64037
        self.dry = np.zeros(self.frames, np.float32)
        self.dry[6000:43000] = np.random.default_rng(42).normal(size=37000)
        self.dry *= 0.6 / np.max(np.abs(self.dry))
        write_wav(self.input, self.dry)

    def process(self, *, source=None, index=0, frames=None, separation=False, dereverb=False, progress=None):
        steps = []
        result = cleaning.process(
            source or self.input,
            index,
            self.output,
            frames or self.frames,
            separation=separation,
            dereverb=dereverb,
            cancel=self.cancel,
            progress=progress or (lambda fraction, note: steps.append(fraction)),
        )
        self.assertEqual(steps, sorted(steps))
        self.assertEqual(steps[-1], 1)
        self.assertEqual(result["frames"], frames or self.frames)
        self.assertEqual(result["audio_index"], index)
        self.assertEqual(result["delay_samples"], 0)
        json.dumps(result, allow_nan=False)
        with wave.open(str(self.output), "rb") as out:
            self.assertEqual(out.getparams()[:4], (1, 2, 32000, frames or self.frames))
        return result

    def test_bypass_without_engine_or_download(self):
        with patch("importlib.util.find_spec", return_value=None), patch.object(cleaning, "_session") as load:
            self.assertFalse(cleaning.availability()["separation"]["available"])
            self.assertFalse(cleaning.availability()["dereverb"]["available"])
            with self.assertRaisesRegex(ValueError, "onnxruntime"):
                self.process(separation=True)
            self.assertFalse(self.output.exists())
            result = self.process()
            load.assert_not_called()
        self.assertEqual(result["separation"]["status"], "not_run")
        self.assertEqual(result["dereverb"]["status"], "not_run")
        self.assertEqual(self.input.read_bytes(), self.output.read_bytes())
        with self.assertRaisesRegex(ValueError, "已存在"):
            self.process()
        self.assertEqual(self.input.read_bytes(), self.output.read_bytes())

    def test_reject_missing_or_wrong_stem_weights(self):
        fake = self.folder / "instrumental.onnx"
        with patch.object(cleaning, "MODEL", fake):
            self.assertFalse(cleaning.availability()["separation"]["available"])
            with self.assertRaisesRegex(ValueError, "人声模型"):
                self.process(separation=True)
            fake.write_bytes(b"instrumental")
            with (
                patch.object(cleaning, "MODEL_BYTES", fake.stat().st_size),
                self.assertRaisesRegex(ValueError, "校验不符"),
            ):
                cleaning.checked_model(fake)
        self.assertFalse(self.output.exists())

    def test_wrong_track_length_or_cancelled(self):
        with self.assertRaisesRegex(ValueError, "轨道"):
            self.process(index=5)
        with self.assertRaisesRegex(ValueError, "长度"):
            self.process(frames=self.frames + 123)
        self.cancel.set()
        with self.assertRaises(InterruptedError):
            self.process()
        self.assertFalse(self.output.exists())

    @unittest.skipUnless(AVAILABLE["dereverb"]["available"], "需要 scipy")
    def test_midway_cancel_failure_and_retry(self):
        before = self.input.read_bytes()

        def stop_on_wpe(_fraction, note):
            if "WPE" in note:
                self.cancel.set()

        with self.assertRaises(InterruptedError):
            self.process(dereverb=True, progress=stop_on_wpe)
        self.assertFalse(self.output.exists())
        self.cancel.clear()
        with (
            patch.object(cleaning, "_dereverb", side_effect=RuntimeError("模拟异常")),
            self.assertRaisesRegex(ValueError, "模拟异常"),
        ):
            self.process(dereverb=True)
        self.assertFalse(self.output.exists())
        with self.assertRaisesRegex(ValueError, "时长不符"):
            self.process(dereverb=True, frames=self.frames - 60)
        self.assertEqual(self.input.read_bytes(), before)
        self.process()
        self.assertEqual(self.output.read_bytes(), before)

    @unittest.skipUnless(AVAILABLE["dereverb"]["available"], "需要 scipy")
    def test_digital_silence_stays_silent(self):
        write_wav(self.input, np.zeros(self.frames, dtype=np.float32))
        with patch.object(cleaning, "_dereverb") as engine:
            stats = self.process(dereverb=True)
        engine.assert_not_called()
        self.assertEqual(stats["dereverb"]["status"], "not_run")
        self.assertTrue(stats["warnings"])
        self.assertFalse(read_wav(self.output).any())

    @unittest.skipUnless(AVAILABLE["dereverb"]["available"], "需要 scipy")
    def test_wpe_without_model_reduces_echo(self):
        wet = echo(self.dry)
        write_wav(self.input, wet)
        with patch.object(cleaning, "MODEL", self.folder / "missing.onnx"):
            result = self.process(dereverb=True)
        self.assertEqual(result["separation"]["status"], "not_run")
        self.assertEqual(result["dereverb"]["model"], "WPE")
        cleaned = read_wav(self.output)
        tail = slice(43600, 50000)
        self.assertGreater(corr(self.dry, cleaned), corr(self.dry, wet) + 0.015)
        self.assertLess(np.linalg.norm(cleaned[tail]), 0.9 * np.linalg.norm(wet[tail]))

    @unittest.skipUnless(AVAILABLE["dereverb"]["available"] and VOICE.is_file(), "需要本地合成普通话与 scipy")
    def test_synthetic_speech_wpe(self):
        dry = read_wav(VOICE)
        dry *= 0.6 / np.max(np.abs(dry))
        wet = echo(dry)
        write_wav(self.input, wet)
        self.process(frames=len(dry), dereverb=True)
        cleaned = read_wav(self.output)
        self.assertGreater(corr(dry, cleaned), corr(dry, wet) + 0.02)
        tail = slice(108100, 126000)
        self.assertLess(np.linalg.norm(cleaned[tail]), 0.95 * np.linalg.norm(wet[tail]))

    @unittest.skipUnless(AVAILABLE["separation"]["available"] and VOICE.is_file(), "需要本地 Voc_FT 与合成普通话")
    def test_real_cpu_model_direct_voice_stem_and_combination(self):
        from scipy.signal import correlate

        dry = read_wav(VOICE)
        dry *= 0.6 / np.max(np.abs(dry))
        t = np.arange(len(dry)) / 32000

        def tone(freq):
            return np.sin(2 * np.pi * t * freq)

        left = 0.085 * tone(500) + 0.07 * tone(1340)
        right = 0.09 * tone(740) + 0.06 * tone(1880)
        bg = (left + right) / 2
        write_wav(self.input, np.column_stack([dry + left, dry + right]))
        other = self.folder / "错误音轨.wav"
        write_wav(other, bg)
        source = self.folder / "双音轨.mkv"
        subprocess.run(
            [
                media._tool("ffmpeg"),
                "-nostdin",
                "-v",
                "error",
                "-n",
                "-i",
                str(other),
                "-i",
                str(self.input),
                "-map",
                "0:a",
                "-map",
                "1:a",
                "-c",
                "copy",
                str(source),
            ],
            check=True,
            timeout=30,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        for dereverb in [False, True]:
            self.output = self.folder / f"voice-{dereverb}.wav"
            result = self.process(source=source, index=1, separation=True, dereverb=dereverb, frames=len(dry))
            self.assertEqual(result["decoded_channels"], 2)
            self.assertEqual(result["device"], "CPU")
            self.assertEqual(result["separation"]["stem"], "Vocals")
            self.assertEqual(result["dereverb"]["status"], "done" if dereverb else "not_run")
            out = read_wav(self.output)
            self.assertGreater(corr(out, dry), 0.9)
            self.assertGreater(corr(out, dry), corr(dry + bg, dry) + 0.15)
            self.assertLess(abs(corr(out, bg)), 0.1)
            self.assertEqual(int(correlate(out, dry).argmax()) - (len(dry) - 1), 0)
