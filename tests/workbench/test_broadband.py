"""Strong broadband noise checks and an optional sweep over four synthetic T3 voices."""

import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from dataset_workbench.broadband import strong_broadband

DATA = Path(__file__).resolve().parents[2] / ".workbench-data" / "tests"


def evaluate_voices():
    """Return detections per 24 clips, first clean, then at nominal SNRs in dB."""
    clips = []
    for voice in ("zh", "yaoyao", "kangkang", "en"):
        for i in range(6):
            with wave.open(str(DATA / f"t3-{voice}-{i}.wav"), "rb") as wav:
                if wav.getparams()[:3] != (1, 2, 32000):
                    raise ValueError("合成样例应为 32 kHz 单声道 PCM16")
                clips.append(np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype(float))
    rng = np.random.default_rng(425)
    counts = {}
    for snr in (None, -3, 0, 3, 6, 9, 12, 15):
        hits = 0
        for x in clips:
            y = x if snr is None else x + rng.normal(0, np.std(x) * 10 ** (-snr / 20), len(x))
            # Set a common peak without clipping, quantize just like the review benchmark.
            samples = np.rint(y * 20000 / np.max(np.abs(y))).astype(np.int16)
            hits += strong_broadband(samples)
        counts[snr] = hits
    return counts


class BroadbandTests(unittest.TestCase):
    def setUp(self):
        self.noise = np.random.default_rng(1234).normal(0, 0.1, 1024)
        self.tone = 0.25 * np.sin(2 * np.pi * 440 * np.arange(1024) / 32000)

    def test_minimum_complete_active_windows(self):
        signal = np.tile(self.noise, 5)
        for length in (0, 1, 1023, 1024, 5119):
            with self.subTest(length=length):
                self.assertIs(strong_broadband(signal[:length]), False)
        self.assertIs(strong_broadband(signal), True)
        self.assertFalse(strong_broadband(np.pad(signal[:-1024], (0, 10240))))
        self.assertTrue(strong_broadband(np.pad(signal, (0, 10240))))

    def test_half_the_active_windows_is_inclusive(self):
        self.assertTrue(strong_broadband(np.tile([self.noise, self.tone], (3, 1)).ravel()))
        self.assertFalse(strong_broadband(np.concatenate([self.noise] * 3 + [self.tone] * 4)))

    def test_dc_level_gate_and_narrowband_high_frequency(self):
        unit = self.noise / np.std(self.noise)
        floor = 10 ** (-45 / 20)
        self.assertFalse(strong_broadband(np.tile(0.4 + 0.99 * floor * unit, 5)))
        self.assertTrue(strong_broadband(np.tile(0.4 + 1.01 * floor * unit, 5)))
        self.assertFalse(strong_broadband(np.sin(2 * np.pi * 12000 * np.arange(32000) / 32000)))
        with np.errstate(all="raise"):
            self.assertFalse(strong_broadband(np.zeros(32000, dtype=np.int16)))
            self.assertFalse(strong_broadband(np.full(32000, -32768, dtype=np.int16)))
            # Only the two zero-weight Hann endpoints contain power.
            impulse = np.zeros(1024)
            impulse[0], impulse[-1] = 1, -1
            self.assertFalse(strong_broadband(np.tile(impulse, 5)))

    def test_readonly_pcm16_and_strided_floats_agree_without_mutation(self):
        pcm = np.rint(np.tile(self.noise, 12) * 32768).astype(np.int16)
        for dtype in (np.int16, np.float32, np.float64):
            with self.subTest(dtype=dtype):
                samples = pcm if dtype == np.int16 else pcm.astype(dtype) / 32768.0
                samples = samples[::-1]
                original = samples.copy()
                samples.flags.writeable = False
                self.assertIs(strong_broadband(samples), True)
                np.testing.assert_array_equal(samples, original)

    def test_long_audio_samples_the_tail_and_bounds_fft_size(self):
        samples = np.zeros(4096 * 1024 + 511, dtype=np.int16)
        samples[2048 * 1024 : -511].reshape(-1, 1024)[:] = np.rint(self.noise * 32768)
        with patch.object(np.fft, "rfft", wraps=np.fft.rfft) as fft:
            self.assertTrue(strong_broadband(samples))
            self.assertEqual(fft.call_args.args[0].shape, (32, 1024))

    def test_invalid_input(self):
        for samples in (np.zeros((6400, 2)), np.zeros(6400, np.int32), np.full(6400, np.nan), np.full(6400, 1.1)):
            with self.assertRaises(ValueError):
                strong_broadband(samples)

    def test_synthetic_voices_at_seven_noise_levels(self):
        try:
            hits = evaluate_voices()
        except FileNotFoundError:
            self.skipTest("请先运行 tests/workbench/make_t3_voices.ps1 生成 24 条合成音色样例")
        self.assertEqual(hits[None], 0)
        self.assertEqual(hits[-3], 24)
        self.assertGreater(hits[0], hits[6])
        self.assertGreater(hits[6], hits[15])
