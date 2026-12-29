"""Synthetic checks for timing, safeguards and noise evidence. No model or external fixture needed."""

import json
import unittest
from unittest.mock import patch

import numpy as np

from dataset_workbench.intermittent import MAX_SAMPLES, MIN_SAMPLES, detect


class IntermittentTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(21)
        self.t = np.arange(64000) / 32000
        self.tone = 0.15 * np.sin(2 * np.pi * 307 * self.t)

    def bursts(self, intervals, length=64000):
        audio = self.tone[:length].copy()
        for a, b in intervals:
            audio[a:b] += self.rng.normal(0, 0.025, b - a)
        return audio

    def test_nonperiodic_relative_intervals_preserve_gaps(self):
        spans = [(0, 7680), (13500, 16400), (47500, 54000), (57920, 64000)]
        audio = self.bursts(spans)
        hint = detect(audio)
        json.dumps(hint, allow_nan=False)
        self.assertIn("间歇噪声", hint["reason"])
        self.assertIn("气声", hint["reason"])
        self.assertGreaterEqual(hint["value"], hint["threshold"])
        self.assertLessEqual(hint["value"], 30)
        end = 0
        for (a, b), (left, right) in zip(spans, hint["intervals"], strict=True):
            self.assertLessEqual(end, left)
            self.assertLess(left, right)
            self.assertLessEqual(right, len(audio))
            self.assertLessEqual(abs(left - a), 512)
            self.assertLessEqual(abs(right - b), 512)
            end = right

    def test_modulated_noise_in_t5_demo_is_detected(self):
        t = np.arange(160000) / 32000
        envelope = (0.6 + 0.3 * np.sin(18 * t)) * np.square(np.sin(9 * t))
        noise = np.random.default_rng(42).uniform(-12500, 12500, len(t)) * envelope
        signal = np.convolve(noise, [0.25, 0.5, 0.25], mode="same").astype("<i2")
        self.assertTrue(detect(signal[:32000])["intervals"])
        self.assertTrue(detect(signal[32000:76800])["intervals"])

    def test_unaligned_tail_clamps_to_input(self):
        audio = self.bursts([(0, 5120), (56500, 63873)], 63873)
        first, last = detect(audio)["intervals"]
        self.assertEqual(first[0], 0)
        self.assertEqual(last[1], len(audio))

    def test_no_false_alarm_on_silence_tone_pause_and_steady_noise(self):
        silent = np.zeros(64000, np.int16)
        with np.errstate(all="raise"):
            self.assertIsNone(detect(silent))
            self.assertIsNone(detect(np.full(64000, -32768, np.int16)))
            self.assertIsNone(detect(self.tone))
            self.assertIsNone(detect(self.tone * (self.t % 0.5 > 0.12)))
            self.assertIsNone(detect(0.15 * np.sin(2 * np.pi * (307 * self.t + 400 * self.t**2))))
            self.assertIsNone(detect(self.tone + self.rng.normal(0, 0.025, len(self.t))))
            self.assertIsNone(detect(self.bursts([(0, 128), (5400, 5500), (36700, 37000)])))

    def test_bursts_during_pauses_and_fricative_control(self):
        white = self.rng.normal(0, 0.025, len(self.t))
        mask = (self.t % 0.9) < 0.25
        gaps = self.tone * ~mask
        spectrum = np.fft.rfft(white)
        f = np.fft.rfftfreq(len(white), 1 / 32000)
        fricative = np.fft.irfft(spectrum * ((f >= 4000) & (f <= 8500)))
        pink = np.fft.irfft(spectrum / np.sqrt(np.maximum(f, 60) / 500))
        self.assertIsNone(detect(gaps + mask * fricative))
        self.assertEqual(len(detect(gaps + mask * pink)["intervals"]), 3)

    def test_min_max_and_hour_long_input_limits(self):
        self.assertEqual(MIN_SAMPLES, 4096)
        self.assertEqual(MAX_SAMPLES, 32 * 32000)
        self.assertIsNotNone(detect(self.bursts([(512, 2560)], MIN_SAMPLES)))
        limit = np.zeros(MAX_SAMPLES, dtype=np.int16)
        limit[-10240:] = self.rng.integers(-2000, 2000, 10240, dtype=np.int16)
        self.assertEqual(detect(limit)["intervals"][-1][1], MAX_SAMPLES)
        with patch.object(np.fft, "rfft", side_effect=AssertionError("超长或过短不应运行频谱分析")):
            for length in (0, 1, MIN_SAMPLES - 1, MAX_SAMPLES + 1, 3600 * 32000):
                audio = np.broadcast_to(np.int16(128), (length,))
                self.assertIsNone(detect(audio))

    def test_read_only_noncontiguous_pcm_and_float_agree(self):
        pcm = np.rint(self.bursts([(5120, 8704), (27648, 37888)]) * 32768).astype(np.int16)[::-1]
        pcm.flags.writeable = False
        expected = detect(pcm)
        self.assertIsNotNone(expected)
        for dtype in (np.float32, np.float64):
            normalized = pcm.astype(dtype) / 32768
            before = normalized.copy()
            self.assertEqual(detect(normalized), expected)
            np.testing.assert_array_equal(normalized, before)

    def test_invalid_channels_dtype_or_float_samples(self):
        for audio in (np.zeros((6400, 2)), np.zeros(6400, np.int32), np.full(6400, np.nan), np.full(6400, -1.01)):
            with self.assertRaises(ValueError):
                detect(audio)
