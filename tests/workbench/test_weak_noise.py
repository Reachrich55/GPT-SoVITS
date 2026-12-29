"""T5 model-free noise tests. See noise_benchmark.py for the paired T3 voice benchmark."""

import json
import unittest
from unittest.mock import patch

import numpy as np

from dataset_workbench.broadband import strong_broadband, weak_noise


class WeakNoiseTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(64000) / 32000
        self.white = np.random.default_rng(136).standard_normal(len(self.t))
        self.tone = 0.18 * np.sin(2 * np.pi * 173 * self.t) + 0.06 * np.sin(2 * np.pi * 346 * self.t)

    def mixture(self, noise, snr):
        return self.tone + noise * (np.std(self.tone) / np.std(noise)) * 10 ** (-snr / 20)

    def test_weak_floor_with_continuous_tone_and_no_pause(self):
        frequencies = np.fft.rfftfreq(len(self.t), 1 / 32000)
        spectrum = np.fft.rfft(self.white)
        band = np.fft.irfft(spectrum * ((frequencies >= 300) & (frequencies <= 3400)))
        pink = np.fft.irfft(spectrum / np.sqrt(np.maximum(frequencies, 60)))
        for name, noise in (("white", self.white), ("phone", band), ("pink", pink)):
            for snr in (12, 15, 20, 25):
                with self.subTest(kind=name, snr=snr):
                    audio = self.mixture(noise, snr)
                    self.assertFalse(strong_broadband(audio))
                    evidence = weak_noise(audio)
                    self.assertIsNotNone(evidence)
                    self.assertGreaterEqual(evidence["value"], evidence["threshold"])
                    self.assertGreaterEqual(evidence["floor_dbfs"], evidence["min_dbfs"])
                    self.assertGreaterEqual(evidence["bands"], 2)
                    self.assertIn("dB", evidence["reason"])
                    json.dumps(evidence, allow_nan=False)

    def test_minimum_duration_and_incomplete_samples(self):
        audio = self.mixture(self.white, 15)
        for length in (0, 1, 1023, 1024, 16383):
            self.assertIsNone(weak_noise(audio[:length]))
        evidence = weak_noise(audio[:16384])
        self.assertEqual(evidence["windows"], 16)
        self.assertEqual(evidence, weak_noise(audio[: 16384 + 1023]))

    def test_silence_dc_short_bursts_and_single_transients(self):
        with np.errstate(all="raise"):
            self.assertIsNone(weak_noise(np.zeros(64000, np.int16)))
            self.assertIsNone(weak_noise(np.full(64000, -32768, np.int16)))
            audio = self.tone.copy()
            audio[30000] = 1
            self.assertIsNone(weak_noise(audio))
            burst = self.white * (self.t % 0.8 < 0.10)
            self.assertIsNone(weak_noise(self.mixture(burst, 5)))

    def test_low_pitch_stationary_harmonics_and_changing_gain(self):
        for frequency in (80, 110, 190):
            harmonics = sum(0.08 / k * np.sin(2 * np.pi * frequency * k * self.t) for k in range(1, 45))
            self.assertIsNone(weak_noise(harmonics))
            self.assertIsNone(weak_noise(harmonics * (0.6 + 0.4 * np.sin(10 * self.t))))

    def test_quiet_absolute_and_relative_floors(self):
        self.assertIsNone(weak_noise(self.mixture(self.white, 40)))
        self.assertIsNone(weak_noise(self.mixture(self.white, 15) * 0.005))
        self.assertIsNotNone(weak_noise(self.mixture(self.white, 15) * 0.1))

    def test_bounded_fft_and_non_mutating_pcm16(self):
        pcm = np.rint(self.mixture(self.white, 20) * 32768).astype(np.int16)
        long = np.tile(pcm, 64)[::-1]
        before = long.copy()
        long.flags.writeable = False
        with patch.object(np.fft, "rfft", wraps=np.fft.rfft) as fft:
            evidence = weak_noise(long)
            self.assertEqual(fft.call_args.args[0].shape, (64, 1024))
            self.assertEqual(evidence["windows"], 64)
        np.testing.assert_array_equal(long, before)
        for dtype in (np.float32, np.float64):
            normalized = pcm.astype(dtype) / 32768.0
            self.assertEqual(weak_noise(pcm), weak_noise(normalized))

    def test_invalid_input(self):
        for audio in (np.zeros((32000, 2)), np.zeros(32000, np.int32), np.full(32000, np.nan), np.full(32000, -1.01)):
            with self.assertRaises(ValueError):
                weak_noise(audio)
