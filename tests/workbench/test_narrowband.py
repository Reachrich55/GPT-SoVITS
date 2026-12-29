"""Synthetic 32 kHz inputs and regression cases for narrowband review hints."""

import json
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from dataset_workbench.narrowband import MAX_SAMPLES, MIN_SAMPLES, _confirmed, detect


class NarrowbandTests(unittest.TestCase):
    def setUp(self):
        size = 63917
        self.t = np.arange(size) / 32000
        self.tone = 0.12 * np.sin(2 * np.pi * 227 * self.t)
        self.f = np.fft.rfftfreq(size, 1 / 32000)
        self.spectrum = np.fft.rfft(np.random.default_rng(217).standard_normal(size))
        self.spans = [(0, 3200), (10247, 15532), (34721, 43012), (57019, size)]
        self.gate = np.zeros(size)
        for a, b in self.spans:
            self.gate[a:b] = 1

    def noise(self, low=900, high=1500):
        return np.fft.irfft(self.spectrum * ((self.f >= low) & (self.f < high)), n=len(self.t))

    def test_localization_at_start_middle_and_partial_last_frame(self):
        evidence = detect(self.tone + self.noise() * self.gate * 0.2)
        json.dumps(evidence, allow_nan=False)
        self.assertEqual(evidence["threshold"], 10.0)
        self.assertGreaterEqual(evidence["value"], evidence["threshold"])
        for text in ("900–1500 Hz", "10 dB", "6 个有效窗", "20 dB", "人声共振"):
            self.assertIn(text, evidence["reason"])
        intervals = evidence["intervals"]
        self.assertEqual(intervals[0][0], 0)
        self.assertEqual(intervals[-1][1], len(self.t))
        previous = -1
        for (a, b), (start, end) in zip(self.spans, intervals, strict=True):
            self.assertLess(previous, start)
            self.assertLess(start, end)
            self.assertLessEqual(abs(start - a), 3 * 512)
            self.assertLessEqual(abs(end - b), 3 * 512)
            previous = end

    def test_short_resonances_cannot_pool_anchors_between_events(self):
        marked = np.ones(18, dtype=bool)
        marked[[5, 6, 13, 14, 17]] = False
        contrast = np.full(18, 11.0)
        # Five windows just below 20 dB, six moderate windows, then a short 20 dB peak.
        contrast[:5] = 99.99
        contrast[16] = 100.0
        intervals, peak = _confirmed(marked, marked, contrast, 20 * 512)
        self.assertEqual(intervals, [[8 * 512, 14 * 512], [16 * 512, 18 * 512]])
        self.assertEqual(peak, 100.0)
        support = marked.copy()
        support[10] = False
        contrast[16] = 99.99
        self.assertEqual(_confirmed(marked, support, contrast, 20 * 512), ([], 0.0))

    def test_band_edges_and_out_of_band_fricatives(self):
        for low, high in ((800, 1400), (1000, 1600), (1000, 1400)):
            with self.subTest(low=low, high=high):
                self.assertIsNotNone(detect(self.tone + self.noise(low, high) * self.gate * 0.2))
        for low, high in ((300, 890), (1510, 2200), (4000, 8500)):
            with self.subTest(low=low, high=high):
                self.assertIsNone(detect(self.tone + self.noise(low, high) * self.gate * 0.2))
        self.assertIsNone(detect(self.tone + self.noise(2000, 10000) * np.abs(self.tone)))
        self.assertIsNone(detect(self.tone + self.noise() * 0.2))

    def test_tones_harmonics_and_pitch_glide(self):
        for pitch in (900, 1000, 1200, 1370, 1500):
            self.assertIsNone(detect(self.tone + 0.25 * self.gate * np.sin(2 * np.pi * pitch * self.t)))
        for pitch in (57, 65, 81, 89, 128, 192, 270, 334):
            # A low fundamental with many harmonics concentrated near a vowel formant.
            harmonics = sum(
                np.exp(-(((pitch * k - 1200) / 230) ** 2)) * np.sin(2 * np.pi * pitch * k * self.t)
                for k in range(1, 26)
            )
            self.assertIsNone(detect(self.tone + 0.1 * self.gate * harmonics))
        glide = np.cos(self.t * 2 * np.pi * (1000 + 20 * self.t))
        self.assertIsNone(detect(self.tone + 0.2 * self.gate * glide))

    def test_sparse_and_dense_input_bounds(self):
        short = self.tone[:MIN_SAMPLES].copy()
        short[:2048] += self.noise()[:2048] * 0.2
        self.assertIsNotNone(detect(short))
        maximum = np.zeros(MAX_SAMPLES)
        maximum[-8192:] = self.noise()[-8192:] * 0.2
        self.assertEqual(detect(maximum)["intervals"][-1][1], MAX_SAMPLES)
        with patch.object(np.fft, "rfft", side_effect=AssertionError("不应运行频谱分析")):
            for size in (0, 1, MIN_SAMPLES - 1, MAX_SAMPLES + 1, 3600 * 32000):
                self.assertIsNone(detect(np.broadcast_to(np.int16(123), (size,))))
            self.assertIsNone(detect(np.zeros(32000, dtype=np.int16)))
            self.assertIsNone(detect(self.noise() * self.gate * 0.0001))

    def test_float_and_readonly_strided_pcm_are_unchanged(self):
        pcm = np.rint((self.tone + self.noise() * self.gate * 0.2) * 32768).astype(np.int16)[::-1]
        pcm.flags.writeable = False
        expected = detect(pcm)
        self.assertIsNotNone(expected)
        for dtype in (np.float32, np.float64):
            audio = pcm.astype(dtype) / 32768.0
            before = audio.copy()
            self.assertEqual(detect(audio), expected)
            np.testing.assert_array_equal(audio, before)

    def test_bad_channels_type_or_samples(self):
        for audio in (np.zeros((6400, 2)), np.zeros(6400, np.int32), np.full(6400, np.nan), np.full(6400, -1.01)):
            with self.assertRaises(ValueError):
                detect(audio)

    def test_t3_dry_resonances_and_overlapping_speech(self):
        data = Path(__file__).resolve().parents[2] / ".workbench-data" / "tests"
        clips = []
        for voice in ("zh", "kangkang"):
            path = data / f"t3-{voice}-5.wav"
            if not path.exists():
                self.skipTest("需先生成 T3 合成音色样例")
            with wave.open(str(path), "rb") as source:
                self.assertEqual(source.getparams()[:3], (1, 2, 32000))
                clip = np.frombuffer(source.readframes(source.getnframes()), "<i2")
            self.assertIsNone(detect(clip))
            clips.append(clip)
        size = min(map(len, clips))
        mix = 0.5 * (clips[0][:size].astype(float) + clips[1][:size])
        self.assertIsNone(detect(np.rint(mix).astype(np.int16)))
