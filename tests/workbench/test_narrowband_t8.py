"""Synthetic event localization regressions with no models or recordings."""

import json
import unittest

import numpy as np

from dataset_workbench.narrowband import detect


class NarrowbandLocalizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # These non-aligned gates have different durations and separations. The
        # flanking bands partially mask the second event without changing its power.
        rng = np.random.default_rng(81)
        size = 95777
        samples = np.arange(size)
        cls.time = samples / 32000
        frequencies = np.fft.rfftfreq(size, 1 / 32000)

        def noise(lo, hi):
            spectrum = np.fft.rfft(rng.normal(size=size))
            band = np.fft.irfft(spectrum * ((frequencies > lo) & (frequencies < hi)), n=size)
            return band / (band.std() * 40)

        cls.tone = 0.14 * np.sin(2 * np.pi * 240 * cls.time)
        cls.band = noise(900, 1500)
        cls.sides = noise(400, 900) + noise(1500, 1950)
        cls.masked = cls.band + 0.4 * cls.sides
        cls.truth = [(6400, 13568), (27136, 33920), (50050, 56199), (77000, 88000)]
        cls.gates = [(samples >= a) & (samples < b) for a, b in cls.truth]
        cls.first = cls.tone + cls.band * cls.gates[0]

    def assert_locations(self, result, spans):
        self.assertIsNotNone(result)
        previous = -1
        for (a, b), (start, end) in zip(spans, result["intervals"], strict=True):
            self.assertLess(previous, start)
            self.assertLess(start, end)
            self.assertLessEqual(abs(a - start), 1024)
            self.assertLessEqual(abs(b - end), 1024)
            previous = end

    def test_only_a_confirmed_burst_can_unlock_recovery(self):
        other = self.masked * self.gates[1]
        self.assertIsNone(detect(self.tone + other))
        self.assert_locations(detect(self.first), self.truth[:1])
        result = detect(self.first + other)
        self.assert_locations(result, self.truth[:2])
        self.assertIn("补查", result["reason"])
        self.assertEqual(result["value"], detect(self.first)["value"])
        json.dumps(result, allow_nan=False)

    def test_multiple_regions_keep_their_own_bounds_in_read_only_pcm(self):
        audio = self.first + self.masked * self.gates[1] + self.band * (self.gates[2] | self.gates[3])
        pcm = np.rint(audio * 32768).astype(np.int16)
        pcm.flags.writeable = False
        result = detect(pcm)
        self.assert_locations(result, self.truth)
        self.assertEqual(detect(pcm.astype(np.float32) / 32768.0), result)

    def test_a_dissimilar_quiet_patch_does_not_become_another_event(self):
        audio = self.first + self.masked * self.gates[1] + 0.2 * self.masked * self.gates[2]
        self.assert_locations(detect(audio), self.truth[:2])

    def test_unrelated_tone_adjacent_bands_and_wider_noise_are_rejected(self):
        tone = 0.15 * np.sin(2 * np.pi * 1210 * self.time)
        audio = (
            self.first + tone * self.gates[1] + self.sides * self.gates[2] + (self.band + self.sides) * self.gates[3]
        )
        self.assert_locations(detect(audio), self.truth[:1])

    def test_quiet_gap_separates_two_bursts(self):
        audio = self.tone.copy()
        spans = [(10000, 18000), (22096, 30000)]
        for a, b in spans:
            audio[a:b] += self.band[a:b]
        self.assert_locations(detect(audio), spans)
