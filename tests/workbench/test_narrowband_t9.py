"""Synthetic weak-burst, breathing and resonant-voice regressions."""

import json
import unittest

import numpy as np

from dataset_workbench.narrowband import detect


class WeakNarrowbandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(1)
        size = 64000
        frequencies = np.fft.rfftfreq(size, 1 / 32000)

        def noise(lo, hi):
            spectrum = np.fft.rfft(rng.normal(size=size))
            band = np.fft.irfft(spectrum * ((frequencies > lo) & (frequencies < hi)))
            return band / band.std()

        cls.samples = np.arange(size)
        cls.tone = 0.12 * np.sin(2 * np.pi * 223 * (cls.samples / 32000))
        cls.band = noise(900, 1500)
        cls.sides = noise(500, 900) + noise(1500, 1900)
        cls.air = noise(2000, 10000)
        cls.first = (16384, 20992)
        cls.second = (42816, 50137)

    def burst(self, span, db, mask=0):
        # db controls the level of the target noise relative to the carrier
        # while the gate is open. Vary the adjacent-band masker separately.
        a, b = span
        gate = (self.samples >= a) & (self.samples < b)
        return gate * (self.band + mask * self.sides) * self.tone.std() * 10 ** (-db / 20)

    def assert_locations(self, evidence, spans):
        self.assertIsNotNone(evidence)
        for (a, b), (start, end) in zip(spans, evidence["intervals"], strict=True):
            self.assertLessEqual(abs(a - start), 512)
            self.assertLessEqual(abs(b - end), 512)

    def test_weak_flat_burst_explains_its_own_gate_in_read_only_pcm(self):
        for db in (25, 30):
            with self.subTest(db=db):
                audio = self.tone + self.burst(self.first, db, 0.22)
                pcm = np.rint(audio * 32768).astype(np.int16)
                pcm.flags.writeable = False
                evidence = detect(pcm)
                self.assert_locations(evidence, [self.first])
                self.assertEqual(evidence, detect(pcm.astype(float) / 32768))
                self.assertIn("弱信号", evidence["reason"])
                self.assertIn("5 个窗", evidence["reason"])
                self.assertGreaterEqual(evidence["value"], evidence["threshold"])
                json.dumps(evidence, allow_nan=False)

    def test_masked_second_burst_needs_a_reference(self):
        for db in (25, 30):
            with self.subTest(db=db):
                masked = self.tone + self.burst(self.second, db, 0.55)
                self.assertIsNone(detect(masked))
                evidence = detect(masked + self.burst(self.first, db, 0.22))
                self.assert_locations(evidence, [self.first, self.second])
                self.assertIsNone(detect(self.tone + self.burst(self.first, db, 1.0)))

    def test_two_breath_envelopes_do_not_hide_true_bursts(self):
        rms = np.sqrt(np.convolve(self.tone**2, np.ones(256) / 256, mode="same"))
        for envelope in (np.abs(self.tone), rms):
            air = self.air * envelope
            breath = self.tone + air * (self.tone.std() / air.std() * 10 ** (-5 / 20))
            self.assertIsNone(detect(breath))
            self.assert_locations(detect(breath + self.burst(self.first, 15)), [self.first])

    def test_dense_low_harmonics_remain_stationary_even_at_weak_levels(self):
        time = np.arange(63917) / 32000
        carrier = 0.12 * np.sin(2 * np.pi * 227 * time)
        gate = np.zeros_like(time)
        for a, b in ((0, 3200), (10247, 15532), (34721, 43012), (57019, len(time))):
            gate[a:b] = 1
        for pitch in (45, 47, 58, 63, 69, 86, 88, 94, 96):
            harmonics = sum(
                np.exp(-(((pitch * k - 1200) / 230) ** 2)) * np.sin(2 * np.pi * pitch * k * time) for k in range(1, 38)
            )
            for gain in (0.002, 0.006, 0.018, 0.1):
                with self.subTest(pitch=pitch, gain=gain):
                    audio = carrier + gain * harmonics * gate
                    self.assertIsNone(detect(audio / max(1.0, np.abs(audio).max() / 0.95)))

    def test_moving_voice_resonances_do_not_trigger(self):
        # A changing pitch under a strong formant can also produce a moving
        # spectrum. Keep the model-free suite independent of the SAPI banks.
        t = np.arange(32000) / 32000
        for base, depth in ((90, 20), (130, 60), (185, 40), (185, 60), (220, 60)):
            with self.subTest(base=base, depth=depth):
                pitch = base + depth * np.sin(2 * np.pi * 4 * t)
                phase = np.cumsum(pitch) / 32000
                x = sum(
                    np.exp(-(((k * pitch - 1200) / 300) ** 2)) * np.sin(2 * np.pi * k * phase) for k in range(1, 30)
                )
                x += 0.35 * sum(np.sin(2 * np.pi * k * phase) for k in range(3, 8))
                x *= np.sin(np.pi * t) ** 2
                self.assertIsNone(detect(0.8 * x / np.max(np.abs(x))))
