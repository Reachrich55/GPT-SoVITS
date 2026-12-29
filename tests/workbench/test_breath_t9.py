"""Regression checks for the low-dynamic-range breath screen."""

import json
import unittest
from unittest.mock import patch

import numpy as np

from dataset_workbench import breath, quality


def speech(width=0.35, phase=0, burst=False):
    t = np.arange(64000) / 32000
    rng = np.random.default_rng(27)
    f = np.fft.rfftfreq(len(t), 1 / 32000)
    hiss = np.fft.irfft(np.fft.rfft(rng.normal(size=len(t))) * ((f > 2000) & (f < 10000)))
    sound = np.sin(2 * np.pi * 230 * t) * (1 + width * np.sin(6 * np.pi * t))
    sound += 0.55 * hiss * (1 + width * np.sin(6 * np.pi * t + phase))
    if burst:
        sound += ((t > 1) & (t < 1.16)) * rng.normal(size=len(t)) * 0.35
    return np.rint(8500 * sound).clip(-32768, 32767).astype("<i2")


class BreathTracking(unittest.TestCase):
    def test_soft_modulation_needs_full_envelope_agreement(self):
        for width in (0.32, 0.35, 0.4):
            x = speech(width)
            x.flags.writeable = False
            info = breath.coupled(x)
            self.assertTrue(4 <= info["dynamic_db"] < 6)
            self.assertGreaterEqual(info["envelope_correlation"], 0.9)
            json.dumps(info, allow_nan=False)
        self.assertNotIn("dynamic_db", breath.coupled(speech(0.6)))

    def test_insufficient_variation_delayed_hiss_or_bursts(self):
        for clip in (speech(0), speech(0.23), speech(phase=0.9), speech(burst=True), speech()[: 512 * 30]):
            self.assertIsNone(breath.coupled(clip))

    def test_discounted_evidence_retained_and_other_alerts_independent(self):
        result = {"reason": "测试", "threshold": 10, "value": 12, "intervals": [[512, 4608]]}
        with (
            patch.object(quality.intermittent, "detect", return_value=result),
            patch.object(quality.narrowband, "detect", return_value=result),
        ):
            strong, hint, info = quality.inspect_noise(speech(), 2048)
            self.assertFalse(strong)
            self.assertIsNone(hint)
            self.assertEqual(set(info["sources"]), {"narrowband"})
            self.assertEqual(info["breath_like"]["intermittent"]["intervals"], [[2560, 6656]])
            self.assertEqual(info["intervals"], [[2560, 6656]])
            with patch.object(quality, "strong_broadband", return_value=True):
                strong, _, info = quality.inspect_noise(speech())
                self.assertTrue(strong)
                self.assertNotIn("breath_like", info)
                self.assertIn("intermittent", info["sources"])
