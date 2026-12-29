"""Regression tests for combined evidence on immutable 32 kHz audio."""

import io
import json
import unittest
from unittest.mock import patch

import numpy as np

from dataset_workbench import breath, intermittent, quality, review
from dataset_workbench.server import Workspace


def synthetic(seed=108):
    rate = 32000
    t = np.arange(3 * rate) / rate
    rng = np.random.default_rng(seed)

    def band(a, b):
        f = np.fft.rfftfreq(len(t), 1 / rate)
        return np.fft.irfft(np.fft.rfft(rng.normal(size=len(t))) * ((f >= a) & (f < b)))

    def mix(x, n, snr):
        z = x + n * (np.std(x) / np.std(n)) * 10 ** (-snr / 20)
        return z / np.max(abs(z)) * 0.8

    def pcm(x):
        return np.rint(x * 32768).astype("<i2")

    phase = 2 * np.pi * (148 * t + 4 * t**2)
    env = 0.04 + 0.8 * (np.sin(8 * t) ** 4)
    x = env * sum(np.sin(i * phase) / i for i in range(1, 14))
    soft = mix(x, abs(x) * band(2000, 10000), 5)
    gate = ((t > 0.35) & (t < 0.62)) | ((t > 2.3) & (t < 2.62))
    narrow = band(900, 1500) * gate
    return [
        pcm(z)
        for z in (
            soft,
            mix(x, narrow, 15),
            mix(soft, narrow, 15),
            mix(soft, gate * rng.normal(size=len(t)), 15),
            mix(x, gate * rng.normal(size=len(t)), 15),
        )
    ]


class CombinedNoise(unittest.TestCase):
    def test_tracking_and_separate_bursts(self):
        soft, narrow, mixed, bursts, wide = synthetic()
        self.assertIsNotNone(breath.coupled(soft))
        self.assertIsNone(breath.coupled(bursts))
        self.assertIsNone(breath.coupled(wide))
        self.assertIsNone(breath.coupled(soft[:4096]))
        self.assertIsNone(breath.coupled(np.zeros_like(soft)))
        self.assertIsNone(breath.coupled(np.zeros(33 * 32000, dtype=np.int16)))
        for x in (narrow, mixed, bursts, wide):
            before = x.copy()
            x.flags.writeable = False
            _, _, evidence = quality.inspect_noise(x, 32000)
            self.assertTrue(evidence["intervals"])
            self.assertTrue(all(32000 <= a < b <= 128000 for a, b in evidence["intervals"]))
            np.testing.assert_array_equal(x, before)
        self.assertTrue(quality.inspect_noise(narrow)[2]["sources"]["narrowband"]["intervals"])

    def test_breath_like_candidates_keep_evidence_without_alerting(self):
        soft = synthetic()[0]
        weak = {"value": -23, "threshold": -32, "reason": "持续候选", "floor_dbfs": -40}
        hit = {"value": 17, "threshold": 12, "reason": "间歇候选", "intervals": [[4000, 8400]]}
        with (
            patch.object(quality, "weak_noise", return_value=weak),
            patch.object(intermittent, "detect", return_value=hit),
        ):
            s, w, info = quality.inspect_noise(soft, 125)
        self.assertFalse(s)
        self.assertIsNone(w)
        self.assertFalse(info["intervals"])
        self.assertEqual(info["breath_like"]["weak_noise"], weak)
        self.assertEqual(info["breath_like"]["intermittent"]["intervals"], [[4125, 8525]])
        self.assertEqual(hit["intervals"], [[4000, 8400]])
        json.dumps(info, allow_nan=False)

    def test_narrow_cannot_be_overridden_by_breath_or_summed_twice(self):
        soft = synthetic()[0]
        broad = {"value": 15, "threshold": 12, "intervals": [[0, 4096], [12000, 22000]], "reason": "间歇候选"}
        tone = {"value": 17.1, "threshold": 10, "intervals": [[2048, 6144], [10000, 14000]], "reason": "窄带候选"}
        with (
            patch.object(intermittent, "detect", return_value=broad),
            patch.object(quality.narrowband, "detect", return_value=tone),
        ):
            _, _, info = quality.inspect_noise(soft, 300)
            self.assertIn("breath_like", info)
            self.assertEqual(info["intervals"], [[2348, 6444], [10300, 14300]])
            with patch.object(breath, "coupled", return_value=None):
                row = {"start": 300, "end": len(soft) + 300, "text": "合成", "speaker": "测试", "language": "ZH"}
                quality.analyze({"segments": [row]}, np.pad(soft, (300, 0)))
        info = row["intermittent_info"]
        self.assertEqual(info["intervals"], [[300, 6444], [10300, 22300]])
        self.assertEqual(info["duration_samples"], 18144)
        self.assertEqual(row["risk"]["version"], review.VERSION)
        self.assertEqual(row["risk"]["score"], 50)
        self.assertEqual(
            {f["type"]: f["intervals"] for f in row["flags"]}, {k: d["intervals"] for k, d in info["sources"].items()}
        )
        self.assertEqual(info["sources"]["narrowband"]["intervals"], [[2348, 6444], [10300, 14300]])

    def test_inconsistent_adaptive_settings_rejected_before_upload(self):
        for options in ({"adaptive": True}, {"adaptive": 1, "robust": True}, {"robust": False, "adaptive": True}):
            body = io.BytesIO(b"test")
            with self.assertRaises(ValueError):
                Workspace.enroll(None, body, 4, {**options, "lengths": [2, 2]})
            self.assertEqual(body.tell(), 0)
