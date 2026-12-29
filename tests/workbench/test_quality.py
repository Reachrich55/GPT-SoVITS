import json
import math
import unittest

import numpy as np

from dataset_workbench.quality import DEFAULT_THRESHOLDS, analyze


def segment(start=0, end=32_000, **kwargs):
    return {
        "speaker": "甲",
        "text": "你好。",
        "language": "ZH",
        "review": "pending",
        "start": start,
        "end": end,
        **kwargs,
    }


def kinds(row):
    return [flag["type"] for flag in row["flags"]]


def spans(row, kind):
    return [(flag["start"], flag["end"]) for flag in row["flags"] if flag["type"] == kind]


class QualityTests(unittest.TestCase):
    def setUp(self):
        self.audio = np.full(32_000, 2000, dtype=np.int16)

    def test_silent_subtitle_is_preserved_and_json_is_finite(self):
        row = segment(subtitle="你好。", original_ms=[0, 1000])
        original = row.copy()
        checks = {"level": "done", "overlap": "not_run", "speaker": "not_run"}
        project = {"segments": [row], "checks": checks.copy()}
        audio = np.zeros_like(self.audio)
        audio.flags.writeable = False
        analyze(project, audio)
        self.assertEqual(kinds(row), ["silence"])
        self.assertEqual({key: row[key] for key in original}, original)
        self.assertEqual(project["checks"], checks)
        self.assertIsNone(row["metrics"]["rms_dbfs"])
        self.assertEqual(json.loads(json.dumps(project, allow_nan=False)), project)

    def test_levels_and_both_pcm_rails(self):
        low, clipped = segment(0, 16000), segment(16000, 32000)
        self.audio[:16000] = -1
        self.audio[16000:16002] = [-32768, 32767]
        project = {"segments": [low, clipped]}
        analyze(project, self.audio)
        self.assertEqual(kinds(low), ["low_level"])
        self.assertAlmostEqual(low["metrics"]["rms_dbfs"], -20 * math.log10(32768))
        self.assertEqual(kinds(clipped), ["clipping"])
        self.assertEqual(clipped["metrics"]["peak"], 32768)
        self.assertEqual(clipped["flags"][0]["value"], 2)
        project["thresholds"] = {"clip_samples": 3, "low_dbfs": -100}
        analyze(project, self.audio)
        self.assertEqual(low["flags"] + clipped["flags"], [])
        self.assertEqual(DEFAULT_THRESHOLDS["clip_samples"], 1)

    def test_half_open_intervals_containment_and_disjoint_overlaps(self):
        right, left, last = segment(4000, 8000), segment(0, 4000), segment(8000, 10000)
        inside, across = segment(200, 300), segment(3900, 4100)
        project = {"segments": [right, inside, last, across, left]}
        analyze(project, self.audio)
        self.assertEqual(spans(left, "overlap"), [(200, 300), (3900, 4000)])
        self.assertEqual(spans(inside, "overlap"), [(200, 300)])
        self.assertEqual(spans(right, "overlap"), [(4000, 4100)])
        self.assertEqual(spans(across, "overlap"), [(3900, 4100)])
        self.assertEqual(spans(last, "overlap"), [])
        self.assertIs(project["segments"][0], right)

    def test_invalid_intervals_never_slice_from_end_or_poison_valid_rows(self):
        bad = [segment(a, b) for a, b in [(-3, 1), (0, 0), (1, 0), (0, 32001), (0.5, 100), (True, 200)]]
        good = segment(clamped=True, original_samples=[-10, 32000])
        analyze({"segments": [*bad, good]}, self.audio)
        for row in bad:
            self.assertEqual(kinds(row), ["invalid_duration"])
            self.assertEqual(row["metrics"], {})
        self.assertEqual(kinds(good), ["clamped"])
        self.assertEqual(good["flags"][0]["value"], [-10, 32000])

    def test_identical_timestamps_are_flagged_once_per_sentence(self):
        rows = [segment(speaker=str(i)) for i in range(50)]
        project = {"segments": rows, "checks": {"overlap": "not_run"}}
        analyze(project, self.audio)
        for row in rows:
            self.assertEqual(spans(row, "overlap"), [(0, 32000)])
        self.assertEqual(project["checks"]["overlap"], "not_run")

    def test_manual_edits_refresh_both_neighbors_without_changing_reviews(self):
        left = segment(0, 16001, text="", reference_only=True, review="keep")
        right = segment(16000, 32000, review="exclude", language="AUTO", speaker="甲|乙", text="两\n行")
        project = {"segments": [left, right]}
        analyze(project, self.audio)
        self.assertEqual(kinds(left), ["empty_text", "overlap"])
        self.assertIn("翻译", left["flags"][0]["reason"])
        self.assertEqual(kinds(right).count("invalid_field"), 3)
        self.assertEqual(spans(right, "overlap"), [(16000, 16001)])
        left.update(text="原文", end=16000)
        right.update(language="ZH", speaker="乙", text="一行")
        analyze(project, self.audio)
        self.assertEqual(left["flags"] + right["flags"], [])
        self.assertEqual((left["review"], right["review"]), ("keep", "exclude"))

    def test_edge_silence_in_long_track_across_chunk_boundaries(self):
        audio = np.zeros(1_200_000, dtype=np.int16)
        audio[560_000:650_000] = 10_000
        row = segment(5, 1_199_995)
        analyze({"segments": [row]}, audio)
        self.assertEqual(spans(row, "edge_silence"), [(5, 560_000), (650_000, 1_199_995)])
        self.assertIn("long", kinds(row))
        power = 10_000**2 * 90_000 / (1_199_990 * 32768**2)
        self.assertAlmostEqual(row["metrics"]["rms_dbfs"], 10 * math.log10(power))

    def test_duration_thresholds_and_detailed_flags(self):
        short, exact, long = segment(0, 7999), segment(8000, 16000), segment(16000, 32000)
        project = {"segments": [short, exact, long], "thresholds": {"min_ms": 250, "max_ms": 400}}
        analyze(project, self.audio)
        self.assertEqual(kinds(short), ["short"])
        self.assertEqual(kinds(exact), [])
        self.assertEqual(kinds(long), ["long"])
        for row in short, long:
            issue = row["flags"][0]
            self.assertEqual(set(issue), {"type", "reason", "start", "end", "threshold", "value"})
            self.assertIn(str(issue["threshold"]), issue["reason"])
        with self.assertRaises(ValueError):
            analyze({"segments": [], "thresholds": {"low_dbfs": float("nan")}}, self.audio)
        with self.assertRaises(ValueError):
            analyze({"segments": []}, self.audio.reshape(-1, 2))
