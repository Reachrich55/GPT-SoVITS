import copy
import json
import unittest
from itertools import pairwise

import numpy as np

from dataset_workbench.alignment import align, segment


def cue(identifier, start, end, **fields):
    return {
        "id": identifier,
        "source": "subtitle",
        "start": start,
        "end": end,
        "original_samples": [start, end],
        **fields,
    }


def times(rows):
    return [(r["start"], r["end"]) for r in rows]


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        self.audio = np.zeros(160_000, dtype=np.int16)
        self.audio[32_003:63_985] = -5000
        self.audio[96_000:128_000] = 5000
        self.audio.flags.writeable = False

    def test_absolute_offset_does_not_accumulate_or_apply_media_offsets_twice(self):
        row = cue("a", 27_520, 63_500, original_ms=[1000, 2200], reference_only=True, subtitle="翻译", text="")
        project = {"segments": [row], "source": {"offset_ms": 120, "subtitle_shift_seconds": "-7/50"}}
        initial = copy.deepcopy(project)
        shifted = align(project, self.audio, offset_ms=100, window_ms=0)
        self.assertEqual(times(shifted), [(30_720, 66_700)])
        self.assertEqual(project, initial)
        self.assertNotIn("text", shifted[0])
        row.update(start=30_720, end=66_700)
        self.assertEqual(align(project, self.audio, offset_ms=100, window_ms=0), shifted)
        self.assertEqual(times(align(project, self.audio, offset_ms=-20, window_ms=0)), [(26_880, 62_860)])

    def test_bounded_snap_finds_only_outer_transitions_and_preserves_order(self):
        project = {"segments": [cue("b", 97_000, 129_000), cue("a", 31_000, 63_000)]}
        result = align(project, self.audio, window_ms=40)
        self.assertEqual([r["id"] for r in result], ["b", "a"])
        self.assertEqual(times(result), [(96_000, 128_000), (32_003, 63_985)])
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertEqual(times(align(project, self.audio, window_ms=30)), times(project["segments"]))
        whole = {"segments": [cue("both", 30_000, 129_000)]}
        self.assertEqual(times(align(whole, self.audio)), [(32_003, 128_000)])

    def test_shift_into_bounds_clamp_and_empty_candidate(self):
        project = {
            "segments": [
                cue("a", 0, 20_000, original_samples=[-32_000, 20_000]),
                cue("b", 100_000, 150_000),
                cue("c", 160_000, 160_000, original_samples=[180_000, 210_000]),
            ]
        }
        a, b, c = align(project, self.audio, offset_ms=500, window_ms=0)
        self.assertEqual(times([a, b, c]), [(0, 36_000), (116_000, 160_000), (160_000, 160_000)])
        self.assertTrue(a["clamped"] and b["clamped"])
        self.assertTrue(c["skipped"])
        self.assertIn("空", c["reason"])
        restored = align({"segments": [project["segments"][2]]}, self.audio, offset_ms=-2000, window_ms=0)
        self.assertEqual(times(restored), [(116_000, 146_000)])
        self.assertFalse(restored[0]["clamped"])

    def test_locked_manual_and_merged_rows_block_crossing_in_both_directions(self):
        project = {
            "segments": [
                cue("before", 30_000, 50_000),
                cue("lock", 52_000, 61_000, boundary_locked=True),
                cue("after", 62_000, 94_000),
                cue("manual", 116_000, 124_000, source="manual"),
                cue("merge", 128_000, 150_000, source="merge", original_samples=None),
            ]
        }
        for offset, affected in ((100, 0), (-100, 2)):
            rows = align(project, self.audio, offset_ms=offset)
            self.assertIn("邻句", rows[affected]["reason"])
            for i in (affected, 1, 3, 4):
                self.assertTrue(rows[i]["skipped"])
                self.assertEqual(times([rows[i]]), times([project["segments"][i]]))

    def test_neighbor_guard_and_existing_overlap_are_explicit(self):
        # Both subtitles cover the same continuous active region.
        project = {"segments": [cue("a", 32_000, 47_000), cue("b", 48_000, 64_000)]}
        blocked = align(project, self.audio, window_ms=600)
        self.assertEqual(times(blocked), [(32_003, 47_000), (48_000, 63_985)])
        self.assertTrue(all("邻句" in row["reason"] for row in blocked))
        project["segments"][1] = cue("overlapping", 45_000, 64_000)
        shifted = align(project, self.audio, offset_ms=2)
        self.assertTrue(all("重叠" in row["reason"] for row in shifted))
        self.assertEqual(times(shifted), [(32_064, 47_064), (45_064, 64_064)])

    def test_silent_event_does_not_steal_adjacent_sound(self):
        project = {"segments": [cue("quiet", 66_000, 94_000)]}
        rows = align(project, self.audio)
        self.assertEqual(times(rows), [(66_000, 94_000)])
        self.assertIn("静音", rows[0]["reason"])
        self.assertEqual(segment(np.zeros_like(self.audio)), [])
        self.assertEqual(segment(np.empty(0, dtype=np.int16)), [])

    def test_minimum_pause_duration_and_pcm16_amplitude(self):
        self.assertEqual(segment(self.audio), [(32_003, 63_985), (96_000, 128_000)])
        audio = np.full(64_000, -32768, dtype=np.int16)
        audio[20_000:31_200] = 0
        self.assertEqual(segment(audio), [(0, 20_000), (31_200, 64_000)])
        self.assertEqual(segment(audio, min_silence_ms=351), [(0, 64_000)])
        audio.fill(-100)
        self.assertEqual(segment(audio), [])
        self.assertEqual(segment(audio, threshold_db=-60), [(0, 64_000)])

    def test_long_recording_bounded_contiguous_cuts_near_low_energy_and_real_eof(self):
        audio = np.full(1_450_017, 10_000, dtype=np.int16)
        audio[447_000:450_000] = 300
        chunks = segment(audio)
        self.assertTrue(447_000 <= chunks[0][1] < 450_000)
        self.assertEqual(chunks[0][0], 0)
        self.assertEqual(chunks[-1][1], len(audio))
        self.assertTrue(all(0 < b - a <= 480_000 for a, b in chunks))
        self.assertTrue(all(a[1] == b[0] for a, b in pairwise(chunks)))
        self.assertEqual(segment(audio[:160_000]), [(0, 160_000)])
        self.assertEqual(segment(audio[:1]), [(0, 1)])

    def test_pause_near_duration_cap_cannot_produce_an_all_silent_chunk(self):
        audio = np.zeros(96_000, dtype=np.int16)
        audio[:28_000] = 3000
        audio[59_000:] = 3000
        chunks = segment(audio, min_silence_ms=1000, max_seconds=1)
        self.assertTrue(all(0 < b - a <= 32_000 and np.any(audio[a:b]) for a, b in chunks))
        self.assertEqual(sum(np.count_nonzero(audio[a:b]) for a, b in chunks), np.count_nonzero(audio))

    def test_bad_parameters_rejected_before_analysis(self):
        for invalid in (np.zeros(10), np.zeros((10, 2), dtype=np.int16), [1, 2, 3]):
            with self.assertRaises(ValueError):
                segment(invalid)
        for value in (1, -200, True, "loud", float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                segment(self.audio, threshold_db=value)
        for params in ({"max_seconds": 0}, {"max_seconds": True}, {"min_silence_ms": -1}):
            with self.assertRaises(ValueError):
                segment(self.audio, **params)
        for params in ({"offset_ms": 0.5}, {"window_ms": -1}, {"window_ms": 5001}, {"window_ms": False}):
            with self.assertRaises(ValueError):
                align({"segments": []}, self.audio, **params)
