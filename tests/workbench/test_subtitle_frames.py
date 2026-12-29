"""Exercise container timestamps and real transparent PGS without loading an OCR model."""

import sys
import tempfile
import threading
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from dataset_workbench import media, subtitle_frames

if __package__:
    from .make_ocr import CUES, DATA, make
else:
    from make_ocr import CUES, DATA, make


def read(source, **kwargs):
    settings = {
        "index": 0,
        "kind": "hard",
        "region": (0, 75, 100, 100),
        "interval_ms": 200,
        "cancel": threading.Event(),
        "progress": lambda *_: None,
    }
    return list(subtitle_frames.frames(source, **{**settings, **kwargs}))


class FrameInputs(unittest.TestCase):
    def test_absent_optional_dependency(self):
        with patch.dict(sys.modules, {"av": None}):
            self.assertFalse(subtitle_frames.capability()["available"])
            with self.assertRaisesRegex(ValueError, "PyAV"):
                read(DATA / "absent")

    def test_invalid_crop_and_options_stop_before_open(self):
        for bad in (
            (0, 0, 0, 100),
            (0, -1, 100, 100),
            (10, 0, 100, 101),
            (0, 75, 100, 5),
            (True, 0, 100, 100),
            (0, 1, 2),
            None,
        ):
            with self.assertRaises(ValueError):
                read(DATA / "absent", region=bad)
        for opts in ({"index": False}, {"index": -2}, {"kind": "text"}, {"interval_ms": 0}, {"interval_ms": 2.5}):
            with self.assertRaises(ValueError):
                read(DATA / "absent", **opts)

    def test_external_open_callback_refuses_all_schemes(self):
        for url in ("file:other.mkv", "https://example.invalid/list.m3u8", "concat:one|two"):
            with self.assertRaises(ValueError):
                subtitle_frames._deny_external(url, 0, {})


@unittest.skipUnless(subtitle_frames.capability()["available"] and find_spec("PIL"), "未安装 PyAV 或 Pillow")
class DecodedFrameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        DATA.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=DATA, prefix="字幕轨道-")
        cls.addClassCleanup(tmp.cleanup)
        cls.source = Path(tmp.name) / "轨道测试.mkv"
        try:
            make(cls.source)
        except FileNotFoundError as exc:
            raise unittest.SkipTest(str(exc)) from exc

    def test_audio_video_and_pgs_use_distinct_absolute_timestamps(self):
        probe = media.probe(self.source)
        self.assertEqual(probe["audio"][0]["index"], 1)
        self.assertEqual(float(probe["audio"][0]["start_time"]), 0.4)
        self.assertEqual(probe["subtitles"][0]["codec"], "hdmv_pgs_subtitle")
        bitmap = read(self.source, kind="bitmap", index=2, interval_ms=5000)
        self.assertEqual([(a, b) for a, b, _ in bitmap], [(a, b) for a, b, _ in CUES])
        hard = read(self.source)
        self.assertEqual([(a, b) for a, b, _ in hard], [(a, a + 200) for a in range(200, 7000, 200)])
        for a, b, rgb in hard:
            self.assertEqual(rgb.dtype, np.uint8)
            self.assertEqual(rgb.shape, (180, 1280, 3))
            expected = next((img for left, right, img in bitmap if left <= a < right), None)
            if expected is None:
                self.assertLess(rgb.max(), 80)
            else:
                self.assertEqual(expected.shape, rgb.shape)
                self.assertEqual(expected.dtype, np.uint8)
                self.assertTrue((expected[0] == 0).all())  # Transparent PGS background.
                self.assertGreater(np.count_nonzero(expected[..., 1] > 170), 1000)
                # Independently decoded glyph positions must agree after the ROI crop.
                disagreement = np.count_nonzero((rgb[..., 1] > 160) != (expected[..., 1] > 160))
                self.assertLess(disagreement, 500)

    def test_fractional_roi_excludes_text_and_hard_sampling_keeps_phase(self):
        region = (12.5, 0, 62.5, 25)
        hard = read(self.source, region=region, interval_ms=250)
        self.assertEqual([a for a, _, _ in hard[:5]], [200, 500, 700, 1000, 1200])
        self.assertEqual(hard[-1][1], 7000)
        bitmap = read(self.source, region=region, kind="bitmap", index=2)
        for _, _, rgb in hard + bitmap:
            self.assertEqual(rgb.shape, (180, 640, 3))
            self.assertLess(rgb.max(), 80)

    def test_cancel_and_progress_on_both_streams(self):
        for kind, index in (("hard", 0), ("bitmap", 2)):
            progress = []
            read(
                self.source, kind=kind, index=index, interval_ms=1000, progress=lambda p, m, out=progress: out.append(p)
            )
            self.assertEqual(sorted(progress), progress)
            self.assertEqual(progress[-1], 1.0)
            cancel = threading.Event()
            with self.assertRaises(InterruptedError):
                read(self.source, kind=kind, index=index, cancel=cancel, progress=lambda *_, event=cancel: event.set())

    def test_unknown_and_wrong_streams_rejected(self):
        for opts in ({"index": 9}, {"index": 1}, {"index": 2}, {"index": 0, "kind": "bitmap"}):
            with self.assertRaises(ValueError):
                read(self.source, **opts)

    def test_disguised_local_playlist_is_not_a_media_container(self):
        fake = self.source.with_name("playlist.mkv")
        fake.write_text(f"ffconcat version 1.0\nfile '{self.source.name}'\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            read(fake)
