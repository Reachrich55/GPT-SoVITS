"""Real multi-track Matroska timelines, with no dependence on OCR weights."""

import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from dataset_workbench import media, ocr, subtitle_frames

DATA = Path(__file__).resolve().parents[2] / ".workbench-data" / "tests"
OPTIONS = {"kind": "hard", "index": 0, "region": [0, 70, 100, 100]}


@unittest.skipUnless(subtitle_frames.capability()["available"], "未安装 PyAV")
class OCRClockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        DATA.mkdir(parents=True, exist_ok=True)
        folder = tempfile.TemporaryDirectory(dir=DATA, prefix="音轨时钟-")
        cls.addClassCleanup(folder.cleanup)
        cls.source = Path(folder.name) / "多轨.mkv"
        # #1 drops a second of packets, #2 is continuous but starts at +400 ms
        # with fractional packet times, #3 starts at zero, #4 overlaps by 8 ms.
        subprocess.run(
            [
                media._tool("ffmpeg"),
                "-v",
                "error",
                "-nostdin",
                "-n",
                "-f",
                "lavfi",
                "-i",
                "color=black:size=64x64:rate=10:d=4",
                "-f",
                "lavfi",
                "-i",
                "sine=f=400:r=32000:d=4",
                "-itsoffset",
                "0.4",
                "-f",
                "lavfi",
                "-i",
                "sine=f=800:r=44100:d=3.6",
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-map",
                "2:a",
                "-map",
                "1:a",
                "-map",
                "1:a",
                "-filter:a:0",
                r"asetnsamples=n=320:p=0,aselect=not(between(t\,1\,1.999))",
                "-filter:a:3",
                r"asetnsamples=n=320:p=0,asetpts=PTS-gt(T\,1)*0.008/TB",
                "-c:v",
                "ffv1",
                "-c:a",
                "pcm_s16le",
                str(cls.source),
            ],
            check=True,
            timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    def test_discontinuities_block_import_before_ocr_and_master_creation(self):
        dest = self.source.with_name("拒绝.wav")
        with patch.object(ocr, "recognize") as recognize:
            for index, drift in ((1, r"\+1000\.0"), (4, r"-8\.0")):
                with (
                    self.subTest(index=index),
                    self.assertRaisesRegex(ValueError, rf"音轨 #{index} .*时间戳不连续.*{drift}"),
                ):
                    media.prepare(self.source, dest, audio_index=index, ocr_options=OPTIONS)
                self.assertFalse(dest.exists())
            recognize.assert_not_called()

    def test_other_track_gap_is_ignored_and_offset_applied_once(self):
        def observe_video(frames, **kwargs):
            # Real decoded video PTS, with only the text recognizer substituted.
            a, b, _ = next(f for f in frames if f[0] == 600)
            return [{"text": "测试", "confidence": 1.0, "start_ms": a, "end_ms": b}]

        for index, expected, length in ((2, [6400, 12800], 115200), (3, [19200, 25600], 128000)):
            dest = self.source.with_name(f"正常-{index}.wav")
            with self.subTest(index=index), patch.object(ocr, "recognize", side_effect=observe_video):
                info = media.prepare(self.source, dest, audio_index=index, ocr_options=OPTIONS)
                event = info["events"][0]
                self.assertEqual(event["original_ms"], [600, 800])
                self.assertEqual([event["start"], event["end"]], expected)
                self.assertEqual(info["frames"], length)

    def test_cancel_during_preflight(self):
        cancel = threading.Event()

        def stop(fraction, message):
            if fraction > 0:
                cancel.set()

        with self.assertRaises(InterruptedError):
            subtitle_frames.validate_audio(self.source, index=2, cancel=cancel, progress=stop)
