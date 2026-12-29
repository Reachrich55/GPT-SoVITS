"""Subtitle OCR acceptance tests on synthetic frames and optional local fixtures."""

import hashlib
import io
import json
import os
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from dataset_workbench import fetch_ocr, ocr

TESTS = Path(__file__).resolve().parents[2] / ".workbench-data" / "tests"
FIXTURE = TESTS / "t4-ocr.mkv"
FONT = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "msyh.ttc"
READY = {"available": True, "reason": "", "model": ocr.MODEL}
RGB = np.zeros((20, 80, 3), dtype=np.uint8)


def recognize(frames):
    updates = []
    events = ocr.recognize(frames, cancel=threading.Event(), progress=lambda f, msg: updates.append(f))
    assert updates == sorted(updates) and updates[-1] == 1.0
    json.dumps(events, allow_nan=False)
    return events


def cues(events):
    return [(r["start_ms"], r["end_ms"], r["text"]) for r in events]


class OCRTests(unittest.TestCase):
    def test_ctc_repetitions_blanks_and_low_confidence(self):
        alphabet = ["", "哈", "!", " "]
        probabilities = np.eye(4)[[1, 1, 0, 1, 0, 2, 2]]
        self.assertEqual(ocr._ctc(probabilities, alphabet), ("哈哈!", 1.0))
        for ids in [[0, 0], [3, 2], [2, 0, 2]]:
            self.assertEqual(ocr._ctc(np.eye(4)[ids], alphabet), ("", 0.0))
        self.assertEqual(ocr._ctc(np.array([[0.21, 0.79, 0, 0]]), alphabet), ("", 0.0))

    def test_merge_adjacent_equivalents_but_preserve_repeats_and_nonzero_origin(self):
        frames = [(a, a + 200, RGB) for a in [305, 505, 705, 905, 1505, 1705]]
        with patch.object(ocr, "capability", return_value=READY), patch.object(ocr, "_Engine") as engine:
            engine.return_value.scan.side_effect = [
                ("你好", 0.96),
                ("你好", 0.86),
                ("", 0),
                ("你好", 0.91),
                ("你好", 0.92),
                ("您好", 0.93),
            ]
            results = recognize(iter(frames))
        self.assertEqual(
            cues(results), [(305, 705, "你好"), (905, 1105, "你好"), (1505, 1705, "你好"), (1705, 1905, "您好")]
        )
        self.assertEqual(results[0]["frames"], 2)
        self.assertAlmostEqual(results[0]["confidence"], 0.91)

    @unittest.skipUnless(find_spec("PIL"), "缺少可选的 Pillow")
    def test_cache_compares_against_last_inference_not_a_slow_fade(self):
        one = RGB.copy()
        one[:, :5] = 110
        with (
            patch.object(ocr, "capability", return_value=READY),
            patch.object(ocr._Engine, "__init__", return_value=None),
        ):
            engine = ocr._Engine()
            engine.previous = None
            engine._detect = Mock(return_value=[(0, 0, 10, 10)])
            engine._read = Mock(return_value=("测试", 0.99))
            with patch.object(ocr, "_Engine", return_value=engine):
                rows = recognize([(i, i + 1, one + value) for i, value in enumerate([0, 0, 6, 12])])
        self.assertEqual(cues(rows), [(0, 4, "测试")])
        self.assertEqual(engine._read.call_count, 2)

    def test_missing_model_never_downloads_or_creates_session(self):
        with (
            patch.object(ocr, "MODEL_DIR", TESTS / "unavailable-ocr"),
            patch.object(ocr, "_Engine") as load,
            patch.object(fetch_ocr, "urlopen") as download,
        ):
            self.assertFalse(ocr.capability()["available"])
            with self.assertRaises(ValueError):
                recognize([(0, 200, RGB)])
            load.assert_not_called()
            download.assert_not_called()

    def test_invalid_shape_and_reversed_clock(self):
        with patch.object(ocr, "capability", return_value=READY), patch.object(ocr, "_Engine") as engine:
            engine.return_value.scan.return_value = ("", 0)
            for samples in (
                [(3, 3, RGB)],
                [(5, 7, RGB), (1, 2, RGB)],
                [(2, 3, RGB[:, :, 0])],
                [(0, 1, RGB.astype(np.float32))],
            ):
                with self.assertRaises(ValueError):
                    recognize(samples)

    def test_cancel_before_loading_and_between_frames(self):
        cancel = threading.Event()
        cancel.set()
        frames = iter([(10, 20, RGB), (20, 30, RGB)])
        with patch.object(ocr, "capability", return_value=READY), patch.object(ocr, "_Engine") as engine:
            with self.assertRaises(InterruptedError):
                ocr.recognize(frames, cancel=cancel, progress=lambda *_: None)
            engine.assert_not_called()
            cancel.clear()
            engine.return_value.scan.return_value = ("测试", 1)
            with self.assertRaises(InterruptedError):
                ocr.recognize(frames, cancel=cancel, progress=lambda _, msg: cancel.set() if "1 帧" in msg else None)
            self.assertEqual(next(frames)[0], 20)

    def test_fetch_verifies_data_and_preserves_existing_files(self):
        TESTS.mkdir(parents=True, exist_ok=True)
        payload = b"test"
        with (
            tempfile.TemporaryDirectory(dir=TESTS) as folder,
            patch.object(fetch_ocr, "MODEL_DIR", Path(folder)),
            patch.dict(ocr.ASSETS, {ocr.DET: (4, hashlib.sha256(payload).hexdigest())}, clear=True),
            patch.object(fetch_ocr, "urlopen", side_effect=[io.BytesIO(b"bad!"), io.BytesIO(payload)]) as request,
            redirect_stdout(io.StringIO()),
        ):
            with self.assertRaisesRegex(ValueError, "校验失败"):
                fetch_ocr.main()
            self.assertFalse(list(Path(folder).iterdir()))
            fetch_ocr.main()
            fetch_ocr.main()
            self.assertEqual(request.call_count, 2)
            self.assertEqual((Path(folder) / ocr.DET).read_bytes(), payload)


@unittest.skipUnless(ocr.capability()["available"], "缺少本地 OCR 权重或依赖")
class OCRCPU(unittest.TestCase):
    def test_ten_frames_without_subtitles(self):
        from PIL import Image, ImageDraw

        rng = np.random.default_rng(2026)
        pictures = [np.full((180, 1280, 3), shade, np.uint8) for shade in (0, 127, 255)]
        gradient = np.linspace(0, 255, 1280, dtype=np.uint8)[None, :, None]
        pictures.append(np.broadcast_to(gradient, (180, 1280, 3)))
        pictures.extend(rng.integers(0, 255, (180, 1280, 3), dtype=np.uint8) for _ in range(3))
        for i in range(3):
            image = Image.new("RGB", (1280, 180), (12, 50, 90))
            draw = ImageDraw.Draw(image)
            for j in range(6):
                a, b = rng.integers([0, 0], [1100, 80])
                box = [a, b, a + rng.integers(30, 135), b + rng.integers(5, 60)]
                draw.ellipse(box, fill=(i * 50, 28 * j, 196))
            pictures.append(np.asarray(image))
        self.assertEqual(recognize((i * 200, i * 200 + 200, p) for i, p in enumerate(pictures)), [])

    @unittest.skipUnless(FONT.is_file(), "合成图片需要微软雅黑")
    def test_local_cpu_chinese_english_and_two_lines(self):
        from PIL import Image, ImageDraw, ImageFont

        def draw(text, *, size=48, bg="black", fg="white", stroke=0, height=180, font=FONT):
            image = Image.new("RGB", (1280, height), bg)
            face = ImageFont.truetype(str(font), size)
            ImageDraw.Draw(image).text(
                (640, height // 2), text, fill=fg, font=face, anchor="mm", stroke_width=stroke, stroke_fill="black"
            )
            return np.asarray(image)

        expected = [
            "欢迎使用语音工作台",
            "Welcome to the studio",
            "今天天气很好",
            "Testing 123",
            "字幕校对",
            "Hello World",
            "样例",
            "走",
            "测试第二行",
            "你好欢迎使用语音工作台 Welcome to our English conversation class.",
        ]
        pictures = [
            draw(expected[0]),
            draw(expected[1]),
            draw(expected[2], bg=(245, 240, 243), fg="black"),
            draw(expected[3], bg=(15, 130, 80), fg="yellow", stroke=2),
            draw(expected[4], size=26),
            draw(expected[5], size=26),
            draw(expected[6], bg=(65, 92, 115), fg="#f5f3dc"),
            draw(expected[7], size=56),
            draw(expected[8], font=FONT.with_name("msyhbd.ttc") if FONT.with_name("msyhbd.ttc").is_file() else FONT),
            np.vstack([draw(line, height=85) for line in expected[9].split(" ", 1)]),
        ]
        actual = recognize([(i * 300, i * 300 + 200, image) for i, image in enumerate(pictures)])
        self.assertEqual([s["text"] for s in actual], expected)
        self.assertTrue(all(0.8 <= s["confidence"] <= 1 for s in actual))

    @unittest.skipUnless(FIXTURE.is_file() and find_spec("av"), "需要 make_ocr.py 合成样例和 PyAV")
    def test_video_and_pgs_keep_absolute_pts(self):
        from dataset_workbench.subtitle_frames import frames

        for kind, index, counts in (("hard", 0, [15, 13]), ("bitmap", 2, [1, 1])):
            with self.subTest(kind=kind):
                source = frames(
                    FIXTURE,
                    kind=kind,
                    index=index,
                    region=(0, 75, 100, 100),
                    interval_ms=200,
                    cancel=threading.Event(),
                    progress=lambda *_: None,
                )
                rows = recognize(source)
                self.assertEqual(
                    cues(rows),
                    [(600, 3600, "你好欢迎使用语音工作台"), (4000, 6600, "Welcome to our English conversation class.")],
                )
                self.assertEqual([s["frames"] for s in rows], counts)
