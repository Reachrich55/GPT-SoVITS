"""Offline CPU ASR checks. Synthetic speech fixtures and model files stay outside Git."""

import hashlib
import io
import json
import tempfile
import threading
import unittest
import wave
from contextlib import redirect_stdout
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

import numpy as np

from dataset_workbench import fetch_multilingual as fetch
from dataset_workbench import multilingual as asr
from dataset_workbench.export import RATE

DATA = Path(__file__).resolve().parents[2] / ".workbench-data" / "tests"
READY = {"available": True, "model": asr.MODEL, "reason": ""}


def read_fixture(name):
    with wave.open(str(DATA / name), "rb") as wav:
        assert wav.getparams()[:3] == (1, 2, RATE)
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")


def run(samples, intervals, language="JA", cancel=None, progress=None):
    results = asr.recognize(
        samples,
        intervals,
        language=language,
        cancel=cancel or threading.Event(),
        progress=progress or (lambda fraction, note: None),
    )
    json.dumps(results, allow_nan=False)
    return results


class TestMultilingual(unittest.TestCase):
    def test_midpoint_and_drift_preserve_repeated_syllables(self):
        boundary = RATE
        step = asr.STEP
        left = [(boundary - 2 * step, "い"), (boundary, "い")]
        right = [(boundary + 100, "い"), (boundary + 2 * step, "い")]
        asr._splice(left, right, boundary, "JA")
        self.assertEqual([word for frame, word in left], ["い"] * 3)
        self.assertLess(left[0][0], left[1][0])
        self.assertLess(left[1][0], left[2][0])

        left = [(0, "a"), (boundary - 600, " test")]
        right = [(boundary + 600, "test"), (boundary + 8000, " word")]
        asr._splice(left, right, boundary, "EN")
        self.assertEqual("".join(word for _, word in left), "a test word")

    def test_uneven_window_boundaries_and_absolute_offsets(self):
        start, end = 137, 20 * RATE + 138
        windows = list(asr._windows(start, end))
        self.assertEqual(len(windows), 2)
        first, last = windows
        self.assertEqual(first[2], start)
        self.assertEqual(first[3], last[2])
        self.assertEqual(last[3], end)
        self.assertEqual(first[1] - last[0], 2 * asr.CONTEXT)
        seam = first[3]
        words = [
            ("今日は", [(start + 17, "今"), (seam - 1000, "日"), (seam + 7000, "は")]),
            ("日は晴れ", [(seam + 1000, "日"), (seam + 7000, "は"), (end - 1, "晴れ")]),
        ]
        audio = np.ones(end, dtype=np.int16)
        audio.flags.writeable = False
        progress = []
        with (
            patch.object(asr, "capability", return_value=READY),
            patch.object(asr, "_load", return_value=object()),
            patch.object(asr, "_decode", side_effect=words) as decode,
        ):
            (row,) = run(audio, [(start, end)], progress=lambda f, note: progress.append(f))
        self.assertEqual([call.args[2] for call in decode.call_args_list], [first[0], last[0]])
        self.assertEqual(row["text"], "今日は晴れ")
        self.assertEqual(row["discarded_context_tokens"], 2)
        self.assertEqual(row["token_starts"], [start + 17, seam - 1000, seam + 7000, end - 1])
        self.assertEqual(progress, sorted(progress))
        self.assertEqual(progress[-1], 1)

    def test_missing_dependency_does_not_download_or_load(self):
        with (
            patch.object(asr, "check_asset"),
            patch.object(asr, "find_spec", return_value=None),
            patch.object(asr, "_load") as load,
            patch.object(fetch, "urlopen") as download,
        ):
            rows = run(np.ones(RATE, dtype=np.int16), [(0, RATE // 2), (RATE // 2, RATE)])
            self.assertTrue(all(r["status"] == "not_run" and not r["text"] and r["reason"] for r in rows))
            load.assert_not_called()
            download.assert_not_called()

    def test_partial_failure_empty_result_and_silence(self):
        samples = np.ones(4 * RATE, dtype=np.int16)
        samples[:RATE] = 0
        outputs = [RuntimeError("合成错误"), ("", []), ("한글", [(3 * RATE + 1, "한글")])]
        with (
            patch.object(asr, "capability", return_value=READY),
            patch.object(asr, "_load", return_value=object()) as load,
            patch.object(asr, "_decode", side_effect=outputs),
        ):
            rows = run(samples, [(i * RATE, (i + 1) * RATE) for i in range(4)], "KO")
            load.assert_called_once_with("KO")
        self.assertEqual([row["status"] for row in rows], ["empty", "failed", "empty", "done"])
        self.assertFalse(rows[0]["inferred"])
        self.assertIn("合成错误", rows[1]["reason"])
        self.assertEqual(rows[3]["text"], "한글")

    def test_no_unverified_join_and_can_cancel_between_chunks(self):
        samples = np.ones(25 * RATE, dtype=np.int16)
        cancel = threading.Event()

        def stop(*args):
            cancel.set()
            return "", []

        with (
            patch.object(asr, "capability", return_value=READY),
            patch.object(asr, "_load", return_value=object()),
            patch.object(asr, "_decode", return_value=("台词", [])) as decode,
        ):
            (row,) = run(samples, [(0, len(samples))], "YUE")
            self.assertEqual(row["status"], "failed")
            self.assertIn("时间戳", row["reason"])
            self.assertFalse(row["text"])
            decode.side_effect = stop
            with self.assertRaises(InterruptedError):
                run(samples, [(0, len(samples))], cancel=cancel)
            self.assertEqual(decode.call_count, 2)

    def test_fetch_rejects_invalid_data_and_reuses_verified_artifacts(self):
        DATA.mkdir(parents=True, exist_ok=True)
        payload = b"demo"
        with (
            tempfile.TemporaryDirectory(dir=DATA) as directory,
            patch.object(fetch, "MODEL_DIR", Path(directory)),
            patch.dict(asr.ASSETS, {"tokens.txt": (4, hashlib.sha256(payload).hexdigest())}, clear=True),
            patch.object(fetch, "urlopen", side_effect=[io.BytesIO(b"bad!"), io.BytesIO(payload)]) as request,
            redirect_stdout(io.StringIO()),
        ):
            with self.assertRaisesRegex(ValueError, "校验失败"):
                fetch.main()
            self.assertFalse(list(Path(directory).iterdir()))
            fetch.main()
            fetch.main()
            self.assertEqual(request.call_count, 2)
            self.assertEqual((Path(directory) / "tokens.txt").read_bytes(), payload)


@unittest.skipUnless(asr.capability()["available"], "未准备本地 SenseVoiceSmall 权重与依赖")
class TestSenseVoiceCPU(unittest.TestCase):
    @unittest.skipUnless((DATA / "t3-ja.wav").is_file(), "缺少合成日语样例")
    def test_japanese_long_audio_with_nonzero_origin(self):
        phrases = ["今日はいい天気ですね", "明日は学校に行きます", "ありがとうございます"]
        clip = read_fixture("t3-ja.wav")
        offset = 17_213
        audio = np.pad(np.tile(clip, 10), (offset, 6512))
        audio.flags.writeable = False
        cuts = [(16_000, 56_913), (88_913, 136_099), (168_099, 206_157), (0, 10 * len(clip))]
        intervals = [(a + offset, b + offset) for a, b in cuts]
        rows = run(audio, intervals)
        self.assertEqual([r["text"] for r in rows[:3]], phrases)
        full = rows[-1]
        self.assertEqual(full["text"], "".join(phrases) * 10)
        self.assertEqual(full["chunk_count"], 4)
        self.assertGreater(full["discarded_context_tokens"], 0)
        self.assertEqual(len(full["token_starts"]), 300)
        for row, (a, b) in zip(rows, intervals, strict=True):
            self.assertEqual((row["start"], row["end"]), (a, b))
            self.assertEqual((row["status"], row["provider"], row["inferred"]), ("done", "cpu", True))
            self.assertEqual(row["token_starts"], sorted(set(row["token_starts"])))
            self.assertTrue(all(a <= t < b for t in row["token_starts"]))

    def test_english_and_mandarin_with_real_models(self):
        cases = {
            "EN": [
                "today is a wonderful day for a walk in the park",
                "welcome to our english conversation class",
                "please open the window and turn off the light",
                "we have a meeting at nine in the morning",
                "the train will arrive at the next station in ten minutes",
                "thank you for listening to the weather report",
            ],
            "ZH": [
                "这是一段用来测试说话人识别的声音",
                "春天的早晨公园里有很多小鸟在唱歌",
                "周末我们打算乘火车到海边去旅行",
                "谢谢大家今天的节目到这里就结束了",
                "请在听到提示音以后开始录音",
                "机场大巴还有十五分钟到达下一站",
            ],
        }
        for lang, expected in cases.items():
            with self.subTest(lang=lang):
                names = [f"t3-{lang.lower()}-{i}.wav" for i in range(len(expected))]
                if not all((DATA / name).is_file() for name in names):
                    self.skipTest(f"缺少合成 {lang} 样例")
                clips = [read_fixture(name) for name in names]
                bounds = np.cumsum([0] + list(map(len, clips))).tolist()
                rows = run(np.concatenate(clips), list(pairwise(bounds)), lang)
                self.assertEqual([r["text"] for r in rows], expected)
                self.assertTrue(all(r["inferred"] for r in rows))
