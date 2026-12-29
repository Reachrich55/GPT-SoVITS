"""Import preview, timestamps, OCR provenance, labels and exact cleanup paths."""

import io
import json
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from dataset_workbench import denoise, ocr, subtitle_frames, subtitle_import
from dataset_workbench.server import ROOT, Workspace

DATA = ROOT / "tests"
SOURCE = DATA / "t4-ocr.mkv"


class ImportPreviewTests(unittest.TestCase):
    def setUp(self):
        DATA.mkdir(exist_ok=True, parents=True)
        tmp = tempfile.TemporaryDirectory(dir=DATA)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ws = Workspace(self.root, self.root)
        self.addCleanup(self.ws.close)

    def upload(self, path):
        with path.open("rb") as f:
            return self.ws.upload(path.name, f, path.stat().st_size)["token"]

    def start(self, token, *, expected="ready", **opts):
        job = self.ws.dispatch(
            "process",
            {
                "kind": "clean",
                "token": token,
                "audio_index": 1,
                "speaker": "speaker",
                "offset_ms": 0,
                "reference_only": True,
                "language": "ZH",
                "separation": False,
                "dereverb": False,
                **opts,
            },
        )
        self.ws.job.thread.join(45)
        status = self.ws.dispatch("process_status", job)
        self.assertEqual(status["state"], expected, status["error"])
        return job, status

    def test_bad_options_or_wrong_track_never_decode(self):
        info = {"video": [{"index": 0}], "subtitles": [{"index": 2, "bitmap": True}]}
        with patch.object(subtitle_frames, "frames") as decode:
            for args in [
                {"kind": "hard", "index": True},
                {"kind": "hard", "index": 2},
                {"kind": "bitmap", "index": 0},
                {"kind": "bitmap", "index": 2, "region": [0, 0, 101, 80]},
                {"kind": "hard", "index": 0, "interval_ms": 0, "region": [0, 0, 100, 100]},
            ]:
                with self.assertRaises(ValueError):
                    subtitle_import.read(SOURCE, info, args)
            decode.assert_not_called()

    def test_missing_models_are_optional_and_never_fetch(self):
        with (
            patch.object(ocr, "MODEL_DIR", self.root),
            patch.object(denoise, "MODEL_DIR", self.root),
            patch("socket.socket.connect", side_effect=AssertionError("unexpected download")) as network,
        ):
            caps = self.ws.dispatch("capabilities", {})
            self.assertFalse(caps["ocr"]["available"] or caps["denoise"]["available"])
            p = self.ws.dispatch("demo", {})
            self.assertEqual(p["checks"]["ocr"], "not_run")
            self.assertEqual(p["checks"]["denoise"], "not_run")
            token = self.upload(self.ws.current.directory / "audio/master.wav")
            self.start(token, audio_index=0, denoise=True, expected="failed")
            self.assertFalse(list(self.root.glob("clean-*")))
            self.assertIn(token, self.ws.uploads)
            self.assertEqual(self.ws.current.data["id"], p["id"])
            network.assert_not_called()

    @unittest.skipUnless(SOURCE.is_file() and subtitle_frames.capability()["available"], "需合成 MKV 和 PyAV")
    def test_empty_recognition_failed_or_cancelled_keeps_upload(self):
        token = self.upload(SOURCE)
        request = {"kind": "hard", "index": 0, "region": [0, 70, 100, 100]}
        with patch.object(ocr, "recognize", return_value=[]):
            _, status = self.start(token, ocr=request, expected="failed")
            self.assertIn("未识别到文字", status["error"])
        with patch.object(ocr, "recognize", side_effect=InterruptedError):
            self.start(token, ocr=request, expected="cancelled")
        self.assertIn(token, self.ws.uploads)
        self.assertFalse(list(self.root.glob("clean-*")))
        self.assertFalse(self.ws.dispatch("list", {}))

    @unittest.skipUnless(SOURCE.is_file() and subtitle_frames.capability()["available"], "需合成 MKV 和 PyAV")
    def test_low_confidence_timing_and_manual_edits(self):
        token = self.upload(SOURCE)
        request = {"kind": "hard", "index": 0, "region": [0, 70, 100, 100]}
        with patch.object(
            ocr, "recognize", return_value=[{"start_ms": 600, "end_ms": 3600, "text": "原文", "confidence": 0.82}]
        ):
            handle, _ = self.start(token, ocr=request, reference_only=False, offset_ms=25)
        p = self.ws.dispatch("process_apply", handle)["project"]
        row = p["segments"][0]
        self.assertEqual([row["start"], row["end"]], [7200, 103200])
        self.assertIn("ocr_low", {f["type"] for f in row["flags"]})
        self.assertTrue(row["risk"]["alert"])
        self.ws.current.edit({"id": row["id"], "revision": 0, "action": "split", "position": 1, "at": 52000})
        for part in self.ws.current.data["segments"]:
            self.assertIn("ocr_low", {f["type"] for f in part["flags"]})
        self.ws.current.edit({"id": row["id"], "revision": 1, "action": "merge"})
        self.assertIn("ocr_low", {f["type"] for f in self.ws.current.data["segments"][0]["flags"]})
        self.ws.current.edit({"id": row["id"], "revision": 2, "action": "edit", "fields": {"text": "校订文"}})
        edited = self.ws.current.data["segments"][0]
        self.assertNotIn("ocr_low", {f["type"] for f in edited["flags"]})
        self.assertEqual(edited["subtitle"], "原文")

    @unittest.skipUnless(
        SOURCE.exists() and subtitle_import.capability()["available"] and denoise.capability()["available"],
        "需实测 OCR、DPDFNet 与合成 MKV",
    )
    def test_both_ocr_paths_offset_denoise_and_export(self):
        options = {"region": [0, 75, 100, 100], "interval_ms": 200}
        token = self.upload(SOURCE)
        hard = {"kind": "hard", "index": 0, **options}
        handle, preview = self.start(token, ocr=hard)
        self.assertFalse(preview["result"]["compare"])
        self.assertIsNone(self.ws.current)
        self.ws.dispatch("process_cancel", handle)
        self.assertIn(token, self.ws.uploads)
        self.assertFalse(list(self.root.glob("clean-*")))
        for bitmap in (False, True):
            with self.subTest(bitmap=bitmap):
                args = {"kind": "bitmap", "index": 2, **options} if bitmap else hard
                handle, status = self.start(token, ocr=args, denoise=bitmap, reference_only=not bitmap)
                result = status["result"]
                self.assertEqual(result["compare"], bitmap)
                self.assertEqual(result["frames"], 211200)
                self.assertEqual(
                    [r["text"] for r in result["events"]],
                    ["你好欢迎使用语音工作台", "Welcome to our English conversation class."],
                )
                if bitmap:
                    recordings = []
                    for which in ("original", "clean"):
                        data = self.ws.dispatch("process_audio", {**handle, "which": which, "start": 0})
                        with wave.open(io.BytesIO(data)) as wav:
                            self.assertEqual(wav.getparams()[:4], (1, 2, 32000, 211200))
                            recordings.append(wav.readframes(wav.getnframes()))
                    self.assertNotEqual(*recordings)
                view = self.ws.dispatch("process_apply", handle)["project"]
                rows = view["segments"]
                self.assertEqual(view["checks"]["ocr"], "done")
                self.assertEqual(view["checks"]["denoise"], "done" if bitmap else "not_run")
                self.assertEqual([(r["start"], r["end"]) for r in rows], [(6400, 102400), (115200, 198400)])
                self.assertTrue(all(r["review"] == "pending" and r["ocr_confidence"] > 0.9 for r in rows))
                self.assertTrue(all(r["text"] == (r["subtitle"] if bitmap else "") for r in rows))
                self.assertFalse(list(self.root.glob("clean-*")))
                if not bitmap:
                    token = self.upload(SOURCE)
        self.ws.current.edit({"action": "review", "revision": 0, "id": rows[0]["id"], "review": "keep"})
        current = {"project": view["id"], "revision": 1}
        plan = self.ws.dispatch("preview", current)
        batch = Path(self.ws.dispatch("export", {**current, "token": plan["token"]})["path"])
        manifest = json.loads((batch / "manifest.json").read_bytes())
        self.assertEqual(manifest["source"]["ocr"]["index"], 2)
        self.assertEqual(manifest["ocr_events"]["cue2"]["original_ms"], [4000, 6600])
        self.assertEqual(manifest["annotations"][0]["ocr_confidence"], rows[0]["ocr_confidence"])
        with wave.open(str(next(batch.glob("*.wav")))) as clip:
            self.assertEqual(clip.getnframes(), 96000)
            self.assertEqual(clip.readframes(96000), self.ws.current.samples[6400:102400].tobytes())

    @unittest.skipUnless(
        (DATA / "t2-voice.wav").exists() and denoise.capability()["available"], "需本地 DPDFNet 与合成语音"
    )
    def test_combined_cleanup_chain(self):
        token = self.upload(DATA / "t2-voice.wav")
        handle, status = self.start(token, denoise=True, dereverb=True, audio_index=0)
        self.assertTrue(status["result"]["compare"])
        view = self.ws.dispatch("process_apply", handle)["project"]
        stats = view["source"]["cleaning"]
        self.assertEqual(stats["separation"]["status"], "not_run")
        self.assertEqual(stats["denoise"]["status"], "done")
        self.assertEqual(stats["dereverb"]["status"], "done")
        self.assertEqual(view["master"]["frames"], 290405)
