"""Exercise the confirmation boundary with local synthetic PCM and controlled failure cases."""

import csv
import io
import json
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from dataset_workbench import asr, cleaning
from dataset_workbench.server import ROOT, Workspace


def recognition(audio, intervals, *, cancel, progress):
    results = []
    for i, (start, end) in enumerate(intervals):
        status, text, reason = [("done", "新的候选", ""), ("empty", "", "返回空串"), ("failed", "", "模拟失败")][i]
        results.append(
            {
                "start": start,
                "end": end,
                "status": status,
                "text": text,
                "reason": reason,
                "model": "test",
                "inferred": status != "failed",
                "elapsed_ms": 1,
            }
        )
    return results


class PipelineTests(unittest.TestCase):
    def setUp(self):
        tests = ROOT / "tests"
        tests.mkdir(exist_ok=True, parents=True)
        tmp = tempfile.TemporaryDirectory(dir=tests)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ws = Workspace(self.root, self.root)
        self.addCleanup(self.ws.close)
        self.dispatch = self.ws.dispatch
        pcm = np.zeros(144000, dtype="<i2")
        for i in (0, 48000, 96000):
            pcm[i + 500 : i + 32000] = 1640
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as audio:
            audio.setparams((1, 2, 32000, 0, "NONE", ""))
            audio.writeframes(pcm.tobytes())
        self.source = buffer.getvalue()
        self.token = self.ws.upload("三段.wav", io.BytesIO(self.source), len(self.source))
        self.fields = {
            **self.token,
            "speaker": "旁白",
            "language": "ZH",
            "audio_index": 0,
            "reference_only": False,
            "offset_ms": 0,
        }

    def current(self):
        data = self.ws.current.data
        return {"project": data["id"], "revision": data["revision"]}

    def edit(self, index, action, **fields):
        sid = self.ws.current.data["segments"][index]["id"]
        return self.dispatch("edit", {**self.current(), "id": sid, "action": action, **fields})["project"]

    def generate(self, kind="draft", expected="ready", **fields):
        params = {
            "kind": kind,
            "threshold_db": -42,
            "min_silence_ms": 350,
            "max_seconds": 15,
            "recognize": True,
            **fields,
        }
        if kind != "clean":
            params.update(self.current())
        job = self.dispatch("process", params)
        self.ws.job.thread.join(10)
        status = self.dispatch("process_status", job)
        self.assertEqual(status["state"], expected, status["error"])
        return job

    def apply(self, *args, **kwargs):
        job = self.generate(*args, **kwargs)
        return self.dispatch("process_apply", job)["project"]

    def test_missing_engines_no_network_and_manual_export(self):
        with (
            patch.object(asr, "MODEL_DIR", self.root / "missing"),
            patch.object(cleaning, "MODEL", self.root / "missing.onnx"),
            patch("socket.socket.connect", side_effect=AssertionError("network access")) as network,
            patch.object(asr, "_load") as load,
            patch.object(cleaning, "_session") as session,
        ):
            self.dispatch("create", self.fields)
            caps = self.dispatch("capabilities", {})
            self.assertFalse(caps["asr"]["available"] or caps["separation"]["available"])
            project = self.apply()
            self.assertEqual(len(project["segments"]), 3)
            self.assertTrue(all(s["asr_info"]["status"] == "not_run" and not s["text"] for s in project["segments"]))
            self.edit(0, "edit", fields={"text": "人工输入"})
            self.edit(0, "review", review="keep")
            preview = self.dispatch("preview", self.current())
            publish = self.dispatch("export", {**self.current(), "token": preview["token"]})
            batch = Path(publish["path"])
            self.assertEqual(len(list(batch.glob("*.wav"))), 1)
            self.assertIn("人工输入", (batch / "train.list").read_text(encoding="utf-8"))
            self.assertEqual(json.loads((batch / "manifest.json").read_bytes())["checks"]["asr"], "not_run")
            load.assert_not_called()
            session.assert_not_called()
            network.assert_not_called()

    def test_missing_model_during_cleaning_retains_upload_for_t1(self):
        with patch.object(cleaning, "MODEL", self.root / "absent"):
            self.generate("clean", expected="failed", separation=True, dereverb=False, **self.fields)
        self.assertFalse(self.dispatch("list", {}))
        self.assertFalse(list(self.root.glob("clean-*")))
        view = self.dispatch("create", self.fields)
        self.assertEqual(view["checks"]["separation"], "not_run")
        self.assertEqual((self.ws.current.directory / "audio/master.wav").read_bytes(), self.source)

    def test_only_split_without_loading_engines_can_undo_and_redraft(self):
        self.dispatch("create", self.fields)
        with patch.object(asr, "recognize") as infer:
            draft = self.apply(recognize=False)
            infer.assert_not_called()
        self.assertEqual(len(draft["segments"]), 3)
        self.assertFalse(any(s["text"] or s["asr"] for s in draft["segments"]))
        self.assertEqual(draft["checks"]["asr"], "not_run")
        self.assertFalse(draft["can_draft"])
        self.assertTrue(self.edit(0, "undo")["can_draft"])
        self.edit(0, "edit", fields={"text": "不可覆盖"})
        self.generate(expected="failed")
        self.assertEqual(self.ws.current.data["segments"][0]["text"], "不可覆盖")

    def test_record_failures_retry_one_and_preserve_corrections(self):
        self.dispatch("create", self.fields)
        with patch.object(asr, "recognize", side_effect=recognition) as engine:
            data = self.apply()
            a, b, c = data["segments"]
            self.assertEqual([s["asr_info"]["status"] for s in (a, b, c)], ["done", "empty", "failed"])
            self.assertFalse(b["text"] or c["text"])
            self.assertTrue(all(s["review"] == "pending" for s in (a, b, c)))
            self.assertTrue(any(f["type"] == "asr_failed" for f in c["flags"]))
            self.edit(0, "edit", fields={"text": "人工内容"})
            self.edit(0, "review", review="keep")
            updated = self.apply("retry", id=a["id"])["segments"][0]
            self.assertEqual(engine.call_args.args[1], [(a["start"], a["end"])])
            self.assertEqual((updated["text"], updated["review"]), ("人工内容", "keep"))
            self.assertEqual(updated["asr"], "新的候选")
            adopted = self.edit(0, "adopt")["segments"][0]
            self.assertEqual((adopted["text"], adopted["review"]), ("新的候选", "pending"))
            self.edit(0, "undo")
            self.edit(1, "edit", fields={"text": "原稿"})
            self.edit(1, "edit", fields={"text": ""})
            self.assertEqual(self.apply("retry", id=b["id"])["segments"][1]["text"], "")
            self.edit(2, "review", review="keep")
            plan = self.dispatch("preview", self.current())
            batch = Path(self.dispatch("export", {**self.current(), "token": plan["token"]})["path"])
            self.assertEqual(plan["count"], 1)
            with (batch / "review.csv").open(encoding="utf-8-sig", newline="") as f:
                reports = list(csv.DictReader(f))
            self.assertEqual(reports[2]["asr_status"], "failed")
            self.assertIn("模拟失败", reports[2]["asr_reason"])
            rows = self.apply("retry", id=c["id"])["segments"]
            self.assertEqual(engine.call_args.args[1], [(c["start"], c["end"])])
            self.assertEqual(rows[2]["text"], "新的候选")
            self.assertEqual(rows[0]["text"], "人工内容")
            self.assertEqual(self.dispatch("open", self.current())["segments"], rows)

    def test_stale_transcription_cannot_be_adopted_after_retiming(self):
        self.dispatch("create", self.fields)
        with patch.object(asr, "recognize", side_effect=recognition):
            draft = self.apply()
        row = self.edit(0, "edit", fields={"start": draft["segments"][0]["start"] + 1, "text": "校订"})["segments"][0]
        self.assertTrue(any(f["type"] == "asr_stale" for f in row["flags"]))
        with self.assertRaises(ValueError):
            self.edit(0, "adopt")
