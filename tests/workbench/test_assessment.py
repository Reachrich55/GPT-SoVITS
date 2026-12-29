"""The real Workspace contract, including reversible results and private enrollment."""

import io
import json
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from dataset_workbench import forced, multilingual, overlap, speaker
from dataset_workbench.project import Project
from dataset_workbench.server import ROOT, Workspace

DATA = ROOT / "tests"
REAL = all(x.capability()["available"] for x in (forced, multilingual, overlap, speaker)) and all(
    (DATA / name).is_file() for name in ("t3-ja.wav", "t3-ja-zh.srt", "t3-zh-0.wav", "t3-zh-1.wav")
)


class AssessmentTests(unittest.TestCase):
    def test_interrupted_reference_transaction(self):
        with self.assertRaises(ValueError):
            self.ws.enroll(io.BytesIO(b"abcdef"), 10, {**self.current(), "lengths": [5, 5], "threshold": 0.55})
        self.assertEqual(self.ws.uploads, {})
        self.assertIsNone(self.ws.job)
        self.assertEqual(list(self.root.iterdir()), [self.ws.projects])

    def test_manual_music_review_independent_from_overlap_and_reversible(self):
        import csv

        marked = self.edit("music_review", status="present")
        self.assertIn("residual_music", [f["type"] for f in marked["flags"]])
        self.assertEqual(self.ws.current.data["checks"]["overlap"], "not_run")
        self.assertNotIn("overlap_info", marked)
        self.edit("review", review="keep")
        plan = self.ws.dispatch("preview", self.current())
        batch = Path(self.ws.dispatch("export", {**self.current(), "token": plan["token"]})["path"])
        with (batch / "review.csv").open(encoding="utf-8-sig", newline="") as f:
            annotations = [json.loads(s["music_info"]) for s in csv.DictReader(f)]
        self.assertEqual(annotations[0]["status"], "present")
        self.assertEqual(annotations[1]["status"], "not_run")
        self.assertEqual(
            json.loads((batch / "manifest.json").read_bytes())["annotations"][0]["music_info"], marked["music_info"]
        )
        updated = self.edit("music_review", status="absent")
        self.assertNotIn("residual_music", [f["type"] for f in updated["flags"]])
        self.assertEqual(updated["review"], "keep")
        self.assertNotIn("music_info", self.edit("edit", fields={"start": 1}))
        self.assertEqual(self.edit("undo")["music_info"]["status"], "absent")
        with self.assertRaises(ValueError):
            self.edit("music_review", status="inferred")

    def setUp(self):
        DATA.mkdir(exist_ok=True, parents=True)
        tmp = tempfile.TemporaryDirectory(dir=DATA)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ws = Workspace(self.root, self.root)
        self.addCleanup(self.ws.close)
        self.ws.dispatch("demo", {})

    def current(self):
        d = self.ws.current.data
        return {"project": d["id"], "revision": d["revision"]}

    def edit(self, action, **fields):
        sid = self.ws.current.data["segments"][0]["id"]
        return self.ws.dispatch("edit", {**self.current(), "id": sid, "action": action, **fields})["project"][
            "segments"
        ][0]

    def job(self, kind, expected="ready", **params):
        handle = self.ws.dispatch("process", {**self.current(), "kind": kind, **params})
        self.ws.job.thread.join(60)
        status = self.ws.dispatch("process_status", handle)
        self.assertEqual(status["state"], expected, status["error"])
        return handle

    def apply(self, kind, **params):
        job = self.job(kind, **params)
        return self.ws.dispatch("process_apply", job)["project"]["segments"]

    def upload(self, content, i):
        return self.ws.upload(f"private-ref-{i}.wav", io.BytesIO(content), len(content))["token"]

    def test_upload_errors_do_not_leak_reference_or_mutate_project(self):
        tokens = [self.upload(b"bad", i) for i in range(2)]
        with self.assertRaises(ValueError):
            self.ws.dispatch("process", {**self.current(), "kind": "speaker", "references": [tokens[0]] * 2})
        handle = self.job("speaker", expected="failed", references=tokens, threshold=0.55)
        result = self.ws.dispatch("process_status", handle)
        self.assertNotIn("private-ref", result["error"])
        self.assertEqual(self.ws.uploads, {})
        self.assertFalse(any((self.root / t).exists() for t in tokens))
        self.assertFalse(list(self.root.glob("enroll-*")))
        self.assertEqual(self.current()["revision"], 0)

    def test_unavailable_detectors_no_network_zero_risk_or_apply(self):
        with (
            patch.object(multilingual, "MODEL_DIR", self.root),
            patch.object(overlap, "MODEL_DIR", self.root),
            patch.object(speaker, "MODEL_DIR", self.root),
            patch("socket.socket.connect", side_effect=AssertionError("network")) as network,
        ):
            caps = self.ws.dispatch("capabilities", {})
            self.assertFalse(any(caps[k]["available"] for k in ("forced", "speaker", "overlap", "multilingual")))
            for kind in ("forced", "overlap"):
                handle = self.job(kind, trim=False, original_language=True)
                result = self.ws.dispatch("process_status", handle)["result"]
                self.assertEqual(result["count"], 0)
                self.assertTrue(all(r["status"] == "not_run" and r.get("ratio") is None for r in result["rows"]))
                with self.assertRaises(ValueError):
                    self.ws.dispatch("process_apply", handle)
            rows = self.apply("transcribe")
            self.assertTrue(all(r["asr_info"]["status"] == "not_run" and r["text"] for r in rows))
            network.assert_not_called()

    def test_confirm_language_and_enforce_revision(self):
        self.job("forced", expected="failed", trim=True, original_language=False)
        handle = self.job("overlap")
        self.edit("edit", fields={"text": "工作台"})
        with self.assertRaises(ValueError):
            self.ws.dispatch("process_apply", handle)
        self.assertEqual(self.ws.current.data["segments"][0]["text"], "工作台")

    def test_manual_add_and_long_mandarin_retry_keep_correct_engine(self):
        self.edit("add", start=4000, end=12000)
        added = next(s for s in self.ws.current.data["segments"] if s["source"] == "manual")
        self.assertTrue(added["boundary_locked"])
        source = self.root / "long.wav"
        with wave.open(str(source), "wb") as w:
            w.setparams((1, 2, 32000, 0, "NONE", ""))
            w.writeframes(bytes(32000 * 2 * 61))
        self.ws.current = Project.create(self.ws.projects, source, language="ZH")
        sid = self.ws.current.data["segments"][0]["id"]
        with patch.object(multilingual, "MODEL_DIR", self.root), patch("dataset_workbench.asr.recognize") as paraformer:
            row = self.apply("retry", id=sid)[0]
            self.assertEqual(row["asr_info"]["model"], multilingual.MODEL)
            self.edit("edit", fields={"end": 32000})
            self.apply("retry", id=sid)
            paraformer.assert_not_called()

    @unittest.skipUnless(REAL, "需本地模型和合成录音")
    def test_japanese_with_translated_subtitles_to_confirmed_export(self):
        self.ws.current = Project.create(
            self.ws.projects, DATA / "t3-ja.wav", language="JA", subtitle=DATA / "t3-ja-zh.srt", reference_only=True
        )
        originals = self.ws.current.data["segments"]
        self.assertTrue(all(not s["text"] and s["subtitle"] for s in originals))
        self.job("forced", original_language=True, trim=True)
        self.assertEqual(self.ws.job.result["count"], 0)
        rows = self.apply("transcribe")
        self.assertEqual(
            [r["text"] for r in rows], ["今日はいい天気ですね", "明日は学校に行きます", "ありがとうございます"]
        )
        self.assertEqual([r["subtitle"] for r in rows], [r["subtitle"] for r in originals])
        self.edit("edit", fields={"text": "今日はいい天気ですね。"})
        self.edit("review", review="keep")
        first = self.apply("retry", id=rows[0]["id"])[0]
        self.assertEqual(first["text"], "今日はいい天気ですね。")
        self.assertEqual(first["review"], "keep")
        self.assertEqual(self.edit("adopt")["text"], "今日はいい天気ですね")
        self.edit("undo")
        tokens = [self.upload((DATA / f"t3-zh-{i}.wav").read_bytes(), i) for i in range(2)]
        scored = self.apply("speaker", references=tokens, threshold=0.55)
        self.assertEqual(scored[0]["review"], "keep")
        self.assertTrue(all(s["speaker_info"]["score"] is not None for s in scored))
        self.assertFalse(any((self.root / t).exists() for t in tokens))
        self.assertFalse(list(self.root.glob("enroll-*")))
        checked = self.apply("overlap")
        self.assertTrue(all(s["overlap_info"]["status"] == "ok" for s in checked))
        changed = self.apply("forced", original_language=True, trim=True)
        self.assertTrue(all(r["forced_info"]["status"] == "ok" for r in changed))
        self.assertEqual(changed[0]["review"], "pending")
        self.assertFalse({"speaker_info", "overlap_info"} & changed[0].keys())
        self.assertFalse({"speaker_info", "overlap_info"} & self.ws.current.data["history"][-1]["after"][0].keys())
        self.assertEqual(self.ws.current.data["checks"]["asr"], "not_run")
        self.assertIn("asr_stale", [f["type"] for f in changed[0]["flags"]])
        self.assertEqual(self.edit("undo")["speaker_info"], scored[0]["speaker_info"])
        before = self.apply("forced", original_language=True, trim=False)
        self.assertTrue(all(s["forced_info"]["anchors"] for s in before))
        self.assertEqual(before[0]["review"], "keep")
        d = self.ws.current.directory
        data = (d / "project.json").read_text(encoding="utf8")
        self.assertNotIn("private-ref", data)
        self.assertNotIn("embedding", data)
        self.assertFalse(any(t in data for t in tokens))
        opened = self.ws.dispatch("open", self.current())
        self.assertEqual(opened["segments"], before)
        plan = self.ws.dispatch("preview", self.current())
        batch = Path(self.ws.dispatch("export", {**self.current(), "token": plan["token"]})["path"])
        manifest = json.loads((batch / "manifest.json").read_bytes())
        self.assertEqual(len(manifest["annotations"]), 3)
        self.assertEqual(manifest["annotations"][0]["forced_info"]["anchors"], before[0]["forced_info"]["anchors"])
        self.assertIn("overlap_info", (batch / "review.csv").read_text(encoding="utf-8-sig"))
        self.assertEqual(
            (batch / "train.list").read_text(encoding="utf8").strip().split("|")[-2:], ["JA", "今日はいい天気ですね。"]
        )
        with wave.open(str(next(batch.glob("*.wav")))) as w:
            self.assertEqual(w.getnframes(), before[0]["end"] - before[0]["start"])
        updated = self.edit("edit", fields={"text": "変更しました"})
        self.assertNotIn("forced_info", updated)
        self.assertIn("speaker_info", updated)
        self.assertEqual(self.ws.current.data["checks"]["forced"], "partial")
        self.edit("undo")
        self.edit("split", at=35000, position=3)
        for s in self.ws.current.data["segments"][:2]:
            self.assertFalse({"speaker_info", "overlap_info", "forced_info"} & s.keys())
        self.edit("undo")
        self.edit("merge")
        self.assertFalse({"speaker_info", "overlap_info", "forced_info"} & self.ws.current.data["segments"][0].keys())

    @unittest.skipUnless(REAL, "需本地模型和合成录音")
    def test_draft_japanese_without_subtitles(self):
        self.ws.current = Project.create(self.ws.projects, DATA / "t3-ja.wav", language="JA")
        rows = self.apply("draft", threshold_db=-42, min_silence_ms=350, max_seconds=15, recognize=True)
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(s["text"] and s["asr_info"]["language"] == "JA" for s in rows))
        self.assertTrue(np.all(np.diff([s["start"] for s in rows]) > 0))
        self.edit("merge")
        self.assertEqual(self.ws.current.data["checks"]["asr"], "partial")
        self.edit("merge")
        self.assertEqual(self.ws.current.data["checks"]["asr"], "not_run")
