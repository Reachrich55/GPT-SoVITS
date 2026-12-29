"""Exercise subtitle previews through the same revision and confirmation path as the UI."""

import copy
import io
import json
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from dataset_workbench.server import Workspace

TESTS = Path(__file__).resolve().parents[2] / ".workbench-data" / "tests"
SRT = ("1\n00:00:00,900 --> 00:00:01,900\n你好。\n\n2\n00:00:02,900 --> 00:00:03,900\n下午好。\n").encode()


def intervals(rows):
    return [(r["start"], r["end"]) for r in rows]


class ProposalTests(unittest.TestCase):
    def setUp(self):
        TESTS.mkdir(parents=True, exist_ok=True)
        directory = tempfile.TemporaryDirectory(prefix="字幕校准-", dir=TESTS)
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.workspace = Workspace(root, root)
        self.addCleanup(self.workspace.close)

    @property
    def project(self):
        return self.workspace.current.data

    @property
    def path(self):
        return self.workspace.current.directory / "project.json"

    def upload(self, name, content):
        return self.workspace.upload(name, io.BytesIO(content), len(content))["token"]

    def create(self, *, translated=False, subtitles=True):
        audio = np.zeros(160_000, dtype="<i2")
        audio[32_003:63_985] = -5000
        audio[96_005:127_980] = 5000
        raw = io.BytesIO()
        with wave.open(raw, "wb") as output:
            output.setparams((1, 2, 32_000, 0, "NONE", "not compressed"))
            output.writeframes(audio.tobytes())
        self.workspace.dispatch(
            "create",
            {
                "token": self.upload("录音.wav", raw.getvalue()),
                "subtitle": self.upload("台词.srt", SRT) if subtitles else None,
                "audio_index": 0,
                "speaker": "甲",
                "language": "JA" if translated else "ZH",
                "reference_only": translated,
                "offset_ms": 50,
            },
        )

    def reopen(self):
        self.workspace.dispatch("open", {"project": self.project["id"]})

    def edit(self, action, index=0, **fields):
        self.workspace.dispatch(
            "edit",
            {
                "action": action,
                "id": self.project["segments"][index]["id"],
                "project": self.project["id"],
                "revision": self.project["revision"],
                **fields,
            },
        )

    def preview(self, *, offset_ms=100, window_ms=0, state="ready"):
        job = self.workspace.dispatch(
            "process",
            {
                "kind": "align",
                "project": self.project["id"],
                "revision": self.project["revision"],
                "offset_ms": offset_ms,
                "window_ms": window_ms,
                "threshold_db": -42,
            },
        )
        self.workspace.job.thread.join(10)
        status = self.workspace.dispatch("process_status", job)
        self.assertEqual(status["state"], state, status["error"])
        return job, status["result"]

    def test_preview_apply_and_undo_on_reopened_project(self):
        self.create()
        self.edit("edit", fields={"text": "校订后的台词"})
        self.edit("review", review="keep")
        before = copy.deepcopy(self.project)
        saved = self.path.read_bytes()
        job, result = self.preview(window_ms=200)
        self.assertEqual(result["count"], 2)
        self.assertEqual(intervals(result["rows"]), [(32_003, 63_985), (96_005, 127_980)])
        self.assertEqual(self.project, before)
        self.assertEqual(self.path.read_bytes(), saved)
        self.workspace.dispatch("process_apply", job)
        self.reopen()
        self.assertEqual(self.project["revision"], before["revision"] + 1)
        self.assertEqual(self.project["checks"]["alignment"], "done")
        self.assertEqual(intervals(self.project["segments"]), intervals(result["rows"]))
        row = self.project["segments"][0]
        self.assertEqual((row["text"], row["subtitle"], row["review"]), ("校订后的台词", "你好。", "pending"))
        self.assertEqual(row["original_ms"], [900, 1900])
        self.assertEqual(row["original_samples"], [30_400, 62_400])
        self.assertEqual(self.project["cues"], before["cues"])
        self.edit("undo")
        self.reopen()
        for key in ("segments", "checks", "cues", "warnings", "master", "source"):
            self.assertEqual(self.project[key], before[key])

    def test_repeated_alignment_is_absolute_and_restoring_one_sentence_leaves_other_untouched(self):
        self.create(translated=True)
        job, result = self.preview()
        self.assertEqual(intervals(result["rows"]), [(33_600, 65_600), (97_600, 129_600)])
        self.workspace.dispatch("process_apply", job)
        self.reopen()
        a, b = self.project["segments"]
        self.assertEqual((a["text"], a["subtitle"], a["language"]), ("", "你好。", "JA"))
        self.assertTrue(a["reference_only"])
        unchanged, result = self.preview()
        self.assertEqual(result["count"], 0)
        with self.assertRaises(ValueError):
            self.workspace.dispatch("process_apply", unchanged)
        _, result = self.preview(offset_ms=-25)
        self.assertEqual(intervals(result["rows"]), [(29_600, 61_600), (93_600, 125_600)])
        self.edit("edit", fields={"text": "こんにちは。"})
        self.edit("restore")
        self.reopen()
        restored, other = self.project["segments"]
        self.assertEqual((restored["start"], restored["end"]), (30_400, 62_400))
        self.assertEqual(restored["text"], "こんにちは。")
        self.assertNotIn("alignment", restored)
        self.assertEqual(other, b)

    def test_locked_boundaries_survive_alignment_and_restore_releases_lock(self):
        self.create()
        self.edit("edit", fields={"start": 30_401})
        self.edit("review", review="keep")
        locked = self.project["segments"][0]
        job, result = self.preview()
        self.assertEqual(result["count"], 1)
        self.assertTrue(result["rows"][0]["skipped"])
        self.workspace.dispatch("process_apply", job)
        self.reopen()
        self.assertEqual(self.project["segments"][0], locked)
        self.edit("restore")
        _, result = self.preview()
        self.assertTrue(result["rows"][0]["changed"])

    def test_t1_legacy_split_and_manual_edits_remain_protected_including_after_undo(self):
        self.create()
        self.edit("edit", 1, fields={"start": 95_555})
        self.edit("split", at=48_000, position=1)
        legacy = json.loads(self.path.read_bytes())
        legacy["checks"].pop("alignment", None)
        snapshots = [legacy["segments"], *(entry[key] for entry in legacy["history"] for key in ("before", "after"))]
        for rows in snapshots:
            for row in rows:
                for field in ("boundary_locked", "split_from", "text_edited"):
                    row.pop(field, None)
        self.path.write_text(json.dumps(legacy, ensure_ascii=False), encoding="utf-8")
        self.reopen()
        _, result = self.preview()
        self.assertTrue(all(r["skipped"] for r in result["rows"]))
        for i in (0, 1):
            with self.assertRaises(ValueError):
                self.edit("restore", i)
        self.edit("undo")
        _, result = self.preview()
        self.assertEqual([r["skipped"] for r in result["rows"]], [False, True])
        self.edit("restore", 1)
        _, result = self.preview()
        self.assertEqual(result["count"], 2)

    def test_cancel_stale_and_switched_previews_cannot_modify_project(self):
        self.create()
        saved = self.path.read_bytes()
        job, _ = self.preview()
        self.workspace.dispatch("process_cancel", job)
        self.assertEqual(self.path.read_bytes(), saved)
        job, _ = self.preview()
        self.edit("edit", fields={"text": "保留人工校订"})
        with self.assertRaises(ValueError):
            self.workspace.dispatch("process_apply", job)
        job, _ = self.preview()
        self.reopen()
        with self.assertRaises(ValueError):
            self.workspace.dispatch("process_apply", job)
        self.assertEqual(self.project["segments"][0]["text"], "保留人工校订")
        self.assertEqual(self.project["revision"], 1)

    def test_no_subtitle_track_fails_preview_without_writing_project(self):
        self.create(subtitles=False)
        saved = self.path.read_bytes()
        job, result = self.preview(state="failed")
        self.assertIsNone(result)
        with self.assertRaises(ValueError):
            self.workspace.dispatch("process_apply", job)
        self.assertEqual(self.path.read_bytes(), saved)
