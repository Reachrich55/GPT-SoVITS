"""Exercise the real importer, revision store, rule checks and GSV export together."""

import csv
import json
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from dataset_workbench.export import export_batch, preview
from dataset_workbench.project import Project

TESTS = Path(__file__).resolve().parents[2] / ".workbench-data" / "tests"
FULL = "1\n00:00:00,000 --> 00:00:05,000\n春天到了。\n"
PAIR = "1\n00:00:00,000 --> 00:00:01,000\n春天\n\n2\n00:00:01,000 --> 00:00:05,000\n到了。\n"


def apply(project, action, index=0, **args):
    return project.edit(
        {
            "action": action,
            "revision": project.data["revision"],
            "id": project.data["segments"][index]["id"],
            **args,
        }
    )


def issues(segment):
    return {flag["type"] for flag in segment["flags"]}


class ProjectTests(unittest.TestCase):
    def setUp(self):
        TESTS.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=TESTS, prefix="工程测试-")
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.root = self.directory / "工程"
        self.source = self.directory / "同名素材.wav"
        self.subtitle = self.source.with_suffix(".srt")
        self.batch = self.directory / "训练集"
        # Nonperiodic PCM makes even a one-frame shift detectable.
        self.pcm = np.random.default_rng(5).integers(-4000, 4001, size=160_000, dtype="<i2").tobytes()
        self.write_wav(self.pcm)

    def write_wav(self, pcm):
        with wave.open(str(self.source), "wb") as wav:
            wav.setparams((1, 2, 32_000, 0, "NONE", "not compressed"))
            wav.writeframes(pcm)

    def create(self, srt=FULL, **kwargs):
        self.subtitle.write_text(srt, encoding="utf-8")
        return Project.create(self.root, self.source, subtitle=self.subtitle, speaker="甲", **kwargs)

    def reopen(self, project):
        return Project.open(self.root, project.data["id"])

    def test_full_and_adjacent_exports_exact_pcm(self):
        original = self.source.read_bytes()
        project = self.create()
        self.assertEqual(project.data["master"]["frames"], 160_000)
        apply(project, "review", review="keep")
        first = export_batch(project.data, project.directory, self.batch)
        with wave.open(str(self.batch / first["files"][0]["file"]), "rb") as wav:
            self.assertEqual(wav.getnframes(), 160_000)
            self.assertEqual(wav.readframes(160_001), self.pcm)

        apply(project, "split", at=32_000, position=2)
        self.assertEqual([s["review"] for s in project.data["segments"]], ["pending", "pending"])
        apply(project, "review", 0, review="keep")
        apply(project, "review", 1, review="keep")
        batch = self.directory / "第二批"
        plan = export_batch(self.reopen(project).data, project.directory, batch)
        self.assertEqual([f["frames"] for f in plan["files"]], [32_000, 128_000])
        chunks = []
        for item in plan["files"]:
            with wave.open(str(batch / item["file"]), "rb") as wav:
                chunks.append(wav.readframes(wav.getnframes()))
        self.assertEqual(b"".join(chunks), self.pcm)
        self.assertEqual(self.source.read_bytes(), original)
        self.assertEqual(self.subtitle.read_text(encoding="utf-8"), FULL)

    def test_absolute_time_reopen_and_single_sample_edit(self):
        project = self.create("1\n00:00:00,860 --> 00:00:04,800\n原文\n")
        apply(project, "review", review="keep")
        project = self.reopen(project)
        row = project.data["segments"][0]
        self.assertEqual((row["start"], row["end"]), (27_520, 153_600))
        self.assertEqual(row["original_ms"], [860, 4800])
        plan = export_batch(project.data, project.directory, self.batch)
        self.assertEqual(plan["frames"], 126_080)
        with wave.open(str(self.batch / plan["files"][0]["file"]), "rb") as wav:
            self.assertEqual(wav.readframes(160_000), self.pcm[2 * 27_520 : 2 * 153_600])
        apply(project, "edit", fields={"start": 27_521, "end": 153_599, "text": "订正"})
        project = self.reopen(project)
        edited = project.data["segments"][0]
        self.assertEqual((edited["start"], edited["end"]), (27_521, 153_599))
        self.assertEqual(edited["original_samples"], [27_520, 153_600])
        self.assertEqual((edited["text"], edited["subtitle"], edited["review"]), ("订正", "原文", "pending"))
        apply(project, "undo")
        self.assertEqual(project.data["segments"], [row])

    def test_merge_split_undo_across_reopen_retains_source_and_audit_trail(self):
        project = self.create(PAIR)
        original = project.data["segments"]
        apply(project, "merge")
        merged = project.data["segments"][0]
        self.assertEqual(merged["source_ids"], original[0]["source_ids"] + original[1]["source_ids"])
        self.assertEqual(merged["text"], "春天到了。")
        apply(project, "split", at=31_999, position=2)
        left, right = project.data["segments"]
        self.assertEqual((left["end"], right["start"]), (31_999, 31_999))
        self.assertEqual((left["text"], right["text"]), ("春天", "到了。"))
        self.assertNotEqual(left["id"], right["id"])
        self.assertEqual(left["source_ids"], right["source_ids"])
        restored = self.reopen(project)
        apply(restored, "undo")
        self.assertEqual(restored.data["segments"], [merged])
        apply(restored, "undo")
        self.assertEqual(restored.data["segments"], original)
        self.assertEqual([h["action"] for h in restored.data["history"]], ["merge", "split", "undo", "undo"])
        self.assertFalse(self.reopen(restored).view()["can_undo"])

    def test_translation_cannot_be_exported_as_original(self):
        project = self.create(reference_only=True, language="JA")
        row = project.data["segments"][0]
        self.assertEqual((row["subtitle"], row["text"]), ("春天到了。", ""))
        self.assertIn("empty_text", issues(row))
        apply(project, "review", review="keep")
        self.assertEqual(preview(project.data, project.directory, self.batch)["count"], 0)
        apply(project, "edit", fields={"text": "春が来た。"})
        apply(project, "review", review="keep")
        plan = export_batch(project.data, project.directory, self.batch)
        line = (self.batch / "train.list").read_text(encoding="utf-8").strip()
        self.assertEqual(line.split("|"), [plan["files"][0]["file"], "甲", "JA", "春が来た。"])
        self.assertEqual(self.reopen(project).data["segments"][0]["subtitle"], "春天到了。")

    def test_no_subtitle_explicit_manual_path_and_all_review_states(self):
        project = Project.create(self.root, self.source)
        row = project.data["segments"][0]
        self.assertEqual((row["asr"], row["text"]), (None, ""))
        self.assertIn("empty_text", issues(row))
        self.assertTrue(any("ASR" in w for w in project.data["warnings"]))
        for name in ("asr", "speaker", "overlap"):
            self.assertEqual(project.data["checks"][name], "not_run")
        apply(project, "edit", fields={"end": 32_000, "text": "台词"})
        apply(project, "review", review="keep")
        apply(project, "add", start=32_000, end=64_000)
        apply(project, "review", 1, review="exclude")
        apply(project, "add", start=64_000, end=160_000)
        plan = export_batch(project.data, project.directory, self.batch)
        self.assertEqual((plan["count"], plan["frames"]), (1, 32_000))
        with (self.batch / "review.csv").open(encoding="utf-8-sig", newline="") as report:
            self.assertEqual([r["review"] for r in csv.DictReader(report)], ["keep", "exclude", "pending"])
        self.assertEqual(json.loads((self.batch / "manifest.json").read_bytes())["files"], plan["files"])

    def test_silent_master_and_clamped_empty_events_are_retained(self):
        self.write_wav(bytes(len(self.pcm)))
        project = self.create(PAIR, offset_ms=-1000)
        a, b = self.reopen(project).data["segments"]
        self.assertEqual((a["review"], b["review"]), ("pending", "pending"))
        self.assertEqual(a["original_samples"], [-32_000, 0])
        self.assertEqual((a["start"], a["end"]), (0, 0))
        self.assertTrue({"clamped", "invalid_duration"} <= issues(a))
        self.assertIn("silence", issues(b))
        self.assertEqual((b["start"], b["end"]), (0, 128_000))

    def test_failed_save_preserves_previous_revision_in_memory_and_on_disk(self):
        project = self.create()
        path = project.directory / "project.json"
        prior = path.read_bytes()
        files = set(project.directory.iterdir())
        for function in ("fsync", "replace"):
            with (
                patch(f"dataset_workbench.project.os.{function}", side_effect=OSError("模拟写入失败")),
                self.assertRaises(OSError),
            ):
                apply(project, "edit", fields={"text": "未保存"})
            self.assertEqual(path.read_bytes(), prior)
            self.assertEqual(project.data, json.loads(prior))
            self.assertEqual(set(project.directory.iterdir()), files)
        self.assertEqual(self.reopen(project).data, project.data)

    def test_same_name_independent_projects_and_tampered_master(self):
        left = self.create()
        right = self.create()
        self.assertNotEqual(left.directory, right.directory)
        for project in (left, right):
            apply(project, "review", review="keep")
        files = [preview(p.data, p.directory, self.batch)["files"][0]["file"] for p in (left, right)]
        self.assertNotEqual(*files)
        broken = left.directory / left.data["master"]["path"]
        damaged = bytearray(broken.read_bytes())
        damaged[-1] ^= 1
        broken.write_bytes(damaged)
        with self.assertRaises(ValueError):
            self.reopen(left)
        self.assertEqual(self.reopen(right).data, right.data)

    def test_invalid_edits_and_stale_request_leave_last_good_revision(self):
        project = self.create(PAIR)
        stale = self.reopen(project)
        apply(project, "edit", 1, fields={"speaker": "乙"})
        with self.assertRaises(ValueError):
            apply(stale, "edit", fields={"text": "旧窗口的内容"})
        with self.assertRaises(ValueError):
            project.edit({"action": "undo", "revision": 0})
        with self.assertRaises(ValueError):
            apply(project, "merge")
        malformed = [
            {"id": "overwrite"},
            {"start": -1},
            {"start": False},
            {"end": 32000.0},
            {"end": 32000.5},
            {"end": 0},
        ]
        for fields in malformed:
            with self.assertRaises(ValueError):
                apply(project, "edit", fields=fields)
        self.assertEqual(self.reopen(project).data["revision"], 1)
