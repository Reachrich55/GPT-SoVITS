"""Synthetic acceptance checks. Never import the upstream training entry point."""

import ast
import csv
import hashlib
import json
import random
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from dataset_workbench.export import LANGUAGES, export_batch, preview

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / ".workbench-data" / "tests"
PCM = random.Random(2026).randbytes(2 * 160_000)


def sentence(sid, start=0, end=160_000, **fields):
    return {
        "id": sid,
        "start": start,
        "end": end,
        "speaker": "旁白",
        "language": "ZH",
        "text": "你好，世界。",
        "review": "keep",
        "flags": [],
        **fields,
    }


class TestExport(unittest.TestCase):
    def setUp(self):
        DATA.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=DATA, prefix="合成样例 ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.master = self.root / "母带.wav"
        with wave.open(str(self.master), "wb") as wav:
            wav.setparams((1, 2, 32_000, 0, "NONE", "not compressed"))
            wav.writeframes(PCM)
        self.batch = self.root / "导出" / "批次 01"
        self.project = {
            "id": "p01",
            "schema_version": 1,
            "source": {"name": "同名.wav"},
            "master": {
                "id": "m01",
                "path": self.master.name,
                "frames": 160_000,
                "sample_rate": 32_000,
                "sha256": hashlib.sha256(self.master.read_bytes()).hexdigest(),
            },
            "checks": {"level": "done", "overlap": "not_run", "speaker": "not_run"},
            "segments": [sentence("s001")],
        }

    def plan(self):
        return preview(self.project, self.root, self.batch)

    def publish(self):
        return export_batch(self.project, self.root, self.batch)

    def read_clip(self, item):
        with wave.open(str(self.batch / item["file"]), "rb") as wav:
            self.assertEqual(wav.getparams()[:4], (1, 2, 32_000, item["frames"]))
            return wav.readframes(item["frames"])

    def read_review(self):
        with (self.batch / "review.csv").open(encoding="utf-8-sig", newline="") as report:
            return list(csv.DictReader(report))

    def test_exact_samples_and_no_preview_writes(self):
        original = self.master.read_bytes()
        for name, cuts, lengths in (
            ("全段", [(0, 160_000)], [160_000]),
            ("相邻", [(0, 32_000), (32_000, 160_000)], [32_000, 128_000]),
            ("860-4800ms", [(27_520, 153_600)], [126_080]),
            ("单帧", [(159_999, 160_000)], [1]),
        ):
            with self.subTest(name=name):
                self.batch = self.batch.with_name(name)
                self.project["segments"] = [sentence(str(i), a, b) for i, (a, b) in enumerate(cuts)]
                plan = self.plan()
                self.assertFalse(self.batch.exists())
                self.assertEqual(plan, self.publish())
                self.assertEqual(plan["frames"], sum(lengths))
                manifest = json.loads((self.batch / "manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest["master"], self.project["master"])
                self.assertEqual(manifest["files"], plan["files"])
                self.assertEqual([clip["frames"] for clip in manifest["files"]], lengths)
                combined = b"".join(self.read_clip(item) for item in manifest["files"])
                self.assertEqual(combined, PCM[2 * cuts[0][0] : 2 * cuts[-1][1]])
        self.assertEqual(original, self.master.read_bytes())

    def test_three_decisions_and_gsv_read_contract(self):
        flags = [{"type": "low_level", "reason": "电平偏低"}]
        self.project["segments"] = [
            sentence("保留", 0, 32_000, flags=flags, language="zh"),
            sentence("排除", 32_000, 64_000, review="exclude"),
            sentence("复核", 64_000, 160_000, review="pending"),
        ]
        plan = self.publish()
        self.assertEqual(plan["speakers"], {"旁白": {"count": 1, "frames": 32_000}})
        rows = self.read_review()
        self.assertEqual([row["review"] for row in rows], ["keep", "exclude", "pending"])
        self.assertEqual(json.loads(rows[0]["flags"]), flags)
        self.assertEqual(json.loads(rows[1]["checks"])["speaker"], "not_run")
        self.assertTrue(rows[1]["reason"] and rows[2]["reason"])

        # Read the actual language table without executing its imports and BERT setup.
        parser = ROOT / "GPT_SoVITS" / "prepare_datasets" / "1-get-text.py"
        tree = ast.parse(parser.read_text(encoding="utf-8"))
        mapping = next(
            ast.literal_eval(node.value)
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "language_v1_to_language_v2"
        )
        self.assertTrue(LANGUAGES.issubset(mapping))
        lines = (self.batch / "train.list").read_text(encoding="utf-8").strip("\n").split("\n")
        self.assertEqual(len(lines), 1)
        wav_name, spk_name, language, text = lines[0].split("|")
        self.assertEqual((wav_name, spk_name, mapping[language], text), (rows[0]["file"], "旁白", "zh", "你好，世界。"))
        self.assertTrue((self.batch / wav_name).is_file())

    def test_invalid_rows_reported_but_never_written_to_training_list(self):
        invalid = [
            {"text": "竖|线"},
            {"text": "\n换行"},
            {"text": "空\u2028行"},
            {"text": " "},
            {"text": ""},
            {"speaker": "甲|乙"},
            {"speaker": ""},
            {"language": "AUTO"},
            {"language": "ZH\r"},
            {"end": 0},
            {"end": 160_001},
            {"start": -1},
            {"start": 1.25},
        ]
        self.project["segments"].extend(sentence(str(i), **fields) for i, fields in enumerate(invalid))
        plan = self.publish()
        self.assertEqual(len(plan["skipped"]), len(invalid))
        self.assertEqual(plan["count"], 1)
        rows = self.read_review()
        self.assertEqual(len(rows), 1 + len(invalid))
        self.assertTrue(all(row["reason"] and not row["file"] for row in rows[1:]))
        self.assertEqual(len((self.batch / "train.list").read_text(encoding="utf-8").splitlines()), 1)

    def test_no_valid_keep_does_not_create_an_empty_batch(self):
        self.project["segments"] = [sentence("s1", text="", reference_only=True, subtitle="翻译")]
        self.assertEqual(self.plan()["count"], 0)
        with self.assertRaises(ValueError):
            self.publish()
        self.assertFalse(self.batch.exists())

    def test_stable_safe_distinct_names(self):
        self.project["segments"] = [sentence("../s:1", speaker="角色/甲"), sentence("../s?1", speaker="角色:甲")]
        first = self.plan()["files"]
        self.assertEqual(first, self.publish()["files"])
        self.assertNotEqual(first[0]["file"], first[1]["file"])
        for item in first:
            self.assertNotRegex(item["file"], r'[\\/:*?"<>|]')
        self.batch = self.batch.with_name("批次 02")
        self.assertEqual(first, self.plan()["files"])
        self.project["master"]["id"] = "同名素材的另一条母带"
        self.assertNotEqual(first[0]["file"], self.plan()["files"][0]["file"])
        self.project["segments"].append(sentence("../s:1"))
        self.assertTrue(self.plan()["conflicts"])
        with self.assertRaises(ValueError):
            self.publish()

    def test_cannot_overwrite_or_publish_an_interrupted_batch(self):
        self.publish()
        old = {path: path.read_bytes() for path in self.batch.iterdir()}
        self.assertTrue(self.plan()["conflicts"])
        with self.assertRaises(FileExistsError):
            self.publish()
        self.batch = self.batch.with_name("中断批次")
        with (
            patch("dataset_workbench.export._write_reports", side_effect=OSError("模拟写盘中断")),
            self.assertRaises(OSError),
        ):
            self.publish()
        self.assertFalse(self.batch.exists())
        self.assertFalse(list(self.batch.parent.glob(".partial-*")))
        self.assertEqual(old, {path: path.read_bytes() for path in old})

    def test_bad_pcm_never_published_even_when_wav_header_looks_correct(self):
        original = wave.Wave_write.writeframesraw

        def corrupt_payload(handle, data):
            original(handle, b"\x00" * len(data))

        with (
            patch.object(wave.Wave_write, "writeframesraw", corrupt_payload),
            self.assertRaisesRegex(ValueError, "切片内容"),
        ):
            self.publish()
        self.assertFalse(self.batch.exists())
        self.assertFalse(list(self.batch.parent.glob(".partial-*")))

    def test_check_master_content_length_and_location(self):
        raw = self.master.read_bytes()
        self.master.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        with self.assertRaisesRegex(ValueError, "母带内容"):
            self.publish()
        self.master.write_bytes(raw[:-4])
        self.assertTrue(self.plan()["conflicts"])
        self.master.unlink()
        self.assertTrue(self.plan()["conflicts"])
        self.project["master"]["path"] = "../越界.wav"
        self.assertTrue(self.plan()["conflicts"])
        self.assertFalse(self.batch.exists())


if __name__ == "__main__":
    unittest.main()
