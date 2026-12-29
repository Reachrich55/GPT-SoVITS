"""CPU acceptance through Workspace, using only the T2–T4 synthetic fixtures.

Set WORKBENCH_KEEP_T5=1 to retain the two projects, batches and acceptance.json
in a fresh .workbench-data/tests/t5-flow-* directory. Normal tests clean up.
"""

import csv
import hashlib
import io
import json
import os
import tempfile
import time
import unittest
import wave
from pathlib import Path

from dataset_workbench import asr, multilingual
from dataset_workbench.server import ROOT, Workspace

DATA = ROOT / "tests"
VIDEO = DATA / "t4-ocr.mkv"
VOICE = DATA / "t2-voice.wav"
ENGLISH = DATA / "t3-en-1.wav"
REFERENCES = [DATA / f"t3-zh-{n}.wav" for n in (0, 1)]
LINES = ["你好欢迎使用语音工作台", "Welcome to our English conversation class."]


def pcm(blob):
    with wave.open(io.BytesIO(blob), "rb") as stream:
        if stream.getparams()[:3] != (1, 2, 32000):
            raise AssertionError("需要 32 kHz 单声道 PCM16")
        return stream.readframes(stream.getnframes())


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


class SyntheticFlow(unittest.TestCase):
    def setUp(self):
        self.keep = os.environ.get("WORKBENCH_KEEP_T5") == "1"
        DATA.mkdir(parents=True, exist_ok=True)
        if self.keep:
            self.root = Path(tempfile.mkdtemp(dir=DATA, prefix="t5-flow-"))
        else:
            tmp = tempfile.TemporaryDirectory(dir=DATA, prefix="t5-flow-")
            self.addCleanup(tmp.cleanup)
            self.root = Path(tmp.name)
        self.temp = self.root / "uploads"
        self.temp.mkdir()
        self.restart()
        caps = self.ws.dispatch("capabilities", {})
        engines = ("asr", "multilingual", "forced", "speaker", "overlap", "ocr", "denoise")
        self.inputs = [VIDEO, VOICE, *REFERENCES, ENGLISH]
        missing = [p.name for p in self.inputs if not p.is_file()]
        missing += [f"{k} {caps[k]['reason']}" for k in engines if not caps[k]["available"]]
        if missing:
            (self.fail if self.keep else self.skipTest)("缺少 T5 合成验收条件：" + "、".join(missing))
        self.timings = {}
        self.view = None

    def restart(self):
        if hasattr(self, "ws"):
            self.ws.close()
        self.ws = Workspace(self.root, self.temp)
        self.addCleanup(self.ws.close)

    def ref(self):
        return {"project": self.view["id"], "revision": self.view["revision"]}

    @property
    def rows(self):
        return self.view["segments"]

    def upload(self, source):
        with source.open("rb") as stream:
            return self.ws.upload(source.name, stream, source.stat().st_size)

    def edit(self, n, action, **changes):
        args = {**self.ref(), "id": self.rows[n]["id"], "action": action, **changes}
        self.view = self.ws.dispatch("edit", args)["project"]

    def apply(self, kind, **args):
        if kind == "speaker":
            voices = [p.read_bytes() for p in REFERENCES]
            body = b"".join(voices)
            fields = {**self.ref(), "threshold": 0.55, "lengths": list(map(len, voices))}
            handle = self.ws.enroll(io.BytesIO(body), len(body), fields)
        else:
            project = {} if kind == "clean" else self.ref()
            handle = self.ws.dispatch("process", {"kind": kind, **project, **args})
        self.ws.job.thread.join(120)
        status = self.ws.dispatch("process_status", handle)
        self.assertEqual(status["state"], "ready", (kind, status["message"], status["error"]))
        self.timings[kind] = status["elapsed_ms"]
        result = status["result"]
        self.assertTrue(result["count"], (kind, [r.get("reason") for r in result.get("rows", [])]))
        if kind == "clean":
            self.assertFalse(self.ws.dispatch("list", {}))
            raw, cleaned = [
                pcm(self.ws.dispatch("process_audio", {**handle, "which": channel, "start": 0}))
                for channel in ("original", "clean")
            ]
            self.assertEqual(len(raw), 211200 * 2)
            self.assertEqual(len(raw), len(cleaned))
            self.assertNotEqual(raw, cleaned)
            # make_ocr can synthesize noise when the TTS sources are absent.
            # Require the actual bilingual speech before judging the CPU models.
            chinese = pcm(VOICE.read_bytes())[16000 * 2 : 107342 * 2]
            english = pcm(ENGLISH.read_bytes())[: 83200 * 2]
            for start, segment in ((6400, chinese), (115200, english)):
                self.assertTrue(raw[start * 2 : start * 2 + len(segment)] == segment, "请用 T2、T3 合成语音生成 MKV")
        self.view = self.ws.dispatch("process_apply", handle)["project"]
        if kind == "clean":
            self.assertEqual(cleaned, self.master())
        self.assertFalse(self.ws.uploads)
        self.assertFalse(list(self.temp.iterdir()))

    def master(self):
        metadata = self.view["master"]
        content = (Path(self.view["directory"]) / metadata["path"]).read_bytes()
        self.assertEqual(digest(content), metadata["sha256"])
        samples = pcm(content)
        self.assertEqual(len(samples), metadata["frames"] * 2)
        return samples

    def reopen_export(self):
        before = self.view
        self.restart()
        self.view = self.ws.dispatch("open", {"project": before["id"]})
        self.assertEqual(before, self.view)
        master = self.master()
        plan = self.ws.dispatch("preview", self.ref())
        self.assertFalse(plan["conflicts"])
        args = {**self.ref(), "token": plan["token"]}
        published = self.ws.dispatch("export", args)
        with self.assertRaises(ValueError):
            self.ws.dispatch("export", args)
        batch = Path(published["path"])
        manifest = json.loads((batch / "manifest.json").read_bytes())
        for key in ("checks", "source", "master", "review_stats"):
            self.assertEqual(manifest[key], self.view[key])
        for key in ("files", "skipped", "count", "frames"):
            self.assertEqual(manifest[key], plan[key])
        with (batch / "review.csv").open(encoding="utf-8-sig", newline="") as stream:
            report = list(csv.DictReader(stream))
        for row, record, annotation in zip(self.rows, report, manifest["annotations"], strict=True):
            self.assertEqual((record["id"], record["review"]), (row["id"], row["review"]))
            if row.get("ocr_confidence") is not None:
                cue = manifest["ocr_events"][row["source_ids"][0]]
                self.assertEqual(cue["original_ms"], row["original_ms"])
                self.assertEqual(cue["text"], row["subtitle"])
                self.assertEqual(cue["confidence"], float(record["ocr_confidence"]))
            self.assertEqual(int(record["risk_score"]), row["risk"]["score"])
            self.assertEqual(json.loads(record["feedback"]), row.get("feedback"))
            self.assertEqual(bool(record["file"]), row["review"] == "keep")
            self.assertEqual(bool(record["reason"]), row["review"] != "keep")
            for key in (
                "id",
                "ocr_confidence",
                "asr_info",
                "forced_info",
                "speaker_info",
                "overlap_info",
                "risk",
                "feedback",
            ):
                self.assertEqual(annotation[key], row.get(key))
        lines = (batch / "train.list").read_text(encoding="utf-8").splitlines()
        kept = [s for s in self.rows if s["review"] == "keep"]
        self.assertEqual(len(list(batch.glob("*.wav"))), len(kept))
        checked = []
        for row, item, line in zip(kept, manifest["files"], lines, strict=True):
            self.assertEqual(line.split("|"), [item["file"], row["speaker"], row["language"], row["text"]])
            a, b = row["start"], row["end"]
            self.assertEqual((item["id"], item["frames"]), (row["id"], b - a))
            samples = pcm((batch / item["file"]).read_bytes())
            self.assertTrue(samples == master[2 * a : 2 * b], "导出切片与母带逐帧比较失败")
            self.assertEqual(samples, pcm(self.ws.dispatch("audio", {**self.ref(), "start": a, "end": b})))
            checked.append({"start": a, "end": b, "frames": b - a, "pcm_sha256": digest(samples)})
        self.assertEqual(sum(s["frames"] for s in checked), manifest["frames"])
        return {
            "batch": batch.relative_to(self.root).as_posix(),
            "verified_clips": checked,
            "review_stats": manifest["review_stats"],
            "checks": manifest["checks"],
            "revision": self.view["revision"],
        }

    def bilingual(self):
        upload = self.upload(VIDEO)
        probe = self.ws.dispatch("probe", upload)
        self.assertEqual(float(probe["audio"][0]["start_time"]), 0.4)
        self.apply(
            "clean",
            **upload,
            audio_index=1,
            speaker="目标",
            language="ZH",
            reference_only=False,
            ocr={"kind": "hard", "index": 0, "region": [0, 75, 100, 100], "interval_ms": 200},
            offset_ms=25,
            separation=False,
            dereverb=False,
            denoise=True,
        )
        self.assertEqual([s["text"] for s in self.rows], LINES)
        self.assertEqual([s["original_samples"] for s in self.rows], [[7200, 103200], [116000, 199200]])
        self.apply("align", offset_ms=-25, threshold_db=-42, window_ms=0)
        self.assertEqual([(s["start"], s["end"]) for s in self.rows], [(6400, 102400), (115200, 198400)])
        self.edit(1, "edit", fields={"speaker": "英文", "language": "EN"})
        self.apply("transcribe", engine="sensevoice")
        self.assertEqual([s["text"] for s in self.rows], LINES)
        self.assertEqual([s["asr_info"]["language"] for s in self.rows], ["ZH", "EN"])
        self.assertTrue(all(s["asr"] and s["asr_info"]["model"] == multilingual.MODEL for s in self.rows))
        self.apply("forced", original_language=True, trim=False)
        self.apply("speaker")
        self.apply("overlap")
        for key in ("ocr", "denoise", "alignment", "asr", "forced", "speaker", "overlap"):
            self.assertEqual(self.view["checks"][key], "done", key)
        self.assertEqual([s["speaker_info"]["match"] for s in self.rows], [True, False])
        evidence = []
        for i, s in enumerate(self.rows):
            self.assertIsInstance(s["speaker_info"]["review_hint"], bool)
            self.assertEqual(s["speaker_info"]["review_hint"], bool(s["speaker_info"]["warning_codes"]))
            anchors = [a["sample"] for a in s["forced_info"]["anchors"]]
            self.assertTrue(anchors and s["start"] <= anchors[0] <= anchors[-1] < s["end"])
            self.assertEqual(anchors, sorted(set(anchors)))
            self.assertEqual(s["overlap_info"]["duration_samples"], 0)
            self.assertEqual(s["review"], "pending")
            evidence.append(
                {
                    "ocr": s["subtitle"],
                    "confidence": s["ocr_confidence"],
                    "asr": s["asr"],
                    "anchors": len(anchors),
                    "speaker_score": s["speaker_info"]["score"],
                    "speaker_warnings": s["speaker_info"]["warning_codes"],
                    "overlap_samples": s["overlap_info"]["duration_samples"],
                    "risk": s["risk"]["score"],
                }
            )
            self.edit(i, "review", review="exclude" if i else "keep", label="issue" if i else "clear")
        self.assertEqual(self.view["review_stats"]["labels"], 2)
        previous = self.rows
        token = self.ws.dispatch("preview", self.ref())["token"]
        self.edit(0, "split", at=54400, position=5)
        self.assertFalse(any(s.get("feedback") or s.get("forced_info") for s in self.rows[:2]))
        self.edit(0, "undo")
        self.assertEqual(previous, self.rows)
        with self.assertRaises(ValueError):
            self.ws.dispatch("export", {**self.ref(), "token": token})
        return {
            "evidence": evidence,
            "ocr_seconds": self.view["source"]["ocr"]["seconds"],
            "denoise_seconds": self.view["source"]["cleaning"]["denoise"]["seconds"],
            **self.reopen_export(),
        }

    def no_subtitles(self):
        self.view = self.ws.dispatch(
            "create",
            {
                **self.upload(VOICE),
                "language": "ZH",
                "speaker": "旁白",
                "audio_index": 0,
                "offset_ms": 0,
                "reference_only": False,
            },
        )
        self.assertTrue(self.view["can_draft"])
        # The first phrase includes a 520 ms pause after the greeting. Inter-phrase gaps exceed 800 ms.
        self.apply("draft", threshold_db=-42, min_silence_ms=600, max_seconds=15, recognize=True)
        self.assertEqual(len(self.rows), 3)
        self.assertTrue(all(s["text"] and s["asr_info"]["status"] == "done" for s in self.rows))
        corrected = "你好，欢迎使用语音工作台。"
        self.edit(0, "edit", fields={"text": corrected})
        self.apply("retry", id=self.rows[0]["id"])
        self.assertEqual(self.rows[0]["text"], corrected)
        self.assertTrue(all(s["asr_info"]["model"] == asr.MODEL for s in self.rows))
        self.edit(0, "review", review="keep")
        self.edit(1, "review", review="keep")
        self.assertEqual(self.rows[2]["review"], "pending")
        self.assertEqual(self.view["checks"]["ocr"], "not_run")
        return {"asr": [s["asr"] for s in self.rows], **self.reopen_export()}

    def test_two_projects(self):
        start = time.perf_counter()
        sources = {p.name: digest(p.read_bytes()) for p in self.inputs}
        results = {"bilingual": self.bilingual(), "no_subtitles": self.no_subtitles()}
        self.assertEqual(len(self.ws.dispatch("list", {})), 2)
        self.assertEqual(sources, {p.name: digest(p.read_bytes()) for p in self.inputs})
        if self.keep:
            results.update(
                synthetic=True,
                device="cpu",
                seconds=round(time.perf_counter() - start, 3),
                jobs_ms=self.timings,
                source_sha256=sources,
            )
            report = self.root / "acceptance.json"
            report.write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            print(report)
