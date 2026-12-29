"""T6 live CPU model, HTTP browser workflow and sample-exact synthetic export."""

import csv
import io
import json
import os
import runpy
import tempfile
import threading
import unittest
import wave
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

from dataset_workbench import speaker
from dataset_workbench.project import Project
from dataset_workbench.server import ROOT, Handler, Workspace

DATA = ROOT / "tests"
REFERENCES = [DATA / f"t3-yaoyao-{i}.wav" for i in (0, 1)]


def stamp(frame):
    sec, ms = divmod(frame // 32, 1000)
    return f"00:00:{sec:02d},{ms:03d}"


def fixtures():
    # Six short samples, then one full-length utterance with known intermittent noise.
    source = runpy.run_path(str(Path(__file__).with_name("speaker_benchmark.py")))
    labels, audio, spans = source["trials"]((4, 5), source["TEST_SEED"], stress=True)
    clips = [audio[a:b] for (case, _), (a, b) in zip(labels, spans, strict=True) if case.startswith("combined_")]
    cases = runpy.run_path(str(Path(__file__).with_name("noise_benchmark.py")))["_cases"]
    mixed = next(x for kind, _, _, x in cases("zh", 3) if kind == "intermittent")
    burst = source["quantize"](mixed * 32768)
    clips.append(np.pad(burst, (0, -len(burst) % 32)))
    lines = []
    start = 0
    for i, clip in enumerate(clips, 1):
        end = start + len(clip)
        text = f"合成短句 {i}" if i <= 6 else "周期性白噪声校验"
        lines.append(f"{i}\n{stamp(start)} --> {stamp(end)}\n{text}\n\n")
        start = end
    samples = np.concatenate(clips).tobytes()
    wav = io.BytesIO()
    with wave.open(wav, "wb") as f:
        f.setparams((1, 2, 32000, 0, "NONE", "not compressed"))
        f.writeframes(samples)
    return wav.getvalue(), "".join(lines).encode(), samples


class ReviewControls(unittest.TestCase):
    @unittest.skipUnless((DATA / "t2-voice.wav").is_file(), "需要 T2 合成语音")
    def test_t4_controls_still_prioritize_only_known_issues(self):
        # Short speech tails with a steep spectral slope can resemble a burst.
        fixture = runpy.run_path(str(Path(__file__).with_name("review_benchmark.py")))["fixture"]
        with tempfile.TemporaryDirectory(dir=DATA) as tmp:
            folder = Path(tmp)
            wav, sub, truth = fixture(folder)
            project = Project.create(folder / "projects", wav, subtitle=sub)
            rows = project.data["segments"]
            self.assertEqual(len(rows), 24)
            for row, expected in zip(rows, truth, strict=True):
                self.assertEqual(row["risk"]["alert"], expected["issue"], expected["case"])
                if not expected["issue"]:
                    self.assertEqual(row["intermittent_info"]["intervals"], [])


@unittest.skipUnless(os.environ.get("WORKBENCH_UI_TEST"), "需要本地 Chrome 与 Playwright")
class SyntheticReview(unittest.TestCase):
    def test_short_speech_with_intermittent_noise(self):
        from playwright.sync_api import expect, sync_playwright

        keep = os.environ.get("WORKBENCH_KEEP_T6") == "1"
        if not speaker.capability()["available"] or not all(p.exists() for p in REFERENCES):
            (self.fail if keep else self.skipTest)("需要 T3 合成语音与本地 ERes2NetV2")
        try:
            wav, srt, pcm = fixtures()
        except FileNotFoundError:
            (self.fail if keep else self.skipTest)("请先生成 T3 合成语音")
        if keep:
            root = Path(tempfile.mkdtemp(dir=DATA, prefix="t6-flow-"))
        else:
            tmp = tempfile.TemporaryDirectory(dir=DATA, prefix="t6-flow-")
            self.addCleanup(tmp.cleanup)
            root = Path(tmp.name)
        temp = root / "uploads"
        temp.mkdir()
        ws = Workspace(root, temp)
        self.addCleanup(ws.close)

        def upload(name, content):
            return ws.upload(name, io.BytesIO(content), len(content))["token"]

        initial = ws.dispatch(
            "create",
            {
                "token": upload("合成校验.wav", wav),
                "audio_index": 0,
                "subtitle": upload("校验标签.srt", srt),
                "offset_ms": 0,
                "speaker": "合成样例",
                "language": "ZH",
                "reference_only": False,
            },
        )
        self.assertEqual(len(initial["segments"]), 7)
        self.assertEqual(initial["checks"]["intermittent"], "done")
        noise = initial["segments"][-1]["intermittent_info"]
        self.assertGreaterEqual(len(noise["intervals"]), 2)
        self.assertGreaterEqual(noise["intervals"][0][0], 144000)
        errors = []
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server, sync_playwright() as pw:
            server.workspace = ws
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            browser = pw.chromium.launch(
                channel=os.environ.get("WORKBENCH_BROWSER", "chrome"), headless=True, args=["--mute-audio"]
            )
            try:
                page = browser.new_page(viewport={"width": 1440, "height": 1000})
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.set_default_timeout(15000)

                def click(selector):
                    page.click(selector)
                    page.wait_for_selector('body[aria-busy="false"]', state="attached")

                def snap(name):
                    if os.environ.get("WORKBENCH_SCREENSHOTS"):
                        page.screenshot(path=root / (name + ".png"), full_page=True)

                page.goto(f"http://127.0.0.1:{server.server_port}")
                click("#projects button")
                page.select_option("#flag", "intermittent")
                page.locator("#rows tr[data-id]").filter(has_text="周期性白噪声校验").click()
                expect(page.locator("#noiseSpan option")).to_have_count(len(noise["intervals"]))
                page.select_option("#noiseSpan", "1")
                with page.expect_response("**/api/audio") as audio:
                    click("#playNoise")
                click("#stop")
                a, b = noise["intervals"][1]
                with wave.open(io.BytesIO(audio.value.body())) as f:
                    self.assertTrue(f.readframes(f.getnframes()) == pcm[2 * max(144000, a - 8000) : 2 * (b + 8000)])
                snap("noise")
                page.select_option("#flag", "")
                click("#analyze")
                click("#enroll")
                expect(page.locator("#robustVoice")).to_be_checked()
                # Keep testing the original two-rate consensus independently of T7.
                page.uncheck("#adaptiveVoice")
                page.set_input_files("#references", REFERENCES)
                click("#runAnalysis")
                expect(page.locator("#applyProcess")).to_be_visible(timeout=60000)
                expect(page.locator("#previewRows")).to_contain_text("复算后达标")
                self.assertEqual(ws.current.view(), initial)
                click("#applyProcess")
                page.select_option("#voiceFilter", "adjusted")
                expect(page.locator("#rows tr[data-id]")).to_have_count(1)
                click("#rows tr[data-id]")
                expect(page.locator("#assessmentSummary")).to_contain_text("复算后达标")
                click("#assessmentSummary summary")
                snap("speaker")
                rows = ws.current.view()["segments"]
                self.assertTrue(all(r["review"] == "pending" for r in rows))
                self.assertEqual(
                    [r["speaker_info"]["match"] for r in rows[:6]], [False, False, True, True, False, False]
                )
                info = rows[2]["speaker_info"]
                self.assertFalse(info["adaptive_enabled"])
                self.assertFalse(info["raw_match"])
                self.assertTrue(info["review_hint"])
                self.assertGreater(info["score"], info["threshold"] + 0.05)
                click("#keep")
                self.assertEqual(errors, [])
            finally:
                browser.close()
                server.shutdown()
                thread.join()
        self.assertFalse(ws.uploads)
        self.assertFalse(list(temp.iterdir()))
        before = ws.current.view()
        ws.close()
        ws = Workspace(root, temp)
        self.addCleanup(ws.close)
        view = ws.dispatch("open", {"project": initial["id"]})
        self.assertEqual(view, before)
        self.assertEqual(view["segments"][2]["review"], "keep")
        args = {"project": view["id"], "revision": view["revision"]}
        plan = ws.dispatch("preview", args)
        batch = Path(ws.dispatch("export", {**args, "token": plan["token"]})["path"])
        report = json.loads((batch / "manifest.json").read_bytes())
        self.assertEqual(report["count"], 1)
        self.assertEqual(report["annotations"][2]["speaker_info"], info)
        self.assertEqual(report["annotations"][-1]["intermittent_info"], noise)
        with (batch / "review.csv").open(encoding="utf-8-sig", newline="") as stream:
            records = list(csv.DictReader(stream))
        self.assertEqual(json.loads(records[2]["speaker_info"]), info)
        self.assertEqual(json.loads(records[-1]["intermittent_info"]), noise)
        with wave.open(str(batch / report["files"][0]["file"])) as clip:
            self.assertEqual(clip.getnframes(), 24000)
            self.assertTrue(clip.readframes(24000) == pcm[96000:144000])
        self.assertTrue(ws.current.samples.tobytes() == pcm)
        if keep:
            (root / "acceptance.json").write_text(
                json.dumps(
                    {
                        "fixture": "synthetic test labels only",
                        "enrollment": "T3 Yaoyao 0/1",
                        "speaker": info,
                        "noise": noise,
                        "verified_frames": 24000,
                        "annotations": len(records),
                        "export": batch.relative_to(root).as_posix(),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf8",
            )
