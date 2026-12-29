"""Exercise both T7 noise paths and adaptive speaker rechecking in the local UI."""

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


def generate(root):
    speech = runpy.run_path(str(Path(__file__).with_name("speaker_benchmark.py")))
    noise = runpy.run_path(str(Path(__file__).with_name("noise_benchmark.py")))
    labels, x, intervals = speech["trials"]((4, 5), speech["TEST_SEED"], stress=True)
    short = [x[a:b] for (case, _), (a, b) in zip(labels, intervals, strict=True) if case.startswith("combined_")]
    air = next(y for kind, _, _, y in noise["_cases"]("zh", 0) if kind == "breath_proxy")
    t = np.arange(96000) / 32000
    white = np.random.default_rng(1203).normal(size=len(t))
    narrow = noise["_band"](white, 900, 1500)
    gate = ((t > 0.7) & (t < 1)) | ((t > 2.1) & (t < 2.4))
    burst = noise["_mix"](np.sin(2 * np.pi * 190 * t), narrow * gate, 15)
    clips = [short[2], short[5], speech["quantize"](burst * 32768), speech["quantize"](air * 32768)]
    text = ["目标短句", "非目标短句", "窄带干扰", "气声模拟"]

    def stamp(frame):
        sec, ms = divmod(frame // 32, 1000)
        return f"00:00:{sec:02d},{ms:03d}"

    cues = []
    pos = 0
    for index, (label, clip) in enumerate(zip(text, clips, strict=True), 1):
        end = pos + len(clip)
        cues.append(f"{index}\n{stamp(pos)} --> {stamp(end)}\n{label}\n\n")
        pos = end
    src, sub = root / "T7合成.wav", root / "测试标签.srt"
    sub.write_text("".join(cues), encoding="utf8")
    with wave.open(str(src), "wb") as f:
        f.setparams((1, 2, 32000, 0, "NONE", ""))
        f.writeframes(np.concatenate(clips).tobytes())
    return src, sub


@unittest.skipUnless(os.environ.get("WORKBENCH_UI_TEST"), "需要本地 Chrome 与 Playwright")
class AdaptiveFlow(unittest.TestCase):
    def test_t7_preview_relisten_apply_reopen_and_export(self):
        from playwright.sync_api import expect, sync_playwright

        keep = os.environ.get("WORKBENCH_KEEP_T7") == "1"
        if not speaker.capability()["available"] or not (DATA / "t3-zh-0.wav").exists():
            (self.fail if keep else self.skipTest)("需要本地 ERes2NetV2 和 T3 合成语料")
        if keep:
            root = Path(tempfile.mkdtemp(dir=DATA, prefix="t7-flow-"))
        else:
            tmp = tempfile.TemporaryDirectory(dir=DATA)
            self.addCleanup(tmp.cleanup)
            root = Path(tmp.name)
        src, sub = generate(root)
        temp = root / "uploads"
        temp.mkdir()
        ws = Workspace(root, temp)
        self.addCleanup(ws.close)
        project = Project.create(ws.projects, src, subtitle=sub)
        initial = project.view()
        rows = initial["segments"]
        hit = rows[2]["intermittent_info"]
        self.assertEqual(len(hit["sources"]["narrowband"]["intervals"]), 2)
        self.assertTrue(rows[2]["risk"]["alert"])
        self.assertFalse(rows[3]["risk"]["alert"])
        self.assertIn("breath_like", rows[3]["intermittent_info"])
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

                def click(sel):
                    page.click(sel)
                    page.wait_for_selector('body[aria-busy="false"]', state="attached")

                def snap(name):
                    if os.environ.get("WORKBENCH_SCREENSHOTS"):
                        page.screenshot(path=root / (name + ".png"), full_page=True)

                page.goto(f"http://127.0.0.1:{server.server_port}")
                click("#projects button")
                page.select_option("#flag", "narrowband")
                page.locator("#rows tr[data-id]").filter(has_text="窄带干扰").click()
                expect(page.locator("#noiseTitle")).to_contain_text("900–1500")
                page.select_option("#noiseSpan", "1")
                with page.expect_response("**/api/audio") as response:
                    click("#playNoise")
                click("#stop")
                a, b = hit["intervals"][1]
                with wave.open(io.BytesIO(response.value.body())) as f:
                    self.assertTrue(f.readframes(f.getnframes()) == project.samples[a - 8000 : b + 8000].tobytes())
                snap("narrow")
                page.select_option("#flag", "breath_like")
                page.locator("#rows tr[data-id]").filter(has_text="气声模拟").click()
                expect(page.locator("#issues")).to_contain_text("不计入")
                expect(page.locator("#noiseReview")).to_be_hidden()
                page.select_option("#flag", "")
                click("#analyze")
                click("#enroll")
                expect(page.locator("#adaptiveVoice")).to_be_checked()
                page.uncheck("#robustVoice")
                expect(page.locator("#adaptiveVoice")).to_be_disabled()
                page.check("#robustVoice")
                expect(page.locator("#adaptiveVoice")).to_be_enabled()
                # Exercise the T7 mode separately from the T8 stability check.
                page.uncheck("#enhancedVoice")
                page.set_input_files("#references", [DATA / f"t3-yaoyao-{i}.wav" for i in (0, 1)])
                click("#runAnalysis")
                expect(page.locator("#applyProcess")).to_be_visible(timeout=60000)
                expect(page.locator("#previewRows")).to_contain_text("自适应复算")
                self.assertEqual(ws.current.view(), initial)
                click("#applyProcess")
                page.select_option("#voiceFilter", "adjusted")
                click("#rows tr[data-id]")
                click("#assessmentSummary summary")
                expect(page.locator("#assessmentSummary")).to_contain_text("次额外推理")
                snap("adaptive")
                updated = ws.current.view()["segments"]
                self.assertTrue(all(r["review"] == "pending" for r in updated))
                self.assertEqual(updated[0]["speaker_info"]["robust_status"], "adjusted")
                self.assertFalse(updated[0]["speaker_info"]["enhanced_enabled"])
                self.assertEqual(updated[1]["speaker_info"]["robust_attempts"], 0)
                self.assertFalse(updated[1]["speaker_info"]["match"])
                click("#keep")
                self.assertFalse(errors)
            finally:
                browser.close()
                server.shutdown()
                thread.join()
        self.assertFalse(ws.uploads)
        self.assertFalse(list(temp.iterdir()))
        before = ws.current.view()
        view = ws.dispatch("open", {"project": initial["id"]})
        self.assertEqual(view, before)
        args = {"project": view["id"], "revision": view["revision"]}
        token = ws.dispatch("preview", args)["token"]
        batch = Path(ws.dispatch("export", {**args, "token": token})["path"])
        manifest = json.loads((batch / "manifest.json").read_bytes())
        self.assertEqual(manifest["count"], 1)
        with (batch / "review.csv").open(encoding="utf-8-sig", newline="") as stream:
            records = list(csv.DictReader(stream))
        for row, record, annotation in zip(view["segments"], records, manifest["annotations"], strict=True):
            for key in ("speaker_info", "intermittent_info"):
                self.assertEqual(row[key], annotation[key])
                self.assertEqual(row[key], json.loads(record[key]))
        with wave.open(str(batch / manifest["files"][0]["file"])) as f:
            self.assertEqual(f.getnframes(), 24000)
            self.assertTrue(f.readframes(24000) == project.samples[:24000].tobytes())
        if keep:
            report = {
                "synthetic": True,
                "verified_frames": 24000,
                "annotations": len(records),
                "label_only": True,
                "noise": hit,
                "breath": rows[3]["intermittent_info"]["breath_like"],
                "target": updated[0]["speaker_info"],
                "non_target": updated[1]["speaker_info"],
            }
            (root / "acceptance.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
