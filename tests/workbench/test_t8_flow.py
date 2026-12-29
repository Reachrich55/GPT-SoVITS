"""Browser acceptance of both decision changes, using synthetic T3 speech only."""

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
    protocol = runpy.run_path(str(Path(__file__).with_name("t6_challenge.py")))
    read, pcm = protocol["read"], protocol["pcm"]
    dry = read(DATA / "t3-yaoyao-3.wav")
    white = np.random.default_rng(842).standard_normal(len(dry))
    white *= np.linalg.norm(dry.astype(float)) / np.linalg.norm(white)
    noisy = pcm(dry + white * 10 ** (-9 / 20))
    changed = pcm(protocol["resample_poly"](noisy.astype(np.float32), 100, 94))
    start = (len(changed) - 16000) // 2
    target = changed[start : start + 16000]
    other = read(DATA / "t3-zh-4.wav")
    start = (len(other) - 24000) // 2
    non_target = other[start : start + 24000]
    source, sub = root / "T8.wav", root / "标签.srt"
    with wave.open(str(source), "wb") as out:
        out.setparams((1, 2, 32000, 0, "NONE", ""))
        out.writeframes(np.concatenate([target, non_target]).tobytes())
    sub.write_text(
        "1\n00:00:00,000 --> 00:00:00,500\n目标极短句\n\n2\n00:00:00,500 --> 00:00:01,250\n非目标临界句\n",
        encoding="utf8",
    )
    return source, sub


@unittest.skipUnless(os.environ.get("WORKBENCH_UI_TEST"), "需要本地 Chrome 与 Playwright")
class EnhancedFlow(unittest.TestCase):
    def test_preview_two_directions_preserve_review(self):
        from playwright.sync_api import expect, sync_playwright

        keep = os.environ.get("WORKBENCH_KEEP_T8") == "1"
        if not speaker.capability()["available"] or not (DATA / "t3-zh-4.wav").exists():
            (self.fail if keep else self.skipTest)("需要 T3 合成录音和声纹权重")
        if keep:
            root = Path(tempfile.mkdtemp(dir=DATA, prefix="t8-flow-"))
        else:
            temp = tempfile.TemporaryDirectory(dir=DATA)
            self.addCleanup(temp.cleanup)
            root = Path(temp.name)
        audio, sub = generate(root)
        uploads = root / "uploads"
        uploads.mkdir()
        ws = Workspace(root, uploads)
        self.addCleanup(ws.close)
        project = Project.create(ws.projects, audio, subtitle=sub)
        initial = project.view()
        project.edit(
            {
                "revision": initial["revision"],
                "action": "review",
                "id": initial["segments"][1]["id"],
                "review": "exclude",
            }
        )
        before = project.view()
        errors = []
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server, sync_playwright() as p:
            server.workspace = ws
            task = threading.Thread(target=server.serve_forever, daemon=True)
            task.start()
            browser = p.chromium.launch(
                channel=os.environ.get("WORKBENCH_BROWSER", "chrome"), headless=True, args=["--mute-audio"]
            )
            try:
                page = browser.new_page(viewport={"width": 1440, "height": 1000})
                page.on("pageerror", lambda err: errors.append(str(err)))

                def click(selector):
                    page.click(selector)
                    page.wait_for_selector('body[aria-busy="false"]', state="attached")

                page.goto(f"http://127.0.0.1:{server.server_port}")
                click("#projects button")
                click("#analyze")
                click("#enroll")
                enhanced = page.locator("#enhancedVoice")
                expect(enhanced).to_be_checked()
                page.uncheck("#adaptiveVoice")
                expect(enhanced).to_be_disabled()
                page.check("#adaptiveVoice")
                expect(enhanced).to_be_enabled()
                page.uncheck("#slowVoice")
                page.set_input_files("#references", [DATA / f"t3-yaoyao-{i}.wav" for i in (0, 1)])
                click("#runAnalysis")
                expect(page.locator("#applyProcess")).to_be_visible(timeout=60000)
                for label in ("复算后达标", "临界复核未通过", "噪声与临界复核"):
                    expect(page.locator("#previewRows")).to_contain_text(label)
                self.assertEqual(ws.current.view(), before)
                if os.environ.get("WORKBENCH_SCREENSHOTS"):
                    page.screenshot(path=root / "preview.png", full_page=True)
                click("#applyProcess")
                for key, text in (("adjusted", "目标极短句"), ("guarded", "非目标临界句")):
                    page.select_option("#voiceFilter", key)
                    row = page.locator("#rows tr[data-id]")
                    expect(row).to_have_count(1)
                    expect(row).to_contain_text(text)
                    click("#rows tr[data-id]")
                expect(page.locator("#assessmentSummary")).to_contain_text("临界复核未通过")
                self.assertFalse(errors)
            finally:
                browser.close()
                server.shutdown()
                task.join()
        self.assertFalse(ws.uploads)
        self.assertFalse(list(uploads.iterdir()))
        view = ws.current.view()
        self.assertEqual(view, ws.dispatch("open", {"project": view["id"]}))
        rows = view["segments"]
        self.assertEqual([s["review"] for s in rows], ["pending", "exclude"])
        self.assertEqual([s["speaker_info"]["match"] for s in rows], [True, False])
        self.assertFalse(any(s["speaker_info"]["slow_enabled"] for s in rows))
        self.assertEqual([s["speaker_info"]["raw_match"] for s in rows], [False, True])
        self.assertTrue(all(s["speaker_info"]["review_hint"] for s in rows))
        if keep:
            report = {"synthetic": True, "results": [s["speaker_info"] for s in rows], "preserved_review": True}
            (root / "acceptance.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
            print(root.name)
