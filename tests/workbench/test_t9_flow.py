"""T9 end-to-end CPU and browser test. Labels are for verification only."""

import csv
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

    def short(voice):
        clip = read(DATA / f"t3-{voice}-2.wav")
        white = np.random.default_rng(1304).standard_normal(len(clip))
        white *= np.linalg.norm(clip.astype(float)) / np.linalg.norm(white)
        noisy = pcm(clip + white * 10 ** (-10 / 20))
        changed = pcm(protocol["resample_poly"](noisy.astype(np.float32), 100, 94))
        start = (len(changed) - 16000) // 2
        return changed[start : start + 16000]

    target, other = short("zh"), short("kangkang")
    src, sub = root / "T9.wav", root / "测试标签.srt"
    with wave.open(str(src), "wb") as f:
        f.setparams((1, 2, 32000, 0, "NONE", ""))
        f.writeframes(np.concatenate((target, other)).tobytes())
    sub.write_text(
        "1\n00:00:00,000 --> 00:00:00,500\n目标慢速句\n\n2\n00:00:00,500 --> 00:00:01,000\n其他慢速句\n",
        encoding="utf8",
    )
    return src, sub, target


@unittest.skipUnless(os.environ.get("WORKBENCH_UI_TEST"), "需要本地 Chrome 与 Playwright")
class SlowFlow(unittest.TestCase):
    def test_compare_both_modes_filter_and_export(self):
        from playwright.sync_api import expect, sync_playwright

        keep = os.environ.get("WORKBENCH_KEEP_T9") == "1"
        if not speaker.capability()["available"] or not (DATA / "t3-zh-2.wav").exists():
            (self.fail if keep else self.skipTest)("需要 T3 语料和声纹权重")
        if keep:
            root = Path(tempfile.mkdtemp(dir=DATA, prefix="t9-flow-"))
        else:
            tmp = tempfile.TemporaryDirectory(dir=DATA)
            self.addCleanup(tmp.cleanup)
            root = Path(tmp.name)
        src, sub, target = generate(root)
        uploads = root / "uploads"
        uploads.mkdir()
        ws = Workspace(root, uploads)
        self.addCleanup(ws.close)
        initial = Project.create(ws.projects, src, subtitle=sub).view()
        errors = []
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server, sync_playwright() as pw:
            server.workspace = ws
            task = threading.Thread(target=server.serve_forever, daemon=True)
            task.start()
            browser = pw.chromium.launch(
                channel=os.environ.get("WORKBENCH_BROWSER", "chrome"), headless=True, args=["--mute-audio"]
            )
            try:
                page = browser.new_page(viewport={"width": 1440, "height": 1000})
                page.on("pageerror", lambda e: errors.append(str(e)))

                def click(selector):
                    page.click(selector)
                    page.wait_for_selector('body[aria-busy="false"]', state="attached")

                page.goto(f"http://127.0.0.1:{server.server_port}")
                click("#projects button")
                for enabled in (False, True):
                    before = ws.current.view()
                    click("#analyze")
                    click("#enroll")
                    slow = page.locator("#slowVoice")
                    self.assertEqual(slow.is_checked(), not enabled)
                    page.uncheck("#enhancedVoice")
                    expect(slow).to_be_disabled()
                    page.check("#enhancedVoice")
                    expect(slow).to_be_enabled()
                    slow.set_checked(enabled)
                    page.set_input_files("#references", [DATA / f"t3-zh-{i}.wav" for i in (0, 1)])
                    click("#runAnalysis")
                    expect(page.locator("#applyProcess")).to_be_visible(timeout=60000)
                    self.assertEqual(before, ws.current.view())
                    if enabled:
                        expect(page.locator("#processMessage")).to_contain_text("减速补偿后达标 1 句")
                        if os.environ.get("WORKBENCH_SCREENSHOTS"):
                            page.screenshot(path=root / "preview.png", full_page=True)
                    click("#applyProcess")
                    rows = ws.current.view()["segments"]
                    self.assertEqual([r["speaker_info"]["match"] for r in rows], [enabled, False])
                    self.assertTrue(all(r["review"] == "pending" for r in rows))
                page.select_option("#voiceFilter", "slow")
                expect(page.locator("#rows tr[data-id]")).to_have_count(1)
                click("#rows tr[data-id]")
                expect(page.locator("#assessmentSummary")).to_contain_text("减速补偿")
                click("#keep")
                self.assertFalse(errors)
            finally:
                browser.close()
                server.shutdown()
                task.join()
        self.assertFalse(ws.uploads)
        self.assertFalse(list(uploads.iterdir()))
        final = ws.current.view()
        self.assertEqual(final, ws.dispatch("open", {"project": initial["id"]}))
        args = {"project": initial["id"], "revision": final["revision"]}
        token = ws.dispatch("preview", args)["token"]
        batch = Path(ws.dispatch("export", {**args, "token": token})["path"])
        manifest = json.loads((batch / "manifest.json").read_bytes())
        self.assertEqual(manifest["count"], 1)
        with wave.open(str(batch / manifest["files"][0]["file"])) as f:
            self.assertEqual(f.readframes(f.getnframes()), target.tobytes())
        with (batch / "review.csv").open(encoding="utf-8-sig", newline="") as f:
            records = list(csv.DictReader(f))
        for row, record, item in zip(final["segments"], records, manifest["annotations"], strict=True):
            self.assertEqual(row["speaker_info"], json.loads(record["speaker_info"]))
            self.assertEqual(row["speaker_info"], item["speaker_info"])
        if keep:
            report = {"synthetic": True, "verified_frames": len(target), "results": [r["speaker_info"] for r in rows]}
            (root / "acceptance.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
            print(root.name)
