"""Local integration covering real preview, cancellation and protected edits in Chrome."""

import os
import tempfile
import threading
import unittest
import wave
from http.server import ThreadingHTTPServer
from pathlib import Path

from dataset_workbench import asr, cleaning
from dataset_workbench.server import ROOT, Handler, Workspace

VOICE = ROOT / "tests" / "t2-voice.wav"


@unittest.skipUnless(
    os.environ.get("WORKBENCH_UI_TEST")
    and VOICE.is_file()
    and asr.availability()["available"]
    and cleaning.availability()["separation"]["available"],
    "需本地模型、合成语音和浏览器",
)
class BrowserT2(unittest.TestCase):
    def test_preview_asr_retry_and_alignment(self):
        from playwright.sync_api import expect, sync_playwright

        tests = ROOT / "tests"
        with (
            tempfile.TemporaryDirectory(dir=tests) as tmp,
            ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server,
            sync_playwright() as playwright,
        ):
            d = Path(tmp)
            ws = Workspace(d, d)
            server.workspace = ws
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            browser = playwright.chromium.launch(channel=os.environ.get("WORKBENCH_BROWSER", "chrome"), headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 960})
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("dialog", lambda d: d.accept())
            page.set_default_timeout(9000)

            def click(selector):
                expect(page.locator("body")).to_have_attribute("aria-busy", "false")
                page.locator(selector).click()
                expect(page.locator("body")).to_have_attribute("aria-busy", "false")

            def capture(name):
                if os.environ.get("WORKBENCH_SCREENSHOTS"):
                    page.screenshot(path=tests / ("t2-" + name + ".png"), full_page=True)

            def ready():
                expect(page.locator("#applyProcess")).to_be_visible(timeout=90000)

            try:
                page.goto(f"http://127.0.0.1:{server.server_port}")
                click("#new")
                page.set_input_files("#source", VOICE)
                expect(page.locator("#create")).to_be_enabled()
                page.check("#separation")
                page.check("#dereverb")
                capture("import")
                click("#create")
                click("#cancelProcess")
                expect(page.locator("#processing")).not_to_be_visible(timeout=30000)
                self.assertEqual(ws.dispatch("list", {}), [])
                click("#create")
                ready()
                capture("compare")
                click("#playRaw")
                expect(page.locator("#comparison")).to_have_js_property("paused", False)
                click("#playClean")
                expect(page.locator("#comparison")).to_have_js_property("paused", False)
                click("#applyProcess")
                self.assertEqual(ws.current.data["master"]["frames"], 290405)
                self.assertEqual(ws.current.data["checks"]["dereverb"], "done")
                click("#draft")
                expect(page.locator("#recognize")).to_be_checked()
                click("#generate")
                ready()
                capture("draft")
                self.assertEqual(len(ws.current.data["segments"]), 1)
                click("#applyProcess")
                self.assertEqual(
                    "".join(r["text"] for r in ws.current.data["segments"]),
                    "你好欢迎使用语音工作台今天天气很好我们一起去公园散步",
                )
                page.fill("#text", "人工修订")
                click("#save")
                click("#keep")
                click("#retry")
                ready()
                expect(page.locator("#processMessage")).to_contain_text("保留现有校订文")
                click("#applyProcess")
                expect(page.locator("#text")).to_have_value("人工修订")
                expect(page.locator("#keep")).to_have_class("active")
                capture("edited")
                click("#adopt")
                expect(page.locator("#pending")).to_have_class("active")
                click("#undo")
                expect(page.locator("#text")).to_have_value("人工修订")
                click("#recent")
                click("#new")
                sub = d / "翻译.srt"
                sub.write_text("1\n00:00:00,400 --> 00:00:00,990\n参考文字\n", encoding="utf-8")
                page.set_input_files("#source", VOICE)
                expect(page.locator("#create")).to_be_enabled()
                page.select_option("#subtitleIndex", "file")
                page.set_input_files("#subtitle", sub)
                click("#create")
                click("#align")
                page.fill("#shift", "50")
                click("#generate")
                ready()
                capture("align")
                click("#applyProcess")
                expect(page.locator("#text")).to_have_value("")
                self.assertNotEqual(page.input_value("#start"), "12800")
                click("#restore")
                expect(page.locator("#start")).to_have_value("12800")
                self.assertEqual(errors, [])
                with wave.open(str(VOICE), "rb") as source:
                    self.assertEqual(source.getnframes(), 290405)
            except Exception:
                print(errors, page.locator("#toast").text_content(), page.locator("#processMessage").text_content())
                capture("error")
                raise
            finally:
                browser.close()
                server.shutdown()
                thread.join()
                ws.close()
