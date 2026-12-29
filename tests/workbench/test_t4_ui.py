"""Exercise real OCR, A/B preview and independent feedback in a disposable browser project."""

import os
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

from dataset_workbench import denoise, subtitle_import
from dataset_workbench.server import ROOT, Handler, Workspace

DATA = ROOT / "tests"
SOURCE = DATA / "t4-ocr.mkv"


@unittest.skipUnless(
    os.environ.get("WORKBENCH_UI_TEST")
    and SOURCE.is_file()
    and subtitle_import.capability()["available"]
    and denoise.capability()["available"],
    "需要 T4 合成 MKV、模型、浏览器",
)
class BrowserT4(unittest.TestCase):
    def test_ocr_denoise_and_feedback(self):
        from playwright.sync_api import expect, sync_playwright

        with (
            tempfile.TemporaryDirectory(dir=DATA) as tmp,
            ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server,
            sync_playwright() as playwright,
        ):
            ws = Workspace(Path(tmp), Path(tmp))
            server.workspace = ws
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            browser = playwright.chromium.launch(
                channel=os.environ.get("WORKBENCH_BROWSER", "chrome"), headless=True, args=["--mute-audio"]
            )
            page = browser.new_page(viewport={"width": 1440, "height": 960})
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.set_default_timeout(10000)

            def idle():
                expect(page.locator("body")).to_have_attribute("aria-busy", "false", timeout=15000)

            def click(selector):
                idle()
                page.locator(selector).click()
                idle()

            def capture(name):
                if os.environ.get("WORKBENCH_SCREENSHOTS"):
                    page.screenshot(path=DATA / ("t4-" + name + ".png"), full_page=name == "review")

            try:
                page.goto(f"http://127.0.0.1:{server.server_port}")
                for mode in ("hard:0", "bitmap:2"):
                    bitmap = mode.startswith("bitmap")
                    click("#new")
                    page.set_input_files("#source", SOURCE)
                    expect(page.locator("#create")).to_be_enabled()
                    expect(page.locator("#denoise")).to_be_enabled()
                    expect(page.locator("#denoise")).not_to_be_checked()
                    page.select_option("#subtitleIndex", mode)
                    page.fill("#offset", "")
                    page.select_option("#subtitleIndex", "none")
                    expect(page.locator("#offset")).to_be_disabled()
                    self.assertTrue(page.locator("#importForm").evaluate("form=>form.checkValidity()"))
                    page.select_option("#subtitleIndex", mode)
                    page.fill("#offset", "0")
                    page.fill("#roiTop", "75")
                    if bitmap:
                        page.select_option("#ref", "same")
                        page.check("#denoise")
                        expect(page.locator("#intervalMs")).to_be_hidden()
                    else:
                        expect(page.locator("#ref")).to_have_value("ref")
                        capture("import")
                    click("#create")
                    expect(page.locator("#applyProcess")).to_be_visible(timeout=60000)
                    expect(page.locator("#previewRows")).to_contain_text("你好欢迎使用语音工作台")
                    expect(page.locator("#previewRows")).to_contain_text("Welcome to our English conversation class.")
                    if bitmap:
                        click("#playRaw")
                        original = page.locator("#comparison").get_attribute("src")
                        click("#playClean")
                        self.assertNotEqual(original, page.locator("#comparison").get_attribute("src"))
                        capture("preview")
                    else:
                        expect(page.locator("#compare")).to_be_hidden()
                    click("#applyProcess")
                    expect(page.locator("#editor")).to_be_visible()
                    expect(page.locator("#start")).to_have_value("6400")
                    expect(page.locator("#original")).to_contain_text("OCR")
                    expect(page.locator("#text")).to_have_value("你好欢迎使用语音工作台" if bitmap else "")
                    self.assertEqual(ws.current.view()["checks"]["denoise"], "done" if bitmap else "not_run")
                click("#home")
                click("#demo")
                click("#sortRisk")
                page.select_option("#riskFilter", "high")
                expect(page.locator("#rows .active")).to_have_count(0)
                click("#next")
                expect(page.locator("#rows .active")).to_have_count(1)
                expect(page.locator("#riskTitle")).to_contain_text("优先复核")
                page.select_option("#feedback", "clear")
                idle()
                page.select_option("#riskFilter", "fp")
                expect(page.locator("#rows tr[data-id]")).to_have_count(1)
                expect(page.locator("#next")).to_be_disabled()
                self.assertEqual(ws.current.view()["review_stats"]["matrix"]["fp"], 1)
                page.select_option("#riskFilter", "")
                click("#undo")
                expect(page.locator("#feedback")).to_have_value("")
                self.assertIsNone(ws.current.view()["review_stats"]["false_positive_rate"])
                click("#listen")
                expect(page.locator("#listen")).to_have_attribute("aria-pressed", "false")
                page.select_option("#feedback", "issue")
                idle()
                click("#exclude")
                click("#riskTitle")
                capture("review")
                click("#next")
                expect(page.locator("#number")).to_have_text("第 4 句")
                page.select_option("#feedback", "clear")
                idle()
                click("#prev")
                expect(page.locator("#number")).to_have_text("第 3 句")
                click("#statistics")
                expect(page.locator("#reviewStats")).to_contain_text("0.0%")
                expect(page.locator("#reviewStats")).to_contain_text("2 / 4 句")
                self.assertGreater(ws.current.view()["review_stats"]["active_ms"], 0)
                capture("statistics")
                page.set_viewport_size({"width": 390, "height": 844})
                capture("mobile")
                click("#details .close")
                self.assertEqual(errors, [])
            finally:
                browser.close()
                server.shutdown()
                thread.join()
                ws.close()
