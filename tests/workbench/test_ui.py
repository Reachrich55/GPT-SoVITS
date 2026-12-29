"""Opt-in UI acceptance with an isolated local server, real Chrome and synthetic data."""

import json
import os
import tempfile
import threading
import unittest
import wave
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

from dataset_workbench.server import ROOT, Handler, Workspace


@unittest.skipUnless(os.environ.get("WORKBENCH_UI_TEST"), "Set WORKBENCH_UI_TEST=1 to exercise Chrome")
class BrowserTest(unittest.TestCase):
    def test_import_edit_reopen_publish(self):
        from playwright.sync_api import expect, sync_playwright

        tests = ROOT / "tests"
        tests.mkdir(parents=True, exist_ok=True)
        with (
            tempfile.TemporaryDirectory(dir=tests) as temp,
            ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server,
            sync_playwright() as playwright,
        ):
            root = Path(temp)
            source = root / "五秒试音.wav"
            pcm = np.random.default_rng(0).integers(-12000, 12000, 160000, dtype="<i2").tobytes()
            with wave.open(str(source), "wb") as wav:
                wav.setparams((1, 2, 32000, 0, "NONE", "not compressed"))
                wav.writeframes(pcm)
            subtitle = root / "五秒试音.srt"
            subtitle.write_text("1\n00:00:00,860 --> 00:00:04,800\n合成字幕。\n", encoding="utf-8")
            server.workspace = Workspace(root, root)
            server_thread = threading.Thread(target=server.serve_forever, daemon=True)
            server_thread.start()
            browser = playwright.chromium.launch(channel=os.environ.get("WORKBENCH_BROWSER", "chrome"), headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 950})
            page.set_default_timeout(6000)
            page.on("dialog", lambda d: d.accept())
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))

            def ready():
                expect(page.locator("body")).to_have_attribute("aria-busy", "false")

            def click(selector):
                ready()
                page.locator(selector).click()
                ready()

            def capture(name):
                if os.environ.get("WORKBENCH_SCREENSHOTS"):
                    page.screenshot(path=tests / (name + ".png"), full_page=True)

            try:
                page.goto(f"http://127.0.0.1:{server.server_port}")
                ready()
                capture("library")
                click("#demo")
                expect(page.locator("#rows tr")).to_have_count(4)
                capture("editor")
                page.select_option("#flag", "silence")
                expect(page.locator("#rows tr")).to_have_count(1)
                click("#rows tr")
                expect(page.locator("#issues")).to_contain_text("全段静音")
                click("#exclude")
                click("#recent")
                click("#new")
                page.set_input_files("#source", source)
                expect(page.locator("#audition")).to_be_enabled()
                click("#audition")
                expect(page.locator("#player")).to_be_visible()
                page.select_option("#subtitleIndex", "file")
                page.set_input_files("#subtitle", subtitle)
                page.select_option("#ref", "same")
                click("#create")
                expect(page.locator("#text")).to_have_value("合成字幕。")
                expect(page.locator("#start")).to_have_value("27520")
                expect(page.locator("#end")).to_have_value("153600")
                click("#listen")
                expect(page.locator("#listen")).to_have_attribute("aria-pressed", "true")
                click("#stop")
                click("#context")
                expect(page.locator("#listen")).to_have_attribute("aria-pressed", "true")
                click("#stop")
                click("#plus")
                click("#all")
                box = page.locator("#wave").bounding_box()
                x, y = box["x"], box["y"] + box["height"] * 0.5
                page.mouse.move(x + box["width"] * 0.172, y)
                page.mouse.down()
                page.mouse.move(x + box["width"] * 0.25, y, steps=5)
                page.mouse.up()
                ready()
                self.assertAlmostEqual(int(page.input_value("#start")), 40000, delta=180)
                click("#undo")
                expect(page.locator("#start")).to_have_value("27520")
                page.fill("#text", "已修正台词。")
                click("#save")
                page.locator("#text").evaluate("e=>e.setSelectionRange(3,3)")
                page.mouse.click(x + box["width"] * 0.5, y)
                click("#split")
                expect(page.locator("#rows tr")).to_have_count(2)
                expect(page.locator("#text")).to_have_value("已修正")
                click("#merge")
                expect(page.locator("#text")).to_have_value("已修正台词。")
                click("#keep")
                click("#recent")
                page.reload()
                click("#projects button:has-text('五秒试音')")
                expect(page.locator("#start")).to_have_value("27520")
                expect(page.locator("#end")).to_have_value("153600")
                expect(page.locator("#keep")).to_have_class("active")
                click("#history")
                expect(page.locator("#body")).to_contain_text("撤销")
                click("#details .close")
                click("#publish")
                expect(page.locator("#body")).to_contain_text("126080 帧")
                self.assertFalse(list(root.glob("projects/*/exports/*")))
                click("#confirm")
                expect(page.locator("#heading")).to_have_text("导出完成")
                batch = Path(page.locator("#body code").inner_text())
                manifest = json.loads((batch / "manifest.json").read_bytes())
                self.assertEqual(manifest["frames"], 126080)
                with wave.open(str(batch / manifest["files"][0]["file"]), "rb") as wav:
                    self.assertEqual(wav.readframes(160000), pcm[27520 * 2 : 153600 * 2])
                self.assertEqual(
                    (batch / "train.list").read_text(encoding="utf-8").strip().split("|")[1:],
                    ["spk01", "ZH", "已修正台词。"],
                )
                self.assertEqual(errors, [])
            except Exception:
                print("UI errors", errors, "toast", page.locator("#toast").text_content())
                capture("error")
                raise
            finally:
                browser.close()
                server.shutdown()
                server_thread.join()
