"""Real T3 CPU processing through an isolated loopback server and Chrome."""

import os
import tempfile
import threading
import unittest
import wave
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

from dataset_workbench import forced, multilingual, overlap, speaker
from dataset_workbench.server import ROOT, Handler, Workspace

DATA = ROOT / "tests"


def mix_fixture(folder):
    def load(name):
        with wave.open(str(DATA / f"t3-{name}.wav")) as w:
            return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")

    voices = [load("zh-4"), load("en-4")]
    mixed = load("zh-0") // 2
    second = load("en-0")
    mixed[32000 : 32000 + len(second)] += second // 2
    voices.append(mixed)
    source = folder / "合成对话.wav"
    sub = source.with_suffix(".srt")
    parts, lines = [], []
    for i, (audio, text) in enumerate(
        zip(
            voices,
            [
                "请在听到提示音以后开始录音。",
                "The train will arrive at the next station in ten minutes.",
                "两人同时讲话，待复核。",
            ],
            strict=True,
        )
    ):
        parts.append(np.zeros(16000, dtype="<i2"))
        start = sum(map(len, parts))
        end = start + len(audio)
        parts.append(audio)

        def stamp(frame):
            ms = round(frame / 32)
            return f"00:00:{ms // 1000:02d},{ms % 1000:03d}"

        lines.append(f"{i + 1}\n{stamp(start)} --> {stamp(end)}\n{text}\n\n")
    parts.append(np.zeros(16000, dtype="<i2"))
    with wave.open(str(source), "wb") as w:
        w.setparams((1, 2, 32000, 0, "NONE", ""))
        w.writeframes(np.concatenate(parts).tobytes())
    sub.write_text("".join(lines), encoding="utf8")
    return source, sub


@unittest.skipUnless(
    os.environ.get("WORKBENCH_UI_TEST")
    and all(x.capability()["available"] for x in (forced, multilingual, overlap, speaker))
    and all(
        (DATA / f).is_file()
        for f in (
            "t3-ja.wav",
            "t3-ja-zh.srt",
            "t3-zh-4.wav",
            "t3-zh-0.wav",
            "t3-zh-1.wav",
            "t3-zh-2.wav",
            "t3-en-0.wav",
            "t3-en-4.wav",
        )
    ),
    "需要本地 T3 模型、合成语音与浏览器",
)
class BrowserT3(unittest.TestCase):
    def test_translation_alignment_enrollment_and_overlap(self):
        from playwright.sync_api import expect, sync_playwright

        with (
            tempfile.TemporaryDirectory(dir=DATA) as tmp,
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
            page.set_default_timeout(10000)

            def click(selector):
                expect(page.locator("body")).to_have_attribute("aria-busy", "false")
                page.locator(selector).click()
                expect(page.locator("body")).to_have_attribute("aria-busy", "false")

            def capture(name):
                if os.environ.get("WORKBENCH_SCREENSHOTS"):
                    page.screenshot(path=DATA / ("t3-" + name + ".png"), full_page=True)

            def select_files(source, sub, language):
                click("#new")
                page.set_input_files("#source", source)
                expect(page.locator("#create")).to_be_enabled()
                page.select_option("#defaultLanguage", language)
                page.select_option("#subtitleIndex", "file")
                page.set_input_files("#subtitle", sub)
                click("#create")

            def run():
                click("#runAnalysis")
                expect(page.locator("#applyProcess")).to_be_visible(timeout=60000)

            try:
                page.goto(f"http://127.0.0.1:{server.server_port}")
                select_files(DATA / "t3-ja.wav", DATA / "t3-ja-zh.srt", "JA")
                expect(page.locator("#text")).to_have_value("")
                click("#analyze")
                click("#transcribe")
                run()
                expect(page.locator("#previewRows")).to_contain_text("今日はいい天気ですね")
                self.assertEqual(ws.current.data["revision"], 0)
                click("#applyProcess")
                expect(page.locator("#text")).to_have_value("今日はいい天気ですね")
                expect(page.locator("#original")).to_contain_text("今天天气真好")
                click("#analyze")
                click("#forced")
                page.check("#originalLanguage")
                run()
                capture("alignment")
                click("#applyProcess")
                click("#assessmentSummary details:first-child summary")
                self.assertEqual(page.locator("#assessmentSummary details:first-child .anchors span").count(), 10)
                capture("japanese")
                click("#undo")
                expect(page.locator("#assessmentSummary")).not_to_contain_text("原文锚点")
                click("#recent")
                select_files(*mix_fixture(d), "ZH")
                click("#analyze")
                click("#enroll")
                page.set_input_files("#references", [DATA / "t3-zh-1.wav", DATA / "t3-zh-2.wav"])
                run()
                self.assertFalse(ws.uploads)
                capture("speaker")
                click("#applyProcess")
                page.select_option("#voiceFilter", "low")
                expect(page.locator("#rows")).to_contain_text("02")
                page.select_option("#voiceFilter", "match")
                expect(page.locator("#rows")).to_contain_text("01")
                page.select_option("#voiceFilter", "")
                click("#analyze")
                click("#detect")
                run()
                expect(page.locator("#previewRows")).to_contain_text("未检测残余音乐")
                capture("overlap")
                click("#applyProcess")
                page.select_option("#flag", "simultaneous")
                self.assertEqual(page.locator("#rows tr[data-id]").count(), 1)
                click("#rows tr[data-id]")
                click("#assessmentSummary details:last-child summary")
                self.assertGreater(ws.current.data["segments"][-1]["overlap_info"]["ratio"], 0.45)
                expect(page.locator("#assessmentSummary")).to_contain_text("%")
                capture("review")
                page.select_option("#musicReview", "absent")
                expect(page.locator("body")).to_have_attribute("aria-busy", "false")
                page.select_option("#flag", "music_absent")
                self.assertEqual(page.locator("#rows tr[data-id]").count(), 1)
                self.assertEqual(ws.current.data["segments"][-1]["music_info"]["status"], "absent")
                self.assertGreater(ws.current.data["segments"][-1]["overlap_info"]["ratio"], 0.45)
                page.set_viewport_size({"width": 390, "height": 844})
                click("#analyze")
                click("#enroll")
                self.assertTrue(page.locator("#analysisDialog").evaluate("(el)=>el.scrollWidth <= el.clientWidth+1"))
                capture("mobile")
                self.assertEqual(errors, [])
            except Exception:
                print(errors, page.locator("#toast").text_content(), page.locator("#processMessage").text_content())
                capture("error")
                raise
            finally:
                browser.close()
                server.shutdown()
                thread.join()
                ws.close()
