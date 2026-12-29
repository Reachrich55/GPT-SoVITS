"""Combined but independent labels, thresholds, and opt-in review playback."""

import os
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import numpy as np

from dataset_workbench import quality, review, speaker
from dataset_workbench.server import ROOT, Handler, Workspace

DATA = ROOT / "tests"


class ReviewQueueTests(unittest.TestCase):
    def setUp(self):
        DATA.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=DATA)
        self.addCleanup(tmp.cleanup)
        self.ws = Workspace(Path(tmp.name), Path(tmp.name))
        self.addCleanup(self.ws.close)
        self.demo = self.ws.dispatch("demo", {})

    def edit(self, action="review", **fields):
        p = self.ws.current.data
        return self.ws.dispatch(
            "edit",
            {"action": action, "project": p["id"], "revision": p["revision"], "id": p["segments"][0]["id"], **fields},
        )["project"]

    def test_transaction_is_reversible_and_never_infers_label(self):
        p = self.edit(review="exclude", label="clear", active_ms=2100)
        self.assertEqual(p["revision"], 1)
        self.assertEqual(p["segments"][0]["feedback"]["label"], "clear")
        self.assertEqual(p["review_stats"]["matrix"]["tn"], 1)
        self.assertEqual(p["review_stats"]["active_ms"], 2100)
        self.assertEqual(p, self.ws.dispatch("open", {"project": p["id"]}))
        self.assertEqual(self.edit("undo")["segments"], self.demo["segments"])
        p = self.edit(review="keep")
        self.assertEqual(p["review_stats"]["labels"], 0)
        self.assertIsNone(p["review_stats"]["active_ms"])
        p = self.edit(review="keep", label="issue", active_ms=1400)
        self.assertEqual(p["review_stats"]["matrix"]["fn"], 1)
        self.assertEqual(
            self.edit(review="pending")["review_stats"],
            {**p["review_stats"], "decisions": self.demo["review_stats"]["decisions"]},
        )
        self.assertEqual(self.edit(review="keep", label=None)["review_stats"]["labels"], 0)

    def test_invalid_feedback_rolls_back_entire_decision(self):
        for fields in (
            {"review": "keep", "label": True},
            {"review": "bad", "label": "clear"},
            {"review": "exclude", "label": "issue", "active_ms": -1},
        ):
            with self.assertRaises(ValueError):
                self.edit(**fields)
        self.assertEqual(self.ws.current.view(), self.demo)

    def test_t4_feedback_is_frozen_after_new_scoring(self):
        row = self.demo["segments"][0]
        row["feedback"] = {"version": 1, "score": 0, "alert": False, "threshold": 50, "reasons": [], "label": "issue"}
        row["risk"]["score"] = 100
        row["risk"]["alert"] = True
        stats = review.summary(self.demo)
        self.assertEqual(stats["labels_by_version"], {"1": 1})
        self.assertEqual(stats["miss_rate"], 1)
        self.assertEqual(stats["priority"], 2)

    def test_noise_is_counted_once_cached_and_rechecked_after_edit(self):
        sample = np.arange(64000) / 32000
        tone = np.sin(2 * np.pi * 315 * sample) * 0.25
        noise = np.random.default_rng(738).normal(0, np.std(tone) / 10, len(sample))
        data = {"segments": [dict(self.demo["segments"][0], start=0, end=len(sample))]}
        cache = {}
        with patch.object(quality, "weak_noise", wraps=quality.weak_noise) as detector:
            for _ in range(2):
                quality.analyze(data, ((tone + noise) * 32768).astype("<i2"), broadband_cache=cache)
            self.assertEqual(detector.call_count, 1)
            self.assertEqual([f["type"] for f in data["segments"][0]["flags"]], ["weak_noise"])
            self.assertTrue(data["segments"][0]["risk"]["alert"])
            data["segments"][0]["end"] -= 1000
            quality.analyze(data, ((tone + noise) * 32768).astype("<i2"), broadband_cache=cache)
            self.assertEqual(detector.call_count, 2)
            quality.analyze(data, (noise * 327680).astype("<i2"))
            self.assertEqual([f["type"] for f in data["segments"][0]["flags"]], ["broadband"])
            self.assertEqual(detector.call_count, 2)

    def test_voice_review_hints_preserve_match_and_use_maximum_penalty(self):
        s = dict(self.demo["segments"][0])
        clip = np.full(s["end"], 5000, dtype=np.int16)
        for match, code, points in [
            (True, "disagreement", 50),
            (False, "borderline", 60),
            (True, "reference_short", 0),
            (True, "reference_conflict", 50),
        ]:
            s["speaker_info"] = {
                "status": "ok",
                "match": match,
                "score": 0.56 if match else 0.53,
                "threshold": 0.55,
                "review_hint": True,
                "warnings": ["需复核"],
                "warning_codes": [code],
            }
            quality.analyze({"segments": [s]}, clip)
            self.assertEqual(s["risk"]["score"], points)
            self.assertEqual(s["speaker_info"]["match"], match)
            self.assertEqual(s["review"], "pending")
            self.assertIn("speaker_hint", [f["type"] for f in s["flags"]])

    @unittest.skipUnless(os.environ.get("WORKBENCH_UI_TEST"), "需要本地 Chrome 和 Playwright")
    def test_keyboard_queue_skips_reverts_and_respects_visibility(self):
        from playwright.sync_api import expect, sync_playwright

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server, sync_playwright() as pw:
            server.workspace = self.ws
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            browser = pw.chromium.launch(
                channel=os.environ.get("WORKBENCH_BROWSER", "chrome"), headless=True, args=["--mute-audio"]
            )
            try:
                page = browser.new_page(viewport={"width": 1260, "height": 840})
                errors = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.set_default_timeout(7000)

                def idle():
                    page.wait_for_selector('body[aria-busy="false"]', state="attached")

                def click(sel):
                    page.click(sel)
                    idle()

                def press(key):
                    page.keyboard.press(key)
                    idle()

                def capture(name):
                    if os.environ.get("WORKBENCH_SCREENSHOTS"):
                        page.screenshot(path=DATA / f"t5-{name}.png")

                page.goto(f"http://127.0.0.1:{server.server_port}")
                click("#projects button")
                page.fill("#text", "qwkxj")
                expect(page.locator("#text")).to_have_value("qwkxj")
                click("#undo")
                self.assertEqual(self.ws.current.data["revision"], 0)
                click("#analyze")
                click("#enroll")
                click("#mandarinVoice")
                expect(page.locator("#similarity")).to_have_value(str(speaker.MANDARIN_THRESHOLD))
                capture("speech")
                click("#defaultVoice")
                expect(page.locator("#similarity")).to_have_value("0.55")
                click("#analysisDialog .close")
                click("#keep")
                click("#sortRisk")
                page.select_option("#riskFilter", "unrated")
                click("#startQueue")
                expect(page.locator("#deskCount")).to_have_text("1 / 3 句")
                expect(page.locator("#deskMeta")).to_contain_text("第 3 句")
                page.wait_for_selector('#deskAudio[data-ended="true"]')
                self.assertEqual(self.ws.current.data["revision"], 1)
                press("w")
                expect(page.locator("#deskIssue")).to_have_attribute("aria-pressed", "true")
                capture("queue")
                page.check("#hideAdvice")
                expect(page.locator("#deskScore")).to_be_hidden()
                expect(page.locator("#deskIssues")).to_be_hidden()
                expect(page.locator("#deskText")).to_be_visible()
                page.uncheck("#hideAdvice")
                page.set_viewport_size({"width": 390, "height": 844})
                capture("queue-phone")
                self.assertTrue(page.locator("#reviewDesk").evaluate("e=>e.scrollWidth<=e.clientWidth+1"))
                page.set_viewport_size({"width": 1260, "height": 840})
                press("x")
                expect(page.locator("#deskMeta")).to_contain_text("第 4 句")
                self.assertEqual(self.ws.current.view()["review_stats"]["matrix"]["tp"], 1)
                press("q")
                press("j")
                expect(page.locator("#deskMeta")).to_contain_text("第 2 句")
                click("#deskBack")
                expect(page.locator("#deskReset")).to_have_attribute("aria-pressed", "true")
                self.assertEqual(self.ws.current.data["revision"], 2)
                click("#deskBack")
                expect(page.locator("#deskMeta")).to_contain_text("第 3 句")
                self.assertEqual(self.ws.current.view()["review_stats"]["labels"], 0)
                press("w")
                press("x")
                press("q")
                press("k")
                press("w")
                press("Escape")
                expect(page.locator("#reviewDesk")).to_be_hidden()
                expect(page.locator("#number")).to_have_text("第 2 句")
                self.assertEqual(self.ws.current.view()["review_stats"]["labels"], 2)
                page.select_option("#riskFilter", "high")
                click("#startQueue")
                expect(page.locator("#toast")).to_contain_text("没有待复核句")
                page.select_option("#riskFilter", "")
                page.fill("#text", "")
                click("#startQueue")
                expect(page.locator("#deskKeep")).to_be_disabled()
                press("k")
                expect(page.locator("#reviewDesk")).to_be_visible()
                click("#deskEdit")
                expect(page.locator("#text")).to_have_value("")
                page.fill("#text", "编辑后试听")
                click("#startQueue")
                expect(page.locator("#deskText")).to_have_text("编辑后试听")
                press("k")
                expect(page.locator("#reviewDesk")).to_be_hidden()
                stats = self.ws.current.view()["review_stats"]
                self.assertEqual(stats["decisions"], {"pending": 0, "keep": 3, "exclude": 1})
                self.assertEqual(stats["labels"], 2)
                # Distinguish an old T3 match (no consistency checks) from a
                # T5 match with or without warnings and a failed assessment.
                click("#home")
                p = self.ws.current
                rows = p.data["segments"]
                checked = []
                for i, s in enumerate(rows):
                    info = {
                        "status": "ok",
                        "reason": "参考比对",
                        "reference_count": 2,
                        "start": s["start"],
                        "end": s["end"],
                        "score": 0.56 if i == 1 else 0.81,
                        "match": True,
                        "threshold": 0.55,
                    }
                    if i == 0:
                        info.update(review_hint=False, warnings=[], warning_codes=[])
                    if i == 1:
                        info.update(review_hint=True, warnings=["接近阈值"], warning_codes=["borderline"])
                    if i == 3:
                        info.update(status="failed", reason="静音")
                    checked.append(dict(s, speaker_info=info))
                p.apply(
                    p.data["revision"],
                    {
                        "action": "speaker",
                        "parameters": {},
                        "checks": {},
                        "replace": [s["id"] for s in rows],
                        "rows": checked,
                    },
                )
                click("#projects button")
                for mode, expected in [("match", 3), ("steady", 1), ("hint", 1), ("unknown", 1)]:
                    page.select_option("#voiceFilter", mode)
                    expect(page.locator("#rows tr[data-id]")).to_have_count(expected)
                self.assertEqual(errors, [])
            finally:
                browser.close()
                server.shutdown()
                thread.join()
