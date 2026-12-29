"""T6 integration with controlled detector output, sample positions and durable review evidence."""

import csv
import io
import json
import os
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import numpy as np

from dataset_workbench import intermittent, quality, review, speaker
from dataset_workbench.server import ROOT, Handler, Workspace

DATA = ROOT / "tests"
# The demo's second sentence begins at 1 second and lasts 1.4 seconds.
SPANS = [[33200, 39600], [57000, 70000]]


def two_bursts(audio):
    if len(audio) == 44800:
        return {
            "intervals": [[a - 32000, b - 32000] for a, b in SPANS],
            "reason": "两处疑似间歇噪声，请试听。",
            "value": 16,
            "threshold": 12,
        }
    return None


def verification(
    samples,
    intervals,
    *,
    references,
    threshold,
    cancel,
    progress,
    details,
    robust,
    adaptive=False,
    enhanced=False,
    slow=False,
):
    assert not enhanced and not adaptive and not slow
    assert len(references) == 2 and details and threshold == 0.55
    rows = []
    for i, (start, end) in enumerate(intervals):
        row = {
            "status": "ok",
            "start": start,
            "end": end,
            "threshold": threshold,
            "score": 0.52,
            "match": False,
            "warning_codes": [],
            "warnings": [],
            "review_hint": False,
            "reason": "原始结果低于阈值",
        }
        if robust:
            row.update(raw_score=0.52, raw_match=False, robust_status="skipped", robust_reason="不满足复算条件")
            if i == 0:
                row.update(
                    score=0.67,
                    match=True,
                    robust_status="adjusted",
                    robust_reason="多速率参考音判定一致",
                    reason="复算后达标",
                    warning_codes=["short_clip", "robust_adjusted"],
                    warnings=["片段较短", "复算后请试听"],
                    review_hint=True,
                )
        rows.append(row)
    return rows


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        DATA.mkdir(exist_ok=True, parents=True)
        tmp = tempfile.TemporaryDirectory(dir=DATA)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ws = Workspace(self.root, self.root)
        self.addCleanup(self.ws.close)
        mocked = patch.object(intermittent, "detect", side_effect=two_bursts)
        self.detector = mocked.start()
        self.addCleanup(mocked.stop)
        self.ws.dispatch("demo", {})
        self.edit(0, "edit", fields={"end": 24000})
        self.master = self.ws.current.directory / "audio/master.wav"

    def args(self):
        data = self.ws.current.data
        return {"project": data["id"], "revision": data["revision"]}

    def edit(self, i, action, **opts):
        sid = self.ws.current.data["segments"][i]["id"]
        p = self.ws.dispatch("edit", {**self.args(), "action": action, "id": sid, **opts})["project"]
        return p["segments"]

    def test_intervals_cache_boundaries_edit_and_undo(self):
        original = self.ws.current.view()["segments"][1]
        self.assertEqual(original["intermittent_info"]["intervals"], SPANS)
        self.assertEqual(original["intermittent_info"]["duration_samples"], 19400)
        self.assertTrue(original["risk"]["alert"])
        self.assertIn("intermittent", original["risk"]["available"])
        self.assertEqual(original["risk"]["version"], review.VERSION)
        count = self.detector.call_count
        self.edit(1, "edit", fields={"text": "人工校订"})
        self.assertEqual(self.detector.call_count, count)
        row = self.edit(1, "edit", fields={"start": 33000})[1]
        self.assertEqual(row["intermittent_info"]["intervals"], [])
        self.assertNotIn("intermittent", [x["type"] for x in row["flags"]])
        self.assertEqual(self.edit(1, "undo")[1]["intermittent_info"], original["intermittent_info"])
        split = self.edit(1, "split", at=54000, position=1)
        self.assertTrue(all(not s["intermittent_info"]["intervals"] for s in split))
        self.assertEqual(self.edit(1, "undo")[1]["intermittent_info"]["intervals"], SPANS)

    def test_explicit_unchecked_lengths_and_group_max(self):
        n = intermittent.MAX_SAMPLES + 1
        row = self.ws.current.view()["segments"][0]
        for length in (intermittent.MIN_SAMPLES - 1, n):
            data = {"segments": [{**row, "start": 0, "end": length}]}
            quality.analyze(data, np.full(length, 1000, np.int16))
            info = data["segments"][0]["intermittent_info"]
            self.assertEqual(info["status"], "not_run")
            self.assertEqual(info["intervals"], [])
            self.assertNotIn("intermittent", data["segments"][0]["risk"]["available"])
        flags = [{"type": kind} for kind in ("weak_noise", "intermittent", "broadband")]
        self.assertEqual(review.score({"flags": flags})["score"], 60)

    def test_reject_bad_switch_before_enrollment(self):
        stream = io.BytesIO(b"test")
        with self.assertRaises(ValueError):
            self.ws.enroll(stream, 4, {**self.args(), "threshold": 0.55, "lengths": [2, 2], "robust": "false"})
        self.assertEqual(stream.tell(), 0)
        self.assertFalse(self.ws.uploads)

    @patch.object(speaker, "verify", side_effect=verification)
    def test_opt_in_preserves_decisions_history_and_export(self, mocked):
        self.edit(0, "review", review="keep", label="issue")
        before = self.ws.current.view()["segments"][0]
        for options in ({}, {"robust": True}):
            audio = self.master.read_bytes()
            job = self.ws.enroll(
                io.BytesIO(audio + audio),
                2 * len(audio),
                {**self.args(), "threshold": 0.55, "lengths": [len(audio)] * 2, **options},
            )
            self.ws.job.thread.join(30)
            state = self.ws.dispatch("process_status", job)
            self.assertEqual(state["state"], "ready", state["error"])
            self.assertEqual(mocked.call_args.kwargs["robust"], bool(options))
            self.assertFalse(self.ws.uploads)
            self.assertEqual(self.ws.current.data["segments"][0]["review"], "keep")
            project = self.ws.dispatch("process_apply", job)["project"]
            row = project["segments"][0]
            self.assertEqual(row["speaker_info"]["match"], bool(options))
            self.assertEqual(row["speaker_info"]["robust_enabled"], bool(options))
            self.assertEqual(row["review"], "keep")
            self.assertEqual(row["feedback"], before["feedback"])
        self.assertTrue(row["risk"]["alert"])
        self.assertNotIn("speaker_low", [f["type"] for f in row["flags"]])
        self.assertEqual(self.ws.dispatch("open", {"project": project["id"]}), project)
        token = self.ws.dispatch("preview", self.args())["token"]
        batch = Path(self.ws.dispatch("export", {**self.args(), "token": token})["path"])
        manifest = json.loads((batch / "manifest.json").read_bytes())
        annotations = manifest["annotations"]
        self.assertEqual(annotations[0]["speaker_info"]["raw_score"], 0.52)
        self.assertEqual(annotations[0]["speaker_info"]["score"], 0.67)
        self.assertEqual(annotations[1]["intermittent_info"]["intervals"], SPANS)
        with (batch / "review.csv").open(encoding="utf-8-sig", newline="") as f:
            report = list(csv.DictReader(f))
        (flag,) = [f for f in json.loads(report[1]["flags"]) if f["type"] == "intermittent"]
        self.assertEqual(flag["scope"], "intervals")
        self.assertEqual(flag["intervals"], SPANS)
        self.assertEqual((flag["start"], flag["end"]), (33200, 70000))
        for actual, expected in zip(report, annotations, strict=True):
            for key in ("speaker_info", "intermittent_info"):
                self.assertEqual(json.loads(actual[key]), expected[key])
        self.assertEqual(len((batch / "train.list").read_text(encoding="utf8").splitlines()), 1)
        self.assertNotIn("robust_status", self.edit(0, "undo")[0]["speaker_info"])

    @unittest.skipUnless(os.environ.get("WORKBENCH_UI_TEST"), "需要本地 Chrome 与 Playwright")
    @patch.object(speaker, "verify", side_effect=verification)
    def test_browser_noise_playback_and_adjusted_filter(self, mocked):
        from playwright.sync_api import expect, sync_playwright

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server, sync_playwright() as pw:
            server.workspace = self.ws
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            browser = pw.chromium.launch(
                channel=os.environ.get("WORKBENCH_BROWSER", "chrome"), headless=True, args=["--mute-audio"]
            )
            try:
                page = browser.new_page(viewport={"width": 1440, "height": 1020})
                errors = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.set_default_timeout(8000)

                def click(selector):
                    page.click(selector)
                    page.wait_for_selector('body[aria-busy="false"]', state="attached")

                page.goto(f"http://127.0.0.1:{server.server_port}")
                click("#projects button")
                page.select_option("#flag", "intermittent")
                expect(page.locator("#rows tr[data-id]")).to_have_count(1)
                click("#rows tr[data-id]")
                expect(page.locator("#noiseSpan option")).to_have_count(2)
                for i, bounds in enumerate([(32000, 47600), (49000, 76800)]):
                    page.select_option("#noiseSpan", str(i))
                    with page.expect_request("**/api/audio") as audio:
                        click("#playNoise")
                    request = audio.value.post_data_json
                    self.assertEqual((request["start"], request["end"]), bounds)
                    click("#stop")
                self.assertEqual(self.args()["revision"], 1)
                click("#startQueue")
                expect(page.locator("#deskIssues")).to_contain_text("距句首")
                click("#deskEdit")
                page.select_option("#flag", "")
                for enabled in (False, True):
                    click("#analyze")
                    click("#enroll")
                    # The second run inherits the previously applied "off" choice.
                    self.assertEqual(page.is_checked("#robustVoice"), not enabled)
                    if not speaker.capability()["available"]:
                        expect(page.locator("#runAnalysis")).to_be_disabled()
                        expect(page.locator("#analysisStatus")).to_contain_text("未运行")
                        self.assertEqual(errors, [])
                        mocked.assert_not_called()
                        return
                    page.set_input_files("#references", [self.master, self.master])
                    page.set_checked("#robustVoice", enabled)
                    click("#runAnalysis")
                    expect(page.locator("#applyProcess")).to_be_visible()
                    self.assertEqual(mocked.call_args.kwargs["robust"], enabled)
                    if enabled:
                        expect(page.locator("#previewRows")).to_contain_text("0.520 → 0.670")
                    click("#applyProcess")
                page.select_option("#voiceFilter", "adjusted")
                expect(page.locator("#rows tr[data-id]")).to_have_count(1)
                click("#rows tr[data-id]")
                expect(page.locator("#assessmentSummary")).to_contain_text("复算后达标")
                page.select_option("#voiceFilter", "steady")
                expect(page.locator("#rows tr[data-id]")).to_have_count(0)
                self.assertEqual(errors, [])
            finally:
                browser.close()
                server.shutdown()
                thread.join()
