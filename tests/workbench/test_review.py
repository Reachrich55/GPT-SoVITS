"""Review labels, risk factors, reversible timing and exact exports."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from dataset_workbench import review
from dataset_workbench.server import ROOT, Workspace


class ReviewTests(unittest.TestCase):
    def setUp(self):
        folder = ROOT / "tests"
        folder.mkdir(exist_ok=True, parents=True)
        temp = tempfile.TemporaryDirectory(dir=folder)
        self.addCleanup(temp.cleanup)
        self.ws = Workspace(Path(temp.name), Path(temp.name))
        self.addCleanup(self.ws.close)
        self.ws.dispatch("demo", {})

    def edit(self, idx, action, **fields):
        p = self.ws.current
        sid = p.data["segments"][idx]["id"]
        p.edit({"revision": p.data["revision"], "action": action, "id": sid, **fields})
        return p.view()

    def test_evidence_groups_do_not_multiply_penalties(self):
        def score(*keys, reference=False):
            return review.score({"flags": [{"type": k, "value": 2} for k in keys], "reference_only": reference})

        self.assertEqual(score("speaker_unavailable", "asr_not_run", "forced_unavailable")["score"], 0)
        self.assertEqual(score("speaker_unavailable")["available"], [])
        self.assertEqual(score("clipping", "edge_silence", "edge_silence")["score"], 40)
        self.assertEqual(score("turn", "simultaneous", "speaker_low")["score"], 75)
        self.assertEqual(score("empty_text", "silence")["score"], 100)
        self.assertFalse(score("ocr_low", reference=True)["alert"])
        self.assertTrue(score("ocr_low")["alert"])
        self.assertTrue(score("short", "clipping")["alert"])

    def test_votes_and_timing_are_independent_from_decisions(self):
        stats = self.edit(0, "review", review="exclude")["review_stats"]
        self.assertEqual(stats["labels"], 0)
        self.assertIsNone(stats["active_ms"])
        self.assertIsNone(stats["miss_rate"])
        self.assertIsNone(stats["false_positive_rate"])
        self.assertIsNone(stats["false_discovery_rate"])
        self.edit(2, "feedback", label="clear", active_ms=800)
        self.edit(0, "feedback", label="issue", active_ms=240)
        p = self.edit(1, "feedback", label="clear", active_ms=512)
        stats = p["review_stats"]
        self.assertEqual(stats["matrix"], {"tp": 0, "fp": 1, "tn": 1, "fn": 1})
        self.assertEqual(stats["false_positive_rate"], 0.5)
        self.assertEqual(stats["false_discovery_rate"], 1)
        self.assertEqual(stats["miss_rate"], 1)
        self.assertEqual(stats["false_positive_factors"], {"silence": 1})
        self.assertEqual(p["segments"][0]["review"], "exclude")
        self.assertEqual(p["segments"][2]["review"], "pending")
        revised = self.edit(2, "feedback", label="issue", active_ms=240)["review_stats"]
        self.assertEqual(revised["labels"], 3)
        self.assertEqual(revised["timed_segments"], 3)
        self.assertEqual(revised["active_ms"], 1792)
        self.assertEqual(revised["false_positive_rate"], 0)
        self.assertEqual(self.edit(0, "undo")["review_stats"], stats)
        self.assertEqual(self.ws.dispatch("open", {"project": p["id"]})["review_stats"], stats)
        self.assertEqual(self.edit(2, "feedback", label=None)["review_stats"]["labels"], 2)

    def test_changes_invalidate_votes_and_undo_restores(self):
        p = self.edit(0, "feedback", label="clear", active_ms=150)
        for action, params in [
            ("edit", {"fields": {"text": "修正"}}),
            ("edit", {"fields": {"end": 31212}}),
            ("split", {"at": 12000, "position": 1}),
            ("merge", {}),
        ]:
            with self.subTest(action=action):
                view = self.edit(0, action, **params)
                self.assertEqual(view["review_stats"]["labels"], 0)
                self.assertEqual(self.edit(0, "undo")["segments"], p["segments"])
        self.assertEqual(self.edit(0, "review", review="keep")["review_stats"]["labels"], 1)

    def test_merge_keeps_effort_but_counts_current_ids_separately(self):
        self.edit(0, "feedback", label="issue", active_ms=1000)
        self.edit(1, "review", review="keep", active_ms=1200)
        stats = self.edit(0, "merge")["review_stats"]
        self.assertEqual(stats["timed_segments"], 2)
        self.assertEqual(stats["timed_current_segments"], 1)
        self.assertEqual(stats["active_ms"], 2200)
        self.assertEqual(stats["mean_active_ms"], 1100)
        self.assertEqual(self.edit(0, "undo")["review_stats"]["timed_current_segments"], 2)

    def test_bad_labels_and_times_are_rejected_atomically(self):
        for data in [
            {"label": "keep"},
            {"label": "issue", "active_ms": True},
            {"label": "clear", "active_ms": -1},
            {"label": "clear", "active_ms": float("nan")},
        ]:
            with self.assertRaises(ValueError):
                self.edit(1, "feedback", **data)
        self.assertEqual(self.ws.current.data["revision"], 0)

    def test_review_feedback_export(self):
        self.edit(0, "feedback", label="issue", active_ms=1300)
        p = self.edit(0, "review", review="keep", active_ms=1500)
        args = {"project": p["id"], "revision": p["revision"]}
        plan = self.ws.dispatch("preview", args)
        batch = Path(self.ws.dispatch("export", {**args, "token": plan["token"]})["path"])
        manifest = json.loads((batch / "manifest.json").read_bytes())
        self.assertEqual(manifest["review_stats"], p["review_stats"])
        self.assertEqual(manifest["review_stats"]["active_ms"], 2800)
        self.assertEqual(manifest["count"], 1)
        with (batch / "review.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 4)
        self.assertEqual(json.loads(rows[0]["feedback"])["label"], "issue")
        self.assertEqual(rows[2]["risk_score"], "100")
