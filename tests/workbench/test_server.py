"""Loopback interface invariants, including explicit review and batch confirmation."""

import io
import tempfile
import unittest
import wave
from pathlib import Path

from dataset_workbench.server import ROOT, Workspace


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        base = ROOT / "tests"
        base.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.app = Workspace(self.directory, self.directory)

    def test_temporary_copies(self):
        upload = self.app.upload
        with self.assertRaises(ValueError):
            upload("未完成.wav", io.BytesIO(b"AA"), 10)
        self.assertEqual(list(self.directory.iterdir()), [self.app.projects])
        item = upload("待选.wav", io.BytesIO(b"BB"), 2)
        path = self.app.uploads[item["token"]]
        self.assertEqual(path.read_bytes(), b"BB")
        self.app.dispatch("discard", item)
        self.assertFalse(path.exists())

    def test_confirmation_bound_to_revision_and_single_use(self):
        dispatch = self.app.dispatch
        view = dispatch("demo", {})
        ctx = {"project": view["id"], "revision": 0}
        decision = {"id": view["segments"][0]["id"], "action": "review", "review": "keep"}
        self.assertEqual(dispatch("preview", ctx)["count"], 0)
        dispatch("edit", {**ctx, **decision})
        ctx["revision"] += 1
        old = dispatch("preview", ctx)
        self.assertEqual(old["frames"], 32000)
        dispatch("edit", {**ctx, **decision, "review": "pending"})
        with self.assertRaises(ValueError):
            dispatch("export", {**ctx, "token": old["token"]})
        self.assertFalse(Path(old["path"]).exists())
        ctx["revision"] += 1
        dispatch("edit", {**ctx, "action": "undo"})
        ctx["revision"] += 1
        ready = dispatch("preview", ctx)
        confirm = {**ctx, "token": ready["token"]}
        with self.assertRaises(ValueError):
            dispatch("export", {**ctx, "token": old["token"]})
        result = dispatch("export", confirm)
        self.assertTrue((Path(result["path"]) / "manifest.json").is_file())
        with self.assertRaises(ValueError):
            dispatch("export", confirm)

    def test_waveform_and_audition_share_coordinates(self):
        view = self.app.dispatch("demo", {})
        ctx = {"project": view["id"], "revision": 0, "start": 76800, "end": 108800}
        peaks = self.app.dispatch("peaks", ctx)
        self.assertEqual(peaks, [[0, 0]] * 2400)
        with wave.open(io.BytesIO(self.app.dispatch("audio", ctx)), "rb") as audio:
            self.assertEqual(audio.getnframes(), 32000)
            self.assertEqual(audio.readframes(32000), bytes(64000))
        with self.assertRaises(ValueError):
            self.app.dispatch("peaks", {**ctx, "end": 160001})
