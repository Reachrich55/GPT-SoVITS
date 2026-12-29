"""Offline speaker verification tests. Synthetic voice labels come from make_t3_voices.ps1."""

import hashlib
import io
import json
import tempfile
import threading
import unittest
import wave
from contextlib import redirect_stdout
from itertools import pairwise
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from dataset_workbench import fetch_speaker, speaker

DATA = Path(__file__).resolve().parents[2] / ".workbench-data" / "tests"
READY = {"available": True, "reason": "", "model": speaker.MODEL}


class SpeakerTests(unittest.TestCase):
    def setUp(self):
        self.samples = np.random.default_rng(731).integers(-5000, 5001, 64000, dtype=np.int16)
        self.samples.flags.writeable = False
        self.references = [self.samples[:32000], self.samples[32000:]]
        self.cancel = threading.Event()
        self.progress = []
        self.extractor = Mock()

    def compare(self, intervals, *, threshold=0.55, references=None, samples=None):
        rows = speaker.verify(
            self.samples if samples is None else samples,
            intervals,
            references=self.references if references is None else references,
            threshold=threshold,
            cancel=self.cancel,
            progress=lambda fraction, note: self.progress.append(fraction),
        )
        self.assertEqual([(row["start"], row["end"]) for row in rows], intervals)
        self.assertEqual(self.progress[-1], 1)
        self.assertEqual(self.progress, sorted(self.progress))
        self.progress.clear()
        for row in rows:
            self.assertEqual(row["threshold"], threshold)
            self.assertEqual(row["model"], speaker.MODEL)
            self.assertGreaterEqual(row["elapsed_ms"], 0)
            self.assertTrue(row["reason"])
            if row["status"] == "ok":
                self.assertEqual(row["match"], row["score"] >= threshold)
            else:
                self.assertIsNone(row["score"])
                self.assertIsNone(row["match"])
        json.dumps(rows, allow_nan=False)
        return rows

    def mocked(self, embeddings, intervals, **kwargs):
        self.extractor.compute.side_effect = embeddings
        engine = (self.extractor, lambda x, up, down: x[::down])
        with (
            patch.object(speaker, "capability", return_value=READY),
            patch.object(speaker, "_load", return_value=engine),
        ):
            return self.compare(intervals, **kwargs)

    def test_registration_is_normalized_and_no_embeddings_leak_into_results(self):
        original = self.samples.copy()
        rows = self.mocked([[1, 0], [0, 100], [1, 1], [1, -1]], [(0, 32000), (32000, 64000)], threshold=0.9)
        self.assertEqual([row["match"] for row in rows], [True, False])
        self.assertAlmostEqual(rows[0]["score"], 1.0)
        self.assertAlmostEqual(rows[1]["score"], 0.0)
        self.assertEqual(
            set(rows[0]),
            {
                "start",
                "end",
                "score",
                "match",
                "status",
                "threshold",
                "model",
                "provider",
                "reason",
                "elapsed_ms",
            },
        )
        stream = self.extractor.create_stream.return_value
        self.assertEqual(stream.accept_waveform.call_args.kwargs["sample_rate"], 16000)
        self.assertEqual(len(stream.accept_waveform.call_args.kwargs["waveform"]), 16000)
        np.testing.assert_array_equal(self.samples, original)

    def test_missing_model_dependency_or_references_never_judge_identity(self):
        with (
            patch.object(speaker, "MODEL_DIR", DATA / "absent-speaker-model"),
            patch.object(speaker, "_load") as load,
            patch.object(fetch_speaker, "urlopen") as network,
        ):
            self.assertFalse(speaker.availability()["available"])
            for refs in ([], self.references[:1], self.references):
                rows = self.compare([(0, 32000)], references=refs)
                self.assertEqual(rows[0]["status"], "not_run")
            with patch.object(speaker, "check_asset"), patch.object(speaker, "find_spec", return_value=None):
                self.assertIn("sherpa_onnx", speaker.capability()["reason"])
            load.assert_not_called()
            network.assert_not_called()

    def test_unusable_enrollment_or_degenerate_vectors_yield_no_score(self):
        first = self.references[0]
        for bad in (first.copy(), first[:31999], np.zeros_like(first), first.astype(np.float32)):
            rows = self.mocked([[1, 0]], [(0, 32000)], references=[first, bad])
            self.assertEqual(rows[0]["status"], "failed")
        for vectors in ([[1, 0], [-1, 0]], [[0, 0]], [[float("nan"), 1]]):
            self.assertEqual(self.mocked(vectors, [(0, 32000)])[0]["status"], "failed")
        private = self.mocked([ValueError("private enrollment data")], [(0, 32000)])
        self.assertNotIn("private enrollment data", json.dumps(private))

    def test_bad_or_silent_clips_and_native_errors_never_hide_later_results(self):
        audio = self.samples.copy()
        audio[:16000] = 0
        rows = self.mocked(
            [[1, 0], [1, 0], RuntimeError("private data"), [0, 1]],
            [(0, 16000), (0, 1), (1, 0), (-1, 32000), (16000, 32000), (32000, 64000)],
            samples=audio,
        )
        self.assertEqual([row["status"] for row in rows], ["not_run", "not_run", "failed", "failed", "failed", "ok"])
        self.assertNotIn("private data", json.dumps(rows))

    def test_cancel_before_load_or_mid_registration(self):
        self.cancel.set()
        with patch.object(speaker, "_load") as load, self.assertRaises(InterruptedError):
            self.compare([(0, 32000)])
        load.assert_not_called()
        self.cancel.clear()

        def cancel_first(_):
            self.cancel.set()
            return [1, 0]

        with self.assertRaises(InterruptedError):
            self.mocked(cancel_first, [(0, 32000)])
        self.assertEqual(self.extractor.compute.call_count, 1)

    def test_invalid_thresholds_are_rejected(self):
        for threshold in (True, -1.1, 1.2, float("nan"), float("inf"), "0.55"):
            with self.assertRaises(ValueError):
                self.compare([(0, 32000)], threshold=threshold)

    def test_downloader_rejects_incomplete_or_corrupt_files_and_never_overwrites(self):
        DATA.mkdir(parents=True, exist_ok=True)
        payload = b"model"
        with (
            tempfile.TemporaryDirectory(dir=DATA) as tmp,
            patch.object(fetch_speaker, "MODEL_DIR", Path(tmp)),
            patch.object(fetch_speaker, "SIZE", len(payload)),
            patch.object(speaker, "SIZE", len(payload)),
            patch.object(speaker, "SHA256", hashlib.sha256(payload).hexdigest()),
            patch.object(
                fetch_speaker, "urlopen", side_effect=[io.BytesIO(b) for b in (b"x", b"xxxxx", b"xxxxxx", payload)]
            ) as network,
            redirect_stdout(io.StringIO()),
        ):
            for _ in range(3):
                with self.assertRaises(ValueError):
                    fetch_speaker.main()
                self.assertFalse(list(Path(tmp).iterdir()))
            fetch_speaker.main()
            fetch_speaker.main()
            file = Path(tmp) / speaker.FILENAME
            self.assertEqual(file.read_bytes(), payload)
            file.write_bytes(b"other")
            with self.assertRaises(ValueError):
                fetch_speaker.main()
            self.assertEqual(file.read_bytes(), b"other")
            self.assertEqual(network.call_count, 4)

    def voice(self, label, index):
        path = DATA / f"t3-{label}-{index}.wav"
        if not path.is_file():
            self.skipTest("请先运行 tests/workbench/make_t3_voices.ps1 生成标记样本")
        with wave.open(str(path), "rb") as wav:
            self.assertEqual(wav.getparams()[:3], (1, 2, 32000))
            return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")

    def evaluate(self, voices, indices):
        # Distinct scripts for enrollment (0,1), calibration (2,3) and held-out trials (4,5).
        labels = [(voice, i) for voice in voices for i in indices]
        clips = [self.voice(*label) for label in labels]
        samples = np.concatenate(clips)
        intervals = list(pairwise(np.cumsum([0, *map(len, clips)]).tolist()))
        false_keep = false_exclude = 0
        for target in voices:
            references = [self.voice(target, i) for i in (0, 1)]
            rows = self.compare(intervals, references=references, samples=samples, threshold=0.55)
            for (label, _), row in zip(labels, rows, strict=True):
                self.assertEqual(row["status"], "ok", row["reason"])
                self.assertEqual(row["provider"], "cpu")
                self.assertTrue(-1 <= row["score"] <= 1)
                false_keep += label != target and row["match"]
                false_exclude += label == target and not row["match"]
        return false_keep, false_exclude

    @unittest.skipUnless(speaker.capability()["available"], "未安装本地 ERes2NetV2 或依赖")
    def test_two_synthetic_voices_different_languages_cpu(self):
        self.assertEqual(self.evaluate(("zh", "en"), (2, 3)), (0, 0))
        self.assertEqual(self.evaluate(("zh", "en"), (4, 5)), (0, 0))

    @unittest.skipUnless(speaker.capability()["available"], "未安装本地 ERes2NetV2 或依赖")
    def test_three_mandarin_voices_matched_scripts_cpu(self):
        false_keep, false_exclude = self.evaluate(("zh", "yaoyao", "kangkang"), (4, 5))
        # Reference run at 0.55 falsely accepted Huihui-5 against Yaoyao.
        self.assertLessEqual(false_keep, 1, "误保留超过 1/12")
        self.assertEqual(false_exclude, 0, "发生误排除（共 6 个同音色配对）")
