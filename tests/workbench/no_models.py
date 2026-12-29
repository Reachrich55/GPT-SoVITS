"""Run the model-free regression set in its own interpreter, including Chrome."""

import os
import sys
import unittest
from pathlib import Path

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parents[1]


def main():
    sys.path.insert(0, str(ROOT))
    os.environ["WORKBENCH_UI_TEST"] = "1"
    for name in ("av", "PIL", "kaldi_native_fbank", "sherpa_onnx", "onnxruntime", "scipy", "torch", "torchaudio"):
        sys.modules[name] = None

    from dataset_workbench import (
        asr,
        cleaning,
        denoise,
        forced,
        multilingual,
        ocr,
        overlap,
        speaker,
        subtitle_import,
    )

    missing = ROOT / ".workbench-data" / "tests" / "unavailable"
    asr.MODEL_DIR = missing
    cleaning.MODEL = missing / "none.onnx"
    for engine in (multilingual, overlap, speaker, ocr, denoise):
        engine.MODEL_DIR = missing
        if engine.capability()["available"]:
            raise RuntimeError(f"未能隔离 {engine.__name__}")
    capabilities = [
        subtitle_import.capability(),
        forced.capability(),
        asr.availability(),
        *cleaning.availability().values(),
    ]
    if any(item["available"] for item in capabilities):
        raise RuntimeError("可选依赖或权重仍然可用")

    suite = unittest.TestSuite()
    for group in (
        "ui",
        "project",
        "media",
        "quality",
        "export",
        "server",
        "queue",
        "review",
        "broadband",
        "weak_noise",
        "intermittent",
        "t6_integration",
        "t7_noise",
        "narrowband",
        "narrowband_t8",
        "speaker_t8",
        "breath_t9",
        "narrowband_t9",
        "speaker_t9",
    ):
        tests = unittest.defaultTestLoader.discover(str(TESTS), pattern=f"test_{group}.py")
        if not tests.countTestCases():
            raise RuntimeError(f"未找到测试组 {group}")
        suite.addTests(tests)
    # Only the controlled verification tests belong in this process. The CPU
    # integration test requires ERes2NetV2 and runs in the full test suite.
    suite.addTests(unittest.defaultTestLoader.loadTestsFromName("test_speaker_t7.AdaptiveTests"))
    result = unittest.TextTestRunner().run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    raise SystemExit(main())
