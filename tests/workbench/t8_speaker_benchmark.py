"""Paired CPU evaluation with pinned T7 code and identical enrollment in each trial."""

import argparse
import json
import runpy
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path[:0] = [str(HERE.parents[1]), str(HERE)]

if __package__:
    from . import t7_speaker_benchmark as t7
else:
    import t7_speaker_benchmark as t7

BASE = "8c75b97f78e0f4389e3dea2f91f031f5200a08ac"
SPEAKER = "e8c40b7114deb3b11cab05714717ef0e3f849cd683e84aedad9d6ed9c1a9b446"
ADAPTIVE = "09f3f3dfea319b948c3671ffcdd83945900b85b6da89de27b966c3ad537b13ae"
OPTIONS = {"t7": {"adaptive": True}, "t8": {"adaptive": True, "enhanced": True}}
SEEDS = {"blind": 814212, "confirmation": 815212}
DATA = t7.protocol.DATA


def hashes():
    versions = t7.candidate_hashes()
    if versions["speaker_adaptive.py"] != ADAPTIVE:
        raise ValueError("T7 自适应复算实现已改变")
    for name in ("speaker_enhanced.py", "broadband.py"):
        versions[name] = t7.protocol.fingerprint(Path(t7.speaker.__file__).with_name(name))
    return versions


def challenge(folder, *, seeds=SEEDS, center_ms=750, conditions=None):
    # Validate the SHA of every clean recording via the previous protocol.
    dry = [(label, x) for label, case, x in t7.blind_cases(folder) if case == "dry"]
    split = json.loads((folder / "voices.json").read_bytes())["split"]
    cases = []
    for i, (label, clip) in enumerate(dry):
        cases.append((label, "dry", clip))
        size = 32 * center_ms
        start = (len(clip) - size) // 2
        cases.append((label, f"center{center_ms}", clip[start : start + size]))
        white = np.random.default_rng(seeds[split] + i).standard_normal(len(clip))
        white *= np.linalg.norm(clip.astype(float)) / np.linalg.norm(white)
        for rate, snr, ms in conditions or (
            (93, 12, 600),
            (107, 12, 600),
            (94, 9, 500),
            (106, 9, 500),
            (97, 15, 650),
            (104, 15, 650),
        ):
            noisy = t7.protocol.pcm(clip + white * 10 ** (-snr / 20))
            changed = t7.protocol.pcm(resample_poly(noisy.astype(np.float32), 100, rate))
            size = 32 * ms
            start = (len(changed) - size) // 2
            cases.append((label, f"speed{rate}_{snr}dB_{ms}ms", changed[start : start + size]))
    return cases


def earlier(folder):
    protocol = runpy.run_path(str(HERE / "speaker_robust_benchmark.py"))
    indices, seed = ((0, 1, 2), 5745) if folder else ((4, 5), 5744)
    labels, audio, spans = protocol["trials"](indices, seed, folder)
    return [(label, case, audio[a:b]) for (case, label), (a, b) in zip(labels, spans, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--t7")
    parser.add_argument("--t8")
    parser.add_argument("--t5")
    parser.add_argument("--t6")
    parser.add_argument("--t3", action="store_true")
    args = parser.parse_args()
    if not any(vars(args).values()):
        parser.error("请指定测试组")
    before = hashes()
    modules = {"t7": t7.baseline(BASE, SPEAKER), "t8": t7.speaker}
    refs = {v: [t7.protocol.read(DATA / f"t3-{v}-{i}.wav") for i in (0, 1)] for v in t7.protocol.VOICES}
    warm = t7.extra_trial(t7.protocol.read(DATA / "t3-yaoyao-2.wav"), 12345)
    for v, module in modules.items():
        t7.check(module, warm, [(0, len(warm))], refs["zh"], 0.55, OPTIONS[v])
    out = Path(tempfile.mkdtemp(dir=DATA, prefix="t8-speaker-"))
    print(out.name, flush=True)
    for key, value in vars(args).items():
        if not value:
            continue
        folder = None if key == "t3" else t7.fixture(value, int(key[1]))
        if key == "t8":
            cases = challenge(folder)
        elif key == "t7":
            cases = t7.blind_cases(folder)
        elif key == "t6":
            _, cases, _, _ = t7.protocol.corpus(folder)
        else:
            cases = earlier(folder)
        result = t7.paired(modules, refs, cases, OPTIONS)
        if hashes() != before:
            raise ValueError("运行中声纹实现已变化")
        result.update(
            synthetic=True,
            device="cpu",
            baseline=BASE,
            old_sha256=SPEAKER,
            hashes=before,
            options=OPTIONS,
            fixture=value,
            weights_sha256=t7.speaker.SHA256,
        )
        if key == "t8":
            result["split"] = json.loads((folder / "voices.json").read_bytes())["split"]
            result["seed"] = SEEDS[result["split"]]
        with (out / f"{key}.json").open("x", encoding="utf8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
        print(key, result["seconds"], flush=True)


if __name__ == "__main__":
    main()
