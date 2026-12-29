"""Paired CPU noise benchmark. No models, network, personal audio or tuning."""

import argparse
import hashlib
import json
import re
import runpy
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parents[1]))

from dataset_workbench import broadband, intermittent, quality

T6 = runpy.run_path(str(HERE / "t6_challenge.py"))
ORIGINAL = runpy.run_path(str(HERE / "intermittent_benchmark.py"))
T5 = ORIGINAL["T5"]
DATA = T6["DATA"]
SEED = 742941


def legacy():
    for voice in T5["VOICES"]:
        for idx in T5["SPLITS"]["held_out"]:
            for group, case, snr, wave, truth in ORIGINAL["_fixtures"](voice, idx):
                key = case if group == "diagnostic" else group
                yield key, f"{voice}-{idx}/{case}/{snr}", T6["pcm"](wave * 32768), truth


def mixtures(x, i):
    # Independent burst positions and bandwidths. The expected time ranges
    # are known from the gate, not inferred from the mixed waveform.
    rng = np.random.default_rng(SEED + i)
    t = np.arange(len(x)) / 32000
    white = rng.standard_normal(len(x))
    gate = np.zeros_like(white)
    pos = rng.integers(0, 9000)
    while pos < len(x) - 3200:
        stop = pos + 32 * rng.integers(100, 301)
        gate[pos:stop] = 1
        pos = stop + 32 * rng.integers(250, 600)
    truth = ORIGINAL["_ranges"](gate > 0)
    band, mix = T5["_band"], T5["_mix"]
    narrow = band(white, 900, 1500)
    shift = rng.uniform(-120, 120)
    shifted = band(white, 900 + shift, 1500 + shift)
    air = band(rng.standard_normal(len(x)), 2000, 10000)
    breath = mix(x, air * np.abs(x), 5)
    # An alternative proxy follows a smoothed 8 ms RMS envelope.
    env = np.sqrt(np.convolve(x**2, np.ones(256) / 256, mode="same"))
    soft = mix(x, air * env, 10)
    yield "breath", breath, []
    yield "breath_rms", soft, []
    yield "tone_control", mix(x, np.sin(2 * np.pi * 1200 * t) * gate, 15), []
    yield "sweep_control", mix(x, np.sin(2 * np.pi * (900 * t + 300 * t * t / t[-1])) * gate, 10), []
    yield "breath_narrow", mix(breath, narrow * gate, 15), truth
    yield "breath_white", mix(breath, white * gate, 15), truth
    yield "shifted", mix(x, shifted * gate, 15), truth
    for snr in (10, 15, 20, 25):
        yield f"narrow_{snr}", mix(x, narrow * gate, snr), truth


def narrow_truth(clip, index):
    """Rebuild the T6 gate from its seed and verify it against the original PCM."""
    rng = np.random.default_rng(T6["NOISE_SEED"] + index)
    white = rng.standard_normal(len(clip))
    rng.integers(0, len(clip) - 8000)  # draw for the separate 250 ms trial
    gate = np.zeros_like(white)
    pos = rng.integers(0, 32000 // 3)
    while pos < len(clip):
        stop = pos + rng.integers(120, 281) * 32
        gate[pos:stop] = 1
        pos = stop + rng.integers(260, 551) * 32
    f = np.fft.rfftfreq(len(white), 1 / 32000)
    added = np.fft.irfft(np.fft.rfft(white) * ((f >= 900) & (f < 1500)), n=len(white)) * gate
    return ORIGINAL["_ranges"](gate > 0), added * (np.std(clip) / np.std(added))


def phrases(directory, count):
    for index, label in enumerate(T6["VOICES"]):
        for j in range(count):
            clip = T6["read"](directory / f"{label}-{j}.wav")
            ident = f"{label}-{j}"
            i = index * count + j
            bounds, added = narrow_truth(clip, i)
            for name, snr, audio in T6["noise_trials"](clip, i):
                if name == "narrow":
                    mixed = clip + added * 10 ** (-snr / 20)
                    expected = T6["pcm"](mixed * min(1.0, 32767 / np.abs(mixed).max()))
                    if not np.array_equal(expected, audio):
                        raise ValueError("窄带加噪区间与原始样例不匹配")
                yield name, f"{ident}/{snr}", audio, bounds if name == "narrow" else []
            if count == 6:
                for case, wave, truth in mixtures(clip.astype(float) / 32768, i):
                    yield case, ident, T6["pcm"](wave * 32768), truth


def check_original():
    # T7 keeps the T6 detectors unchanged and combines evidence in quality.py.
    for module, digest in (
        (broadband, "e0a0b3eb094c0fc2dd98620de5e8edea3aeb369c7f833f618f1283b74b71e9dc"),
        (intermittent, "8711eefc00be3171fc064c97e27ae576ef1db1fc1ae190ee1a4e58d56af738a4"),
    ):
        source = Path(module.__file__).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(source).hexdigest() != digest:
            raise ValueError("T6 检测器已变化，不能直接用作基准")


def run(cases):
    rows = []
    groups = defaultdict(list)
    old_ns = new_ns = 0
    identity = hashlib.sha256()
    for name, key, audio, truth in cases:
        identity.update(audio)
        start = time.perf_counter_ns()
        base = broadband.strong_broadband(audio) or broadband.weak_noise(audio) is not None
        prior = intermittent.detect(audio)
        mid = time.perf_counter_ns()
        strong, weak, info = quality.inspect_noise(audio)
        end = time.perf_counter_ns()
        old_ns += mid - start
        new_ns += end - mid
        if info["status"] != "ok":
            raise RuntimeError(info["reason"])
        old = bool(base or prior)
        cur = bool(strong or weak or info["intervals"])
        found = info["intervals"]
        row = {
            "case": name,
            "id": key,
            "t6": old,
            "t7": cur,
            "narrow": "narrowband" in info["sources"],
            "breath": "breath_like" in info,
            "truth": truth,
            "found": found,
        }
        if truth:
            row.update(ORIGINAL["_location"](truth, found))
        rows.append(row)
        groups[name].append(row)
    return {
        "count": len(rows),
        "pcm_sha256": identity.hexdigest(),
        "t6_ms": round(old_ns / 1e6, 2),
        "t7_ms": round(new_ns / 1e6, 2),
        "groups": {k: summary(g) for k, g in groups.items()},
        "rows": rows,
    }


def summary(rows):
    out = {"n": len(rows), **{k: sum(r[k] for r in rows) for k in ("t6", "t7", "narrow", "breath")}}
    if rows[0]["truth"]:
        out.update(
            events=sum(len(r["truth"]) for r in rows),
            proposals=sum(len(r["found"]) for r in rows),
            matched=sum(len(r["matched"]) for r in rows),
            localized=sum(bool(r["matched"]) for r in rows),
        )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", required=True)
    parser.add_argument("--voices", required=True)
    args = parser.parse_args()
    for generation, name in ((6, args.replay), (7, args.voices)):
        if not re.fullmatch(rf"t{generation}-voices-[a-f0-9]{{32}}", name) or (DATA / name).resolve() != DATA / name:
            parser.error("请提供本地合成语料目录名")
    check_original()
    result = {
        "seed": SEED,
        "synthetic": True,
        "t6": args.replay,
        "t7": args.voices,
        "detectors": {
            module.__name__: T6["fingerprint"](module.__file__)
            for module in (broadband, intermittent, quality, quality.breath, quality.narrowband)
        },
        "metric": "Clip hits count any noise flag. One-to-one event matches require time IoU >= 0.5.",
        "legacy": run(legacy()),
        "replay": run(phrases(DATA / args.replay, 4)),
        "fresh": run(phrases(DATA / args.voices, 6)),
    }
    path = DATA / f"t7-noise-{time.time_ns()}.json"
    with path.open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(path.name)
    for name in ("legacy", "replay", "fresh"):
        d = result[name]
        print(name, d["count"], d["t6_ms"], d["t7_ms"])
        for case, g in d["groups"].items():
            print(case, *g.values())


if __name__ == "__main__":
    main()
