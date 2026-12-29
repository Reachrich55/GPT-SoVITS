"""Reproduce T5 Mandarin speaker calibration and comparison. No training, network, or vector files."""

import argparse
import json
import re
import threading
import time
import wave
from collections import Counter
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from dataset_workbench import speaker

DATA = Path(__file__).resolve().parents[2] / ".workbench-data" / "tests"
VOICES = ("zh", "yaoyao", "kangkang")
BASELINE = 0.55
PRESET = speaker.MANDARIN_THRESHOLD
CALIBRATION_SEED = 5743
TEST_SEED = 5744
INDEPENDENT_SEED = 5745


def read_voice(path):
    if path.resolve() != path:
        raise ValueError("合成样例路径不能重定向")
    with wave.open(str(path)) as wav:
        if wav.getparams()[:3] != (1, 2, speaker.RATE):
            raise ValueError("请先按 T3 说明生成普通话合成样例")
        return np.frombuffer(wav.readframes(wav.getnframes()), "<i2")


def voice(label, index):
    return read_voice(DATA / f"t3-{label}-{index}.wav")


def quantize(signal):
    return np.rint(signal).clip(-32768, 32767).astype("<i2")


def center(x):
    length = 3 * speaker.RATE // 4
    start = (len(x) - length) // 2
    return x[start : start + length]


def speed(x, percent):
    # A playback-rate change also shifts pitch.
    return quantize(resample_poly(x.astype(np.float32), 100, percent))


def noise(x, white, snr):
    return quantize(x + white * np.linalg.norm(x.astype(float)) / (10 ** (snr / 20) * np.linalg.norm(white)))


def trials(indices, seed, *, stress=False, folder=None):
    rng = np.random.default_rng(seed)
    labels, clips = [], []
    for label in VOICES:
        for index in indices:
            dry = voice(label, index) if folder is None else read_voice(folder / f"{label}-{index}.wav")
            white = rng.normal(size=len(dry))
            versions = {"clean": dry}
            if folder is None:
                versions.update(
                    white_20db=noise(dry, white, 20),
                    speed_95=speed(dry, 95),
                    speed_105=speed(dry, 105),
                    center_750ms=center(dry),
                )
            else:
                versions.update(white_15db=noise(dry, white, 15), white_25db=noise(dry, white, 25))
            if stress:
                versions["combined_20db_105_750ms"] = center(speed(noise(dry, white, 20), 105))
            for case, clip in versions.items():
                labels.append((case, label))
                clips.append(clip)
    intervals = list(pairwise(np.cumsum([0, *map(len, clips)]).tolist()))
    return labels, np.concatenate(clips), intervals


def evaluate(batch, *, threshold, details):
    labels, samples, intervals = batch
    results = {}
    for target in VOICES:
        rows = speaker.verify(
            samples,
            intervals,
            references=[voice(target, i) for i in (0, 1)],
            threshold=threshold,
            details=details,
            cancel=threading.Event(),
            progress=lambda *_: None,
        )
        for (case, label), row in zip(labels, rows, strict=True):
            if row["status"] != "ok":
                raise ValueError(row["reason"])
            results.setdefault(case, []).append((label == target, row))
    return results


def calibrate(results):
    """Round the midpoint of the separating gap, only if calibration has no overlap."""
    pairs = [pair for case in results.values() for pair in case]
    lo = max(row["score"] for same, row in pairs if not same)
    hi = min(row["score"] for same, row in pairs if same)
    midpoint = round((lo + hi) / 2, 2)
    if not lo < midpoint <= hi:
        raise ValueError("校准分数无法按 0.01 精度分开，请保留自定义阈值并人工复核")
    return {"highest_non_target": lo, "lowest_target": hi, "midpoint_rounded": midpoint}


def summarize(results):
    counts = {}
    for case, rows in results.items():
        counts[case] = {
            "non_target": sum(not same for same, _ in rows),
            "target": sum(same for same, _ in rows),
            "false_keep": sum(not same and row["match"] for same, row in rows),
            "false_exclude": sum(same and not row["match"] for same, row in rows),
        }
        if "review_hint" in rows[0][1]:
            counts[case].update(
                review_hints=sum(row["review_hint"] for _, row in rows),
                warning_counts=dict(Counter(code for _, row in rows for code in row["warning_codes"])),
            )
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voices", help="Fresh directory name from make_t5_voices.ps1. Skips calibration.")
    args = parser.parse_args()
    started = time.perf_counter()
    if args.voices is None:
        dev = evaluate(trials((2, 3), CALIBRATION_SEED), threshold=BASELINE, details=False)
        margin = calibrate(dev)
        print("Calibration", margin, flush=True)
        if margin["midpoint_rounded"] != PRESET:
            raise ValueError("本地校准与预设不符，请核对合成语音和模型版本")
        calibration = {"scripts": [2, 3], "seed": CALIBRATION_SEED, **margin, "baseline": summarize(dev)}
        scripts, seed, folder = (4, 5), TEST_SEED, None
    else:
        if not re.fullmatch("t5-voices-[a-f0-9]{32}", args.voices):
            parser.error("请提供 make_t5_voices.ps1 输出的目录名")
        if (BASELINE, PRESET) != (0.55, 0.62):
            raise ValueError("独立留出验证固定使用 0.55 与 0.62")
        calibration = None
        scripts, seed, folder = (0, 1, 2), INDEPENDENT_SEED, DATA / args.voices
    # Do not load any held-out fixture until the threshold is frozen.
    batch = trials(scripts, seed, stress=True, folder=folder)
    baseline = evaluate(batch, threshold=BASELINE, details=False)
    candidate = evaluate(batch, threshold=PRESET, details=True)
    for case in baseline:
        for (_, old), (_, new) in zip(baseline[case], candidate[case], strict=True):
            if abs(old["score"] - new["score"]) > 1e-6:
                raise ValueError("两次运行的余弦分数不一致")
    report = {
        "model": speaker.MODEL,
        "provider": "cpu",
        "synthetic_voices": list(VOICES),
        "enrollment": {"fixture": "t3", "scripts": [0, 1]},
        "calibration": calibration,
        "held_out": {
            "fixture": args.voices or "t3",
            "scripts": scripts,
            "seed": seed,
            "baseline": {"threshold": BASELINE, "conditions": summarize(baseline)},
            "mandarin": {"threshold": PRESET, "conditions": summarize(candidate)},
        },
        "seconds": round(time.perf_counter() - started, 3),
    }
    title = "t5-speaker-new" if folder is not None else "t5-speaker"
    target = DATA / f"{title}-{time.time_ns()}.json"
    with target.open("x", encoding="utf8") as out:
        json.dump(report, out, ensure_ascii=False, allow_nan=False, indent=2)
    print(target.name, report["held_out"], report["seconds"])


if __name__ == "__main__":
    main()
