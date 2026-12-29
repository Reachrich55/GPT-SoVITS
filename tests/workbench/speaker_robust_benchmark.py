"""Paired CPU runs with and without T6 rechecking. All input is locally synthesized."""

import argparse
import json
import re
import runpy
import threading
import time
from itertools import pairwise
from pathlib import Path

import numpy as np

from dataset_workbench import speaker

# Share the exact T5 enrollment inputs, seeded noise, quantization and pitch-changing resampling.
T5 = runpy.run_path(str(Path(__file__).with_name("speaker_benchmark.py")))
DATA = T5["DATA"]
VOICES = T5["VOICES"]
CONDITIONS = {
    "clean": None,
    "center_750ms": (None, 100, 750),
    "white_20db_105_750ms": (20, 105, 750),
    "white_20db_95_750ms": (20, 95, 750),
    "white_15db_103_600ms": (15, 103, 600),
    "white_25db_97_900ms": (25, 97, 900),
}


def transform(dry, white, condition):
    if condition is None:
        return dry
    snr, speed, ms = condition
    x = dry if snr is None else T5["noise"](dry, white, snr)
    if speed != 100:
        x = T5["speed"](x, speed)
    n = ms * speaker.RATE // 1000
    if len(x) < n:
        raise ValueError("测试句子长度不足")
    begin = (len(x) - n) // 2
    return x[begin : begin + n]


def trials(scripts, seed, folder):
    rng = np.random.default_rng(seed)
    labels, clips = [], []
    for voice in VOICES:
        for index in scripts:
            if folder is None:
                dry = T5["voice"](voice, index)
            else:
                dry = T5["read_voice"](folder / f"{voice}-{index}.wav")
            white = rng.normal(size=len(dry))
            for case, condition in CONDITIONS.items():
                labels.append((case, voice))
                clips.append(transform(dry, white, condition))
    intervals = list(pairwise(np.cumsum([0, *map(len, clips)]).tolist()))
    return labels, np.concatenate(clips), intervals


def run(batch, threshold, robust):
    labels, samples, intervals = batch
    results = {case: [] for case in CONDITIONS}
    start = time.perf_counter()
    for target in VOICES:
        rows = speaker.verify(
            samples,
            intervals,
            references=[T5["voice"](target, i) for i in (0, 1)],
            threshold=threshold,
            cancel=threading.Event(),
            progress=lambda *_: None,
            details=True,
            robust=robust,
        )
        for (case, label), row in zip(labels, rows, strict=True):
            if row["status"] != "ok" or type(row["match"]) is not bool:
                raise ValueError("存在未判定的样例，终止比较")
            if row["match"] != (row["score"] >= threshold):
                raise ValueError("实际判定与阈值不一致")
            results[case].append((label == target, row))
    return results, round(time.perf_counter() - start, 3)


def compare(batch, threshold):
    baseline, base_seconds = run(batch, threshold, False)
    enhanced, enhanced_seconds = run(batch, threshold, True)
    counts = {}
    for case, pairs in baseline.items():
        retry = enhanced[case]
        for (same, old), (new_same, new) in zip(pairs, retry, strict=True):
            if same != new_same or old["match"] != new["raw_match"] or abs(old["score"] - new["raw_score"]) > 1e-6:
                raise ValueError("增强模式未保留原始比对结果")
            if old["match"] != new["match"] and (new["robust_status"] != "adjusted" or not new["review_hint"]):
                raise ValueError("判定有变化但缺少复核提示")
        counts[case] = {
            "target": sum(same for same, _ in pairs),
            "non_target": sum(not same for same, _ in pairs),
            "additional_inferences": sum(row["robust_attempts"] for _, row in retry),
            "adjusted": sum(row["robust_status"] == "adjusted" for _, row in retry),
            "retry_errors": sum(row["robust_status"] == "failed" for _, row in retry),
        }
        for key, values in (("baseline", pairs), ("robust", retry)):
            counts[case][key] = {
                "false_keep": sum(not same and row["match"] for same, row in values),
                "false_exclude": sum(same and not row["match"] for same, row in values),
                "mean_ms_without_enrollment": round(sum(row["elapsed_ms"] for _, row in values) / len(values), 2),
            }
    return {
        "threshold": threshold,
        "baseline_seconds": base_seconds,
        "robust_seconds": enhanced_seconds,
        "cases": counts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voices", help="Additional T5 sentence folder from make_t5_voices.ps1")
    args = parser.parse_args()
    if args.voices and not re.fullmatch("t5-voices-[a-f0-9]{32}", args.voices):
        parser.error("请提供 make_t5_voices.ps1 输出的目录名")
    groups = [
        ("development", (2, 3), T5["CALIBRATION_SEED"], None),
        ("held_out", (4, 5), T5["TEST_SEED"], None),
    ]
    if args.voices:
        groups.append(("new_sentences", (0, 1, 2), T5["INDEPENDENT_SEED"], DATA / args.voices))
    report = {
        "model": speaker.MODEL,
        "provider": "cpu",
        "voices": list(VOICES),
        "t3_enrollment": [0, 1],
        "review_margin": speaker.REVIEW_MARGIN,
        "groups": {},
    }
    started = time.perf_counter()
    for name, scripts, seed, folder in groups:
        batch = trials(scripts, seed, folder)
        metrics = []
        for threshold in (0.55, 0.62):
            result = compare(batch, threshold)
            metrics.append(result)
            print(name, threshold, result["cases"]["white_20db_105_750ms"], flush=True)
        report["groups"][name] = {
            "scripts": scripts,
            "seed": seed,
            "fixture": folder.name if folder else "t3",
            "runs": metrics,
        }
    report["seconds"] = round(time.perf_counter() - started, 3)
    target = DATA / f"t6-speaker-{time.time_ns()}.json"
    with target.open("x", encoding="utf8") as out:
        json.dump(report, out, ensure_ascii=False, allow_nan=False, indent=2)
    print(target.name, report["seconds"])


if __name__ == "__main__":
    main()
