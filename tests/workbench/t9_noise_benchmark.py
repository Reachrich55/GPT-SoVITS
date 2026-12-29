"""Paired CPU noise evaluation against frozen T8. Supply directory names under .workbench-data/tests."""

import argparse
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

if __package__:
    from . import t8_noise_benchmark as t8
else:
    here = Path(__file__).resolve().parent
    sys.path[:0] = [str(here.parents[1]), str(here)]
    import t8_noise_benchmark as t8


BASE = t8.T8_COMMIT
T8_HASHES = t8.T8_HASHES
SEEDS = {"blind": 932147, "confirmation": 934147}
SNRS = (10, 15, 20, 25, 30)
DATA = t8.t7.DATA


def mixtures(x, seed):
    # One set of burst boundaries and noise samples per utterance across all SNRs.
    rng = np.random.default_rng(seed)
    t = np.arange(len(x)) / 32000
    white = rng.standard_normal(len(x))
    gate = np.zeros(len(x), dtype=bool)
    pos = rng.integers(0, 9000)
    while pos < len(x) - 3200:
        stop = pos + 32 * rng.integers(100, 301)
        gate[pos:stop] = True
        pos = stop + 32 * rng.integers(250, 600)
    truth = t8.t7.ORIGINAL["_ranges"](gate)
    band, mix = t8.t7.T5["_band"], t8.t7.T5["_mix"]
    narrow = band(white, 900, 1500)
    air = band(rng.standard_normal(len(x)), 2000, 10000)
    breath = mix(x, air * np.abs(x), 5)
    env = np.sqrt(np.convolve(x**2, np.ones(256) / 256, mode="same"))
    yield "dry", x, []
    yield "breath", breath, []
    yield "breath_rms", mix(x, air * env, 10), []
    yield "tone_control", mix(x, np.sin(2 * np.pi * 1200 * t) * gate, 15), []
    yield "sweep_control", mix(x, np.sin(2 * np.pi * (900 * t + 300 * t * t / t[-1])) * gate, 10), []
    for prefix, signal in (("", x), ("breath_", breath)):
        for name, noise in (("narrow", narrow * gate), ("white", white * gate)):
            for snr in SNRS:
                yield f"{prefix}{name}_{snr}", mix(signal, noise, snr), truth


def fresh_cases(folder, manifest, seed):
    t6 = t8.t7.T6
    names = [f"{voice}-{i}" for voice in t6["VOICES"] for i in range(6)]
    if [r["file"] for r in manifest["recordings"]] != [f"{name}.wav" for name in names]:
        raise ValueError("合成样例清单需为 3 个音色各 6 句")
    for i, (name, item) in enumerate(zip(names, manifest["recordings"], strict=True)):
        path = folder / item["file"]
        clip = t6["read"](path)
        if len(clip) != item["frames"] or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"合成音频校验失败 {name}")
        for case, wave, truth in mixtures(clip.astype(float) / 32768, seed + i):
            yield case, name, t6["pcm"](wave * 32768), truth


def reference(name):
    path = DATA / name / "paired.json"
    if not re.fullmatch(r"t8-noise-[a-z0-9_]+", name) or path.resolve() != path:
        raise ValueError("请指定本地 T8 历史报告目录名")
    report = json.loads(path.read_bytes())
    split = report["split"]
    if report["detectors"]["t8"] != T8_HASHES or tuple(report["seeds"]) != t8.SEEDS[split]:
        raise ValueError("T8 历史报告的检测源码或随机种子不一致")
    return report


def verify(result, prior):
    if (result["count"], result["pcm_sha256"]) != (prior["count"], prior["pcm_sha256"]):
        raise ValueError("T8 回放样例数或 PCM 摘要不一致")
    for row, expected in zip(result["rows"], prior["rows"], strict=True):
        if any(row[k] != expected[k] for k in ("case", "id", "truth")) or {**row["t8"], "ns": 0} != {
            **expected["t8"],
            "ns": 0,
        }:
            raise ValueError(f"T8 回放判定或定位不一致 {row['case']} {row['id']}")
    result["verified"] = True


def best_iou(a, b, found):
    return max((max(0, min(b, d) - max(a, c)) / (max(b, d) - min(a, c)) for c, d in found), default=0.0)


def run(cases, checks, prior=None):
    result = t8.run(cases, checks)
    if prior is not None:
        verify(result, prior)
    result["overall"] = {}
    for version in checks:
        tp = tn = fp = fn = 0
        for group in result["groups"].values():
            stats = group[version]
            if group["role"] == "control":
                fp += stats["false_positives"]
                tn += group["n"] - stats["false_positives"]
                stats["accuracy"] = 1 - stats["false_positives"] / group["n"]
            elif group["role"] == "positive":
                tp += stats["alerts"]
                fn += stats["misses"]
                stats["accuracy"] = stats["alerts"] / group["n"]
        n = tp + tn + fp + fn
        result["overall"][version] = {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "accuracy": (tp + tn) / n if n else None}
        totals = {}
        for row in result["rows"]:
            if row["truth"]:
                item = row[version]
                item["event_iou"] = [best_iou(a, b, item["found"]) for a, b in row["truth"]]
                counts = totals.setdefault(row["case"], [0, 0])
                counts[0] += item["intersection"]
                counts[1] += item["union"]
        for case, (overlap, union) in totals.items():
            result["groups"][case][version]["sample_iou"] = overlap / union
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", nargs="+", default=[], help="T8 report directories for exact replay")
    parser.add_argument("--legacy", action="store_true", help="Also replay T3 historical controls and noise")
    parser.add_argument("--t9", nargs="+", default=[], help="T9 synthetic voice directories")
    args = parser.parse_args()
    if not (args.legacy or args.reference or args.t9):
        parser.error("请指定 --legacy、--reference 或 --t9")
    versions = t8.detectors()
    checks = {"t8": t8.frozen_quality(BASE, T8_HASHES), "t9": t8.quality.inspect_noise}
    result = {
        "synthetic": True,
        "fixtures": vars(args),
        "baseline_commit": BASE,
        "detectors": {"t8": T8_HASHES, "t9": versions},
        "metric": "Clip accuracy excludes diagnostic cases. Matched events use one-to-one temporal IoU >= 0.5. "
        "event_iou gives the best overlap per truth before assignment. Timings exclude warm-up and synthesis.",
        "snrs_db": SNRS,
        "replay": {},
        "fresh": {},
    }
    references = [reference(name) for name in args.reference]
    if args.legacy:
        result["legacy"] = run(t8.t7.legacy(), checks, references[0]["legacy"] if references else None)
    for report in references:
        split = report["split"]
        if split in result["replay"]:
            parser.error(f"T8 重复输入 {split}")
        folder = t8.fixture(report["fixtures"]["t8"], 8)
        cases = t8.blind_cases(folder, t8.SEEDS[split])
        result["replay"][split] = dict(run(cases, checks, report["blind"]), folder=folder.name, seeds=t8.SEEDS[split])
    for name in args.t9:
        folder = t8.fixture(name, 9)
        path = folder / "voices.json"
        if path.resolve() != path:
            parser.error("合成语料清单路径不能重定向")
        manifest = json.loads(path.read_bytes())
        split = manifest["split"]
        if split not in SEEDS or split in result["fresh"]:
            parser.error(f"T9 未知或重复输入 {split}")
        cases = fresh_cases(folder, manifest, SEEDS[split])
        result["fresh"][split] = dict(run(cases, checks), folder=name, seed=SEEDS[split])
    if t8.detectors() != versions:
        raise ValueError("评测过程中检测器发生变化")
    target = Path(tempfile.mkdtemp(dir=DATA, prefix="t9-noise-")) / "paired.json"
    with target.open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(target)


if __name__ == "__main__":
    main()
