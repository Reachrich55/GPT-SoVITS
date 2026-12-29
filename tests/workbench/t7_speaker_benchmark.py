"""Reproduce T6, then compare its robust verifier with T7 on fresh synthetic speech.

Run after freezing the candidate. --replay and --voices are directory names
under .workbench-data/tests, from make_t6_voices.ps1 and make_t7_voices.ps1.
"""

import argparse
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if __name__ == "__main__":
    sys.path[:0] = [str(ROOT), str(HERE)]

from dataset_workbench import speaker

if __package__:
    from . import t6_challenge as protocol
else:
    import t6_challenge as protocol

BASE = "9756a4db05cfedb0a2921b7e43620d7663069b5e"
BASE_SHA256 = "c52b2e9df1cbc26ef54aa640bc5ed6175099c18d51f7bb370010fef5fd26d120"
EXTRA = "speed93_12dB_600ms"
SEED_OFFSET = 70_000


def baseline(commit=BASE, digest=BASE_SHA256):
    """Use a pinned verifier with the same local CPU weights. No checkout or fetch."""
    source = subprocess.check_output(
        [
            "git",
            "--no-optional-locks",
            "--no-lazy-fetch",
            "show",
            commit + ":dataset_workbench/speaker.py",
        ],
        cwd=ROOT,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if hashlib.sha256(source).hexdigest() != digest:
        raise ValueError("声纹模块与已验收版本不一致")
    with tempfile.TemporaryDirectory(dir=protocol.DATA, prefix="t7-baseline-") as tmp:
        path = Path(tmp) / "speaker.py"
        path.write_bytes(source)
        spec = importlib.util.spec_from_file_location("dataset_workbench._speaker_baseline", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    module.MODEL_DIR = speaker.MODEL_DIR
    if (module.FILENAME, module.SHA256) != (speaker.FILENAME, speaker.SHA256):
        raise ValueError("两版声纹权重不一致")
    return module


def fixture(name, version):
    folder = protocol.DATA / name
    if not re.fullmatch(f"t{version}-voices-[0-9a-f]{{32}}", name) or folder.resolve() != folder:
        raise ValueError(f"请提供 T{version} 合成音频目录名")
    return folder


def extra_trial(dry, index):
    # Separate diagnostic. Reuse the white realization for each phrase.
    white = np.random.default_rng(protocol.SPEAKER_SEED + index).standard_normal(len(dry))
    scale = np.linalg.norm(dry.astype(float)) / np.linalg.norm(white)
    noisy = protocol.pcm(dry + white * scale * 10 ** (-12 / 20))
    changed = protocol.pcm(resample_poly(noisy.astype(np.float32), 100, 93))
    size = 600 * protocol.RATE // 1000
    start = (len(changed) - size) // 2
    return changed[start : start + size]


def blind_cases(folder):
    metadata = json.loads((folder / "voices.json").read_bytes())
    expected = {r["file"]: r["sha256"] for r in metadata["recordings"]}
    trials = []
    for n, label in enumerate(protocol.VOICES):
        for i in range(6):
            path = folder / f"{label}-{i}.wav"
            dry = protocol.read(path)
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected[path.name]:
                raise ValueError(f"合成样例发生变化 {path.name}")
            index = SEED_OFFSET + n * 6 + i
            trials.extend((label, case, x) for case, x in protocol.speaker_trials(dry, index))
            trials.append((label, EXTRA, extra_trial(dry, index)))
    return trials


def check(module, audio, intervals, refs, threshold, options=None):
    extra = options if options is not None else ({"adaptive": True} if module is speaker else {})
    start = time.perf_counter()
    rows = module.verify(
        audio,
        intervals,
        references=refs,
        threshold=threshold,
        cancel=threading.Event(),
        progress=lambda *_: None,
        details=True,
        robust=True,
        **extra,
    )
    elapsed = time.perf_counter() - start
    for span, row in zip(intervals, rows, strict=True):
        if (
            row["status"] != "ok"
            or (row["start"], row["end"]) != span
            or row["robust_status"] not in ("skipped", "unchanged", "adjusted", "guarded")
        ):
            raise ValueError(f"声纹未完成 {row['reason']}")
        if row["threshold"] != threshold or not np.isfinite([row["score"], row["raw_score"]]).all():
            raise ValueError("阈值或声纹分数无效")
        for prefix in ("", "raw_"):
            if row[prefix + "match"] != (row[prefix + "score"] >= threshold):
                raise ValueError("分数与判定不一致")
        if row["match"] != row["raw_match"] and not row["review_hint"]:
            raise ValueError("改判后缺少复听提示")
        if extra and row.get("adaptive_enabled") is not True:
            raise ValueError("T7 自适应复算未开启")
        if bool(row.get("enhanced_enabled")) != bool(extra.get("enhanced")):
            raise ValueError("T8 复算模式不一致")
        if bool(row.get("slow_enabled")) != bool(extra.get("slow")):
            raise ValueError("T9 极短句模式不一致")
        if row.get("adaptive_profile") == "slow" and (
            not row.get("slow_enabled")
            or row["raw_match"]
            or not row["match"]
            or row["score"] <= max(0.62 if row["robust_rates"] == [106, 107] else 0.60, threshold)
            or not row["review_hint"]
        ):
            raise ValueError("极短句复算未满足确认要求")
        if (row["robust_status"] == "guarded") != (row["raw_match"] and not row["match"]):
            raise ValueError("临界复核与原声判定不一致")
    return rows, elapsed


def count(c, same, row):
    c["target"] += int(same)
    c["non_target"] += int(not same)
    c["false_keep"] += int(not same and row["match"])
    c["false_exclude"] += int(same and not row["match"])
    c["review_hints"] += int(row["review_hint"])
    c["rechecked"] += int(row["robust_attempts"] > 0)
    c["adjusted"] += int(row["robust_status"] == "adjusted")
    c["extra_attempts"] += int(row["robust_attempts"])
    c["reference_attempts"] += int(row.get("adaptive_reference_attempts", 0))
    c["mixed_profile"] += int(row.get("adaptive_profile") == "mixed")
    if row.get("slow_enabled"):
        c["slow_adjusted"] += int(row["adaptive_profile"] == "slow")
        c["slow_attempts"] += row["slow_attempts"]


def paired(modules, refs, cases, options=None):
    before, after = modules
    options = options or {}
    audio = np.concatenate([x for _, _, x in cases])
    audio.flags.writeable = False
    intervals = list(pairwise(np.cumsum([0, *(len(x) for _, _, x in cases)]).tolist()))
    times = {name: [] for name in modules}
    metrics = {name: {} for name in modules}
    original = hashlib.sha256()
    worst = 0.0
    for threshold in protocol.THRESHOLDS:
        stats = {name: defaultdict(Counter) for name in modules}
        for target in protocol.VOICES:
            # Alternate first caller across all six enrollment/threshold combinations.
            order = (before, after) if len(times[before]) % 2 == 0 else (after, before)
            results = {}
            for version in order:
                rows, elapsed = check(
                    modules[version],
                    audio,
                    intervals,
                    refs[target],
                    threshold,
                    options.get(version),
                )
                results[version] = rows
                times[version].append(elapsed)
            for (label, case, _), old, new in zip(cases, results[before], results[after], strict=True):
                delta = abs(old["raw_score"] - new["raw_score"])
                if delta > 1e-6 or old["raw_match"] != new["raw_match"]:
                    raise ValueError("两版复算前的判定或分数不一致")
                worst = max(worst, delta)
                original.update(bytes([old["raw_match"]]))
                count(stats[before][case], label == target, old)
                count(stats[after][case], label == target, new)
                if new["robust_status"] == "guarded":
                    stats[after][case]["guarded"] += 1
                if old["match"] != new["match"]:
                    key = "corrected" if new["match"] == (label == target) else "regressed"
                    stats[after][case][key] += 1
        for version in modules:
            metrics[version][str(threshold)] = dict(stats[version])
    return {
        "comparisons_per_version": len(cases) * len(protocol.VOICES) * len(protocol.THRESHOLDS),
        "pcm_sha256": hashlib.sha256(audio).hexdigest(),
        "max_raw_score_delta": worst,
        "raw_decisions_sha256": original.hexdigest(),
        "seconds": {version: round(sum(t), 4) for version, t in times.items()},
        "calls_seconds": {version: [round(s, 4) for s in t] for version, t in times.items()},
        "metrics": metrics,
    }


def verify_replay(result, previous):
    if result["raw_decisions_sha256"] != previous["unadjusted_decisions_sha256"]:
        raise ValueError("T6 原判与原验收记录不一致")
    for threshold, cases in previous["speaker"].items():
        for case, expected in cases.items():
            observed = result["metrics"]["t6"][threshold][case]
            if any(observed.get(k) != v for k, v in expected.items()):
                raise ValueError(f"T6 未复现 {threshold} {case}")


def candidate_hashes():
    return {
        name: protocol.fingerprint(Path(speaker.__file__).with_name(name))
        for name in ("speaker.py", "speaker_adaptive.py")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", required=True)
    parser.add_argument("--voices", required=True)
    args = parser.parse_args()
    old, new = fixture(args.replay, 6), fixture(args.voices, 7)
    prior = json.loads((old / "t6.json").read_bytes())
    refs, replay, _, signature = protocol.corpus(old)
    if (
        signature != prior["protocol"]["pcm_sha256"]
        or protocol.fingerprint(protocol.__file__) != prior["protocol"]["challenge_sha256"]
    ):
        raise ValueError("T6 派生样本或生成脚本发生了变化")
    fresh = blind_cases(new)
    modules = {"t6": baseline(), "t7": speaker}
    source = candidate_hashes()
    # No held-out samples in warm-up. Each measured call still loads the model,
    # validates the weights and embeds both references before the queries.
    other = protocol.read(protocol.DATA / "t3-yaoyao-2.wav")
    warm = extra_trial(other, 12345)
    warmup = {}
    for name, module in modules.items():
        _, t = check(module, warm, [(0, len(warm))], refs["zh"], 0.55)
        warmup[name] = round(t, 4)
    report = {
        "protocol": {
            "synthetic": True,
            "device": "cpu",
            "replay": old.name,
            "voices": new.name,
            "baseline": BASE,
            "t6_sha256": BASE_SHA256,
            "t7_sha256": source,
            "weights_sha256": speaker.SHA256,
            "blind_seed": protocol.SPEAKER_SEED + SEED_OFFSET,
            "warmup_seconds_excluded": warmup,
            "separate_diagnostic": EXTRA,
        }
    }
    report["replay"] = paired(modules, refs, replay)
    verify_replay(report["replay"], prior["t6"])
    print("T6 样本、原判与复算计数复现通过，开始 T7 新台词盲测。", flush=True)
    report["blind"] = paired(modules, refs, fresh)
    if candidate_hashes() != source:
        raise ValueError("运行期间声纹模块发生变化，请重新评估")
    folder = Path(tempfile.mkdtemp(dir=protocol.DATA, prefix="t7-speaker-"))
    path = folder / "paired.json"
    with path.open("x", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2, allow_nan=False)
    print(path)


if __name__ == "__main__":
    main()
