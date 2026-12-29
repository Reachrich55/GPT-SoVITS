"""Paired blind evaluation, not a calibration set. Run with --stage t5 first.

After freezing the candidate, rerun with --stage t6 and the same --voices name
printed by make_t6_voices.ps1. Each run creates one report beside its fixtures.
"""

import argparse
import hashlib
import inspect
import json
import re
import sys
import threading
import time
import wave
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dataset_workbench import broadband, speaker

DATA = Path(__file__).resolve().parents[2] / ".workbench-data" / "tests"
VOICES = ("zh", "yaoyao", "kangkang")
RATE = 32000
THRESHOLDS = (0.55, 0.62)
SPEAKER_SEED = 615073
NOISE_SEED = 628491


def read(path):
    if path.resolve() != path:
        raise ValueError("合成输入路径不能重定向")
    with wave.open(str(path)) as src:
        if src.getparams()[:3] != (1, 2, RATE):
            raise ValueError(f"合成样例格式错误 {path.name}")
        audio = np.frombuffer(src.readframes(src.getnframes()), "<i2")
        if len(audio) != src.getnframes() or len(audio) < RATE or not np.any(audio):
            raise ValueError(f"无效或不完整的合成样例 {path.name}")
        return audio


def pcm(samples):
    return np.rint(samples).clip(-32768, 32767).astype("<i2")


def speaker_trials(audio, index):
    """T5 order: add white noise, change playback rate (pitch too), crop the center."""
    yield "dry", audio
    white = np.random.default_rng(SPEAKER_SEED + index).standard_normal(len(audio))
    scale = np.linalg.norm(audio.astype(float)) / np.linalg.norm(white)
    for percent, snr, ms in ((105, 20, 750), (97, 15, 650), (104, 15, 650)):
        noisy = pcm(audio + white * scale * 10 ** (-snr / 20))
        changed = pcm(resample_poly(noisy.astype(np.float32), 100, percent))
        size = ms * RATE // 1000
        offset = (len(changed) - size) // 2
        yield f"speed{percent}_{snr}dB_{ms}ms", changed[offset : offset + size]


def noise_trials(audio, index):
    """One control per utterance. Use the same bursts at every whole-clip SNR."""
    yield "dry", None, audio
    rng = np.random.default_rng(NOISE_SEED + index)
    white = rng.standard_normal(len(audio))
    start = rng.integers(0, len(audio) - RATE // 4 + 1)
    single = np.zeros_like(white)
    single[start : start + RATE // 4] = 1
    bursts = np.zeros_like(white)
    pos = rng.integers(0, RATE // 3)
    while pos < len(audio):
        stop = pos + rng.integers(120, 281) * 32
        bursts[pos:stop] = 1
        pos = stop + rng.integers(260, 551) * 32
    frequencies = np.fft.rfftfreq(len(audio), 1 / RATE)
    narrow = np.fft.irfft(np.fft.rfft(white) * ((frequencies >= 900) & (frequencies < 1500)), n=len(audio))
    for case, added in (("single_250ms", single * white), ("random", bursts * white), ("narrow", bursts * narrow)):
        scaled = added * (np.std(audio) / np.std(added))
        for snr in (10, 15, 20):
            mix = audio + scaled * 10 ** (-snr / 20)
            # One common gain preserves SNR without introducing clipping.
            yield case, snr, pcm(mix * min(1.0, 32767 / np.abs(mix).max()))


def corpus(folder):
    references = {label: [read(DATA / f"t3-{label}-{i}.wav") for i in (0, 1)] for label in VOICES}
    identity = hashlib.sha256()
    for clips in references.values():
        for clip in clips:
            identity.update(clip)
    voice_cases, noise_cases = [], []
    for label in VOICES:
        for i in range(4):
            audio = read(folder / f"{label}-{i}.wav")
            index = VOICES.index(label) * 4 + i
            voice_cases.extend((label, name, clip) for name, clip in speaker_trials(audio, index))
            noise_cases.extend(noise_trials(audio, index))
    for a, b, clip in voice_cases + noise_cases:
        identity.update(f"{a}/{b}/{len(clip)}:".encode())
        identity.update(clip)
    return references, voice_cases, noise_cases, identity.hexdigest()


def evaluate_speakers(references, cases, robust):
    samples = np.concatenate([x for _, _, x in cases])
    boundaries = np.cumsum([0, *(len(x) for _, _, x in cases)]).tolist()
    intervals = list(pairwise(boundaries))
    results = {}
    raw_decisions = hashlib.sha256()
    # T5 predates the optional robust keyword. Require the actual new API for T6.
    options = {"robust": robust} if robust or "robust" in inspect.signature(speaker.verify).parameters else {}
    for threshold in THRESHOLDS:
        counts = defaultdict(Counter)
        for target, clips in references.items():
            rows = speaker.verify(
                samples,
                intervals,
                references=clips,
                threshold=threshold,
                details=True,
                cancel=threading.Event(),
                progress=lambda *_: None,
                **options,
            )
            for (label, name, _), row, span in zip(cases, rows, intervals, strict=True):
                if row["status"] != "ok" or (row["start"], row["end"]) != span or not np.isfinite(row["score"]):
                    raise ValueError(f"声纹未完成 {row['reason']}")
                same = label == target
                hit = row["match"]
                if type(hit) is not bool or row["threshold"] != threshold:
                    raise ValueError("声纹判定或阈值无效")
                if robust and row["robust_status"] not in ("skipped", "adjusted", "unchanged"):
                    raise ValueError(row["robust_reason"])
                raw_decisions.update(bytes([row["raw_match"] if robust else hit]))
                c = counts[name]
                c["target"] += int(same)
                c["non_target"] += int(not same)
                c["false_keep"] += int(not same and hit)
                c["false_exclude"] += int(same and not hit)
                c["review_hints"] += int(row["review_hint"])
                if robust:
                    c["rechecked"] += int(row["robust_attempts"] > 0)
                    c["adjusted"] += int(row["robust_status"] == "adjusted")
        results[str(threshold)] = dict(counts)
    return results, raw_decisions.hexdigest()


def evaluate_noise(cases, detect):
    matrix = Counter(tp=0, tn=0, fp=0, fn=0)
    by_case, by_snr = defaultdict(Counter), defaultdict(Counter)
    for name, snr, samples in cases:
        strong = broadband.strong_broadband(samples)
        prior = strong or broadband.weak_noise(samples) is not None
        new = detect(samples) if detect else None
        if new is not None and not isinstance(new, dict):
            raise ValueError("间歇噪声检测结果格式错误")
        hit = prior or new is not None
        positive = snr is not None
        matrix[("t" if hit == positive else "f") + ("p" if hit else "n")] += 1
        groups = [by_case[name]]
        if positive:
            groups.append(by_snr[str(snr)])
        for c in groups:
            c["n"] += 1
            c["t5_alerts"] += int(prior)
            c["intermittent"] += int(new is not None)
            c["union"] += int(hit)
    return {"matrix": matrix, "by_case": dict(by_case), "by_snr": dict(by_snr)}


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voices", required=True)
    parser.add_argument("--stage", choices=("t5", "t6"), required=True)
    args = parser.parse_args()
    folder = DATA / args.voices
    if not re.fullmatch("t6-voices-[0-9a-f]{32}", args.voices) or folder.resolve() != folder:
        parser.error("请提供 make_t6_voices.ps1 生成的目录名")
    target = folder / f"{args.stage}.json"
    if target.exists() or target.is_symlink():
        parser.error("已有对应报告，请保留原报告")
    refs, voice_cases, noise_cases, signature = corpus(folder)
    protocol = {
        "synthetic": True,
        "voices": list(VOICES),
        "phrases_per_voice": 4,
        "thresholds": list(THRESHOLDS),
        "speaker_seed": SPEAKER_SEED,
        "noise_seed": NOISE_SEED,
        "challenge_sha256": fingerprint(__file__),
        "pcm_sha256": signature,
    }
    candidate = args.stage == "t6"
    report = {"protocol": protocol}
    detect = None
    if candidate:
        baseline = folder / "t5.json"
        if baseline.resolve() != baseline:
            raise ValueError("基准路径不能重定向")
        previous = json.loads(baseline.read_bytes())
        if previous["protocol"] != protocol:
            raise ValueError("评估协议或音频不一致，不能成对比较")
        report["t5"] = previous["t5"]
        from dataset_workbench import intermittent

        detect = intermittent.detect
    modules = [speaker, broadband] + ([intermittent] if candidate else [])
    files = {m.__name__: fingerprint(m.__file__) for m in modules}
    start = time.perf_counter()
    voices, original = evaluate_speakers(refs, voice_cases, candidate)
    if candidate and original != report["t5"]["unadjusted_decisions_sha256"]:
        raise ValueError("原声判定与基线不一致，不能成对比较")
    mid = time.perf_counter()
    noise = evaluate_noise(noise_cases, detect)
    end = time.perf_counter()
    if files != {m.__name__: fingerprint(m.__file__) for m in modules}:
        raise ValueError("评估中算法文件有变，请重新运行")
    report[args.stage] = {
        "implementation_sha256": files,
        "unadjusted_decisions_sha256": original,
        "speaker_seconds": round(mid - start, 3),
        "noise_seconds": round(end - mid, 3),
        "speaker": voices,
        "noise": noise,
    }
    with target.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(target)


if __name__ == "__main__":
    main()
