"""Offline T5 benchmark. Generate T3 voices with make_t3_voices.ps1 first.

From the repository root run
python -B -c "import runpy; runpy.run_path('tests/workbench/noise_benchmark.py', run_name='__main__')"
"""

import json
import time
import wave
from collections import Counter
from pathlib import Path

import numpy as np

from dataset_workbench.broadband import strong_broadband, weak_noise

DATA = Path(__file__).resolve().parents[2] / ".workbench-data" / "tests"
VOICES = ("zh", "yaoyao", "kangkang", "en")
SPLITS = {"development": (0, 1, 2), "held_out": (3, 4, 5)}
SNRS = (12, 15, 20, 25)
SEED = 59230


def _band(x, low, high):
    frequencies = np.fft.rfftfreq(len(x), 1 / 32000)
    return np.fft.irfft(np.fft.rfft(x) * ((frequencies >= low) & (frequencies <= high)), n=len(x))


def _mix(x, noise, snr):
    mixture = x + noise * (np.std(x) / np.std(noise)) * 10 ** (-snr / 20)
    return mixture / np.max(np.abs(mixture)) * 0.75


def _cases(voice, index):
    """Yield case name, target SNR, persistent-noise label, normalized audio."""
    with wave.open(str(DATA / f"t3-{voice}-{index}.wav"), "rb") as wav:
        if wav.getparams()[:3] != (1, 2, 32000):
            raise ValueError("请使用 32 kHz 单声道 PCM16 合成音色样本")
        raw = np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype(float)
    x = raw / np.max(np.abs(raw)) * 0.75
    t = np.arange(len(x)) / 32000
    # Use the same noise realization at each SNR for paired comparisons.
    rng = np.random.default_rng(SEED + 10 * VOICES.index(voice) + index)
    white = rng.standard_normal(len(x))
    frequencies = np.fft.rfftfreq(len(x), 1 / 32000)
    pink = np.fft.irfft(np.fft.rfft(white) / np.sqrt(np.maximum(frequencies, 60)), n=len(x))
    phone = _band(x, 300, 3400)
    band = _band(white, 300, 3400)
    low = _band(white, 100, 1800)
    frames = x[: len(x) // 320 * 320].reshape(-1, 320)
    continuous = frames[np.std(frames, axis=1) > 0.20 * np.std(x)].ravel()

    # The target is a persistent background. Synthetic fricatives are short bursts.
    yield "dry", None, False, raw / 32768
    yield "gain", None, False, x * (0.6 + 0.4 * np.cos(10 * t))
    yield "continuous_dry", None, False, continuous
    yield "phone_dry", None, False, phone
    yield "clipped", None, False, np.clip(x * 6, -1, 1)
    yield "second_voice", None, False, x + x[::-1] * 0.30
    yield "fricative", None, False, _mix(x, _band(white, 4000, 8500) * (t % 0.8 < 0.12), 10)
    # Diagnostics are reported separately. Their audibility and interpretation depend on the use case.
    yield "faint_white", 40, None, _mix(x, white, 40)
    yield "breath_proxy", 5, None, _mix(x, _band(white, 2000, 10000) * np.abs(x), 5)
    yield "intermittent", 15, None, _mix(x, white * (t % 0.9 < 0.25), 15)
    for snr in SNRS:
        yield "white", snr, True, _mix(x, white, snr)
        yield "pink", snr, True, _mix(x, pink, snr)
        yield "phone", snr, True, _mix(phone, band, snr)
        yield "low_band", snr, True, _mix(x, low, snr)
        yield "modulated", snr, True, _mix(x, white * (0.6 + 0.4 * np.sin(10 * t)), snr)
        yield "continuous", snr, True, _mix(continuous, band[: len(continuous)], snr)


def _summarize(rows):
    def matrix(key):
        counts = Counter()
        for row in rows:
            if row["target"] is None:
                continue
            actual, prediction = row["target"], row[key]
            counts[("t" if prediction == actual else "f") + ("p" if prediction else "n")] += 1
        return {label: counts[label] for label in ("tp", "fn", "fp", "tn")}

    summary = {"strong": matrix("strong"), "combined": matrix("combined")}
    for name, field in (("by_case", "case"), ("positive_by_snr", "snr_db")):
        groups = {}
        for row in rows:
            if field == "snr_db" and row["target"] is not True:
                continue
            group = groups.setdefault(str(row[field]), {"count": 0, "strong": 0, "combined": 0})
            group["count"] += 1
            group["strong"] += int(row["strong"])
            group["combined"] += int(row["combined"])
        summary[name] = groups
    return summary


def evaluate():
    result = {
        "seed": SEED,
        "numpy": np.__version__,
        "scripts": SPLITS,
        "target": "Persistent added noise. Null targets are diagnostics outside the confusion matrix.",
        "splits": {},
    }
    start = time.perf_counter()
    for split, indices in SPLITS.items():
        rows = []
        old_ms = extra_ms = 0
        for voice in VOICES:
            for index in indices:
                for case, snr, target, audio in _cases(voice, index):
                    samples = np.clip(np.rint(audio * 32768), -32768, 32767).astype(np.int16)
                    before = time.perf_counter()
                    strong = strong_broadband(samples)
                    middle = time.perf_counter()
                    hint = None if strong else weak_noise(samples)
                    after = time.perf_counter()
                    old_ms += 1000 * (middle - before)
                    extra_ms += 1000 * (after - middle)
                    rows.append(
                        {
                            "voice": voice,
                            "index": index,
                            "case": case,
                            "snr_db": snr,
                            "target": target,
                            "strong": strong,
                            "combined": strong or hint is not None,
                            "floor_relative_db": hint["value"] if hint else None,
                        }
                    )
        result["splits"][split] = {
            **_summarize(rows),
            "strong_ms": round(old_ms, 3),
            "extra_ms": round(extra_ms, 3),
            "rows": rows,
        }
    result["elapsed_seconds"] = round(time.perf_counter() - start, 3)
    return result


if __name__ == "__main__":
    report = evaluate()
    target = DATA / f"t5-noise-{time.time_ns()}.json"
    with target.open("x", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, allow_nan=False, indent=2)
    print(target, report["elapsed_seconds"], "s")
    for split, stats in report["splits"].items():
        print(split, {k: v for k, v in stats.items() if k != "rows"})
