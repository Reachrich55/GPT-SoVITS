"""T6 paired benchmark. Run after make_t3_voices.ps1 from the repository root.

python -B -c "import runpy; runpy.run_path('tests/workbench/intermittent_benchmark.py', run_name='__main__')"
"""

import json
import runpy
import time
from collections import Counter
from pathlib import Path

import numpy as np

from dataset_workbench.broadband import strong_broadband, weak_noise
from dataset_workbench.intermittent import detect

# Reuse the exact T5 controls and noise realizations without running its report writer.
T5 = runpy.run_path(str(Path(__file__).with_name("noise_benchmark.py")))
RATE = 32000
SEED = 603824
LENGTHS_MS = (48, 80, 160, 240)
SNRS = (10, 15, 20, 25)


def _ranges(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2).tolist()


def _fixtures(voice, index):
    for name, snr, label, audio in T5["_cases"](voice, index):
        if name == "dry":
            x = audio / np.max(np.abs(audio)) * 0.75
            t = np.arange(len(x)) / RATE
        if name == "intermittent":
            yield "periodic", name, snr, audio, _ranges(t % 0.9 < 0.25)
        else:
            group = "diagnostic" if label is None else "persistent" if label else "controls"
            yield group, name, snr, audio, []

    # Pair all noise variants at the same irregular times, with new seeds per utterance.
    rng = np.random.default_rng(SEED + 10 * T5["VOICES"].index(voice) + index)
    edges = np.linspace(0, len(x), 5, dtype=int)
    gate = np.zeros_like(x)
    for left, right, ms in zip(edges[:-1], edges[1:], rng.permutation(LENGTHS_MS), strict=True):
        length = int(ms * 32)
        start = rng.integers(left + 640, right - length - 640)
        event = gate[start : start + length]
        event[:] = 1
        event[:128] = event[::-1][:128] = np.linspace(0.01, 1, 128)
    intervals = _ranges(gate > 0)
    white = rng.standard_normal(len(x))
    frequencies = np.fft.rfftfreq(len(x), 1 / RATE)
    pink = np.fft.irfft(np.fft.rfft(white) / np.sqrt(np.maximum(60, frequencies)), n=len(x))
    band, mix = T5["_band"], T5["_mix"]
    for name, noise in (
        ("white", white),
        ("pink", pink),
        ("wide_band", band(white, 300, 7800)),
        ("phone_band", band(white, 300, 3400)),
    ):
        for snr in SNRS:
            yield "irregular", name, snr, mix(x, noise * gate, snr), intervals

    # No added background. Include speech-like bursts, abrupt gain and quiet gaps.
    clicks = np.zeros_like(white)
    for start, _ in intervals:
        clicks[start : start + 160] = white[start : start + 160]
    for name, signal in (
        ("short_clicks", mix(x, clicks, 15)),
        ("fricative", mix(x, band(white, 4000, 8500) * gate, 10)),
        ("wide_fricative", mix(x, band(white, 4200, 13300) * gate, 15)),
        ("pause", x * (gate == 0)),
        ("gain_jump", x * (0.12 + 0.88 * gate)),
        ("tone", mix(x, np.sin(2 * np.pi * (440 * t + 300 * t**2)) * gate, 10)),
    ):
        yield "extra_controls", name, None, signal, []


def _location(truth, found):
    """One-to-one temporal IoU >= 0.5. Also retain sample-level intersection and union."""
    intersection = 0
    pairs = []
    for i, (a, b) in enumerate(truth):
        for j, (c, d) in enumerate(found):
            overlap = max(0, min(b, d) - max(a, c))
            intersection += overlap
            iou = overlap / (b - a + d - c - overlap)
            if iou >= 0.5:
                pairs.append((iou, i, j))
    matched, assigned = set(), set()
    for _, i, j in sorted(pairs, reverse=True):
        if i not in matched and j not in assigned:
            matched.add(i)
            assigned.add(j)
    return {
        "matched": sorted(matched),
        "intersection": intersection,
        "union": sum(b - a for a, b in truth + found) - intersection,
    }


def _summary(rows):
    result = {
        "count": len(rows),
        "t5": sum(r["t5"] for r in rows),
        "intermittent": sum(bool(r["found"]) for r in rows),
        "combined": sum(r["t5"] or bool(r["found"]) for r in rows),
    }
    if rows[0]["truth"]:
        result.update(
            events=sum(len(r["truth"]) for r in rows),
            proposals=sum(len(r["found"]) for r in rows),
            matches=sum(len(r["matched"]) for r in rows),
            localized_clips=sum(bool(r["matched"]) for r in rows),
            sample_iou=round(sum(r["intersection"] for r in rows) / sum(r["union"] for r in rows), 4),
        )
    return result


def _groups(rows, key):
    return {str(k): _summary([r for r in rows if r[key] == k]) for k in sorted({r[key] for r in rows})}


def _evaluate(indices):
    rows = []
    old_ms = extra_ms = 0
    for voice in T5["VOICES"]:
        for index in indices:
            for group, case, snr, audio, truth in _fixtures(voice, index):
                pcm = np.clip(np.rint(audio * 32768), -32768, 32767).astype(np.int16)
                start = time.perf_counter()
                old = strong_broadband(pcm) or weak_noise(pcm) is not None
                middle = time.perf_counter()
                result = detect(pcm)
                end = time.perf_counter()
                old_ms += (middle - start) * 1000
                extra_ms += (end - middle) * 1000
                found = result["intervals"] if result else []
                rows.append(
                    {
                        "voice": voice,
                        "index": index,
                        "group": group,
                        "case": case,
                        "snr": snr,
                        "t5": old,
                        "truth": truth,
                        "found": found,
                        **(_location(truth, found) if truth else {}),
                    }
                )
    irregular = [r for r in rows if r["group"] == "irregular"]
    lengths = Counter((b - a) // 32 for r in irregular for i, (a, b) in enumerate(r["truth"]) if i in r["matched"])
    return {
        "groups": _groups(rows, "group"),
        "irregular_by_case": _groups(irregular, "case"),
        "irregular_by_snr": _groups(irregular, "snr"),
        "matched_by_ms": {str(ms): lengths[ms] for ms in LENGTHS_MS},
        "t5_ms": round(old_ms, 2),
        "extra_ms": round(extra_ms, 2),
        "rows": rows,
    }


if __name__ == "__main__":
    started = time.perf_counter()
    report = {
        "seed": SEED,
        "numpy": np.__version__,
        "scripts": T5["SPLITS"],
        "snr": "Whole-clip dB including gaps. One event per duration per irregular clip.",
        "metric": "Clip hits count any flag. Event matches require one-to-one temporal IoU >= 0.5.",
        "labels": "Positive periodic, persistent, irregular. Negative controls and extra_controls. Exclude diagnostic.",
        "splits": {name: _evaluate(indices) for name, indices in T5["SPLITS"].items()},
    }
    report["seconds"] = round(time.perf_counter() - started, 3)
    destination = T5["DATA"] / f"t6-noise-{time.time_ns()}.json"
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, allow_nan=False, indent=2)
    print(destination, report["seconds"], "s")
    for split, stats in report["splits"].items():
        print(split, {k: v for k, v in stats.items() if k != "rows"})
