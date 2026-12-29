"""Paired CPU noise evaluation. Validate the historical T7 results before the new blind set."""

import argparse
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if __name__ == "__main__":
    sys.path[:0] = [str(ROOT), str(HERE)]

from dataset_workbench import quality

if __package__:
    from . import t7_noise_benchmark as t7
else:
    import t7_noise_benchmark as t7

BASE = "8c75b97f78e0f4389e3dea2f91f031f5200a08ac"
NARROW_SHA = "3dd6977660d257346c61f13c90342d5e6150f8baaaa693a2b94ab1828182ad72"
T7_HASHES = {
    "dataset_workbench.broadband": "e0a0b3eb094c0fc2dd98620de5e8edea3aeb369c7f833f618f1283b74b71e9dc",
    "dataset_workbench.intermittent": "8711eefc00be3171fc064c97e27ae576ef1db1fc1ae190ee1a4e58d56af738a4",
    "dataset_workbench.breath": "50929c073f7b88a581440a8db5d51350d7641a7e7ff905c4cb1c5736ef28abfa",
    "dataset_workbench.quality": "301b77d481a1ec48fa39003f66613e6cd2af6b4065c078ea01499aa06cf148bd",
    "dataset_workbench.narrowband": NARROW_SHA,
}
T8_COMMIT = "5622ed310f6663b4a446105a0034a1654ee438d2"
T8_HASHES = {
    **T7_HASHES,
    "dataset_workbench.narrowband": "5deec60704f393e586ef99ba244af6bcf53ad8333e6f515295bb9bee15bb6693",
}
CONTROLS = {
    "controls",
    "extra_controls",
    "breath_proxy",
    "dry",
    "breath",
    "breath_rms",
    "tone_control",
    "sweep_control",
}
SEEDS = {"blind": (871391, 880641), "confirmation": (872391, 881641)}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def detectors():
    modules = (t7.broadband, t7.intermittent, quality, quality.breath, quality.narrowband)
    return {m.__name__: t7.T6["fingerprint"](m.__file__) for m in modules}


def frozen_quality(commit, expected):
    # Only broadband and intermittent are shared with the live detector.
    current = detectors()
    for key in ("dataset_workbench.broadband", "dataset_workbench.intermittent"):
        if current[key] != expected[key]:
            raise ValueError(f"共享检测模块已变化 {key}")
    with tempfile.TemporaryDirectory(dir=t7.DATA, prefix="noise-baseline-") as tmp:

        def historical(name):
            source = subprocess.check_output(
                ["git", "--no-optional-locks", "--no-lazy-fetch", "show", f"{commit}:dataset_workbench/{name}.py"],
                cwd=ROOT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if hashlib.sha256(source).hexdigest() != expected[f"dataset_workbench.{name}"]:
                raise ValueError(f"历史检测源码校验失败 {name}")
            path = Path(tmp) / f"{name}.py"
            path.write_bytes(source)
            return load(f"dataset_workbench._{name}_{commit[:8]}", path)

        prior = historical("quality")
        prior.breath = historical("breath")
        prior.narrowband = historical("narrowband")
    return prior.inspect_noise


def baseline(expected):
    if detectors()["dataset_workbench.quality"] != expected["dataset_workbench.quality"]:
        raise ValueError("共享质检模块与 T7 原报告不一致")
    return frozen_quality(BASE, expected)


def blind_cases(folder, seeds):
    # Give both T7's gate reconstruction and the T6 audio generator the same fresh seed.
    generator = load("_t8_cases", HERE / "t7_noise_benchmark.py")
    trials = load("_t8_trials", HERE / "t6_challenge.py")
    trials.NOISE_SEED, generator.SEED = seeds
    generator.T6 = vars(trials)
    yield from generator.phrases(folder, 6)


def inspect(check, audio, truth):
    start = time.perf_counter_ns()
    strong, weak, info = check(audio)
    elapsed = time.perf_counter_ns() - start
    if info["status"] != "ok":
        raise ValueError(info["reason"])
    spans = info["intervals"]
    row = {
        "alert": bool(strong or weak or spans),
        "narrow": "narrowband" in info["sources"],
        "breath": "breath_like" in info,
        "found": spans,
        "ns": elapsed,
    }
    if truth:
        row.update(t7.ORIGINAL["_location"](truth, spans))
    return row


def summary(rows, version, role):
    entries = [r[version] for r in rows]
    alerts = sum(r["alert"] for r in entries)
    out = {
        "alerts": alerts,
        "false_positives": alerts if role == "control" else None,
        "misses": len(rows) - alerts if role == "positive" else None,
        "narrow": sum(r["narrow"] for r in entries),
        "breath": sum(r["breath"] for r in entries),
        "ms": round(sum(r["ns"] for r in entries) / 1e6, 3),
    }
    # Clip-only controls and positives without annotated event ranges have no localization score.
    annotated = [r for r in rows if r["truth"]]
    if annotated:
        events = sum(len(r["truth"]) for r in annotated)
        proposals = sum(len(r[version]["found"]) for r in annotated)
        matches = sum(len(r[version]["matched"]) for r in annotated)
        out.update(
            events=events,
            proposals=proposals,
            matched=matches,
            localized=sum(bool(r[version]["matched"]) for r in annotated),
            precision=matches / proposals if proposals else None,
            recall=matches / events,
        )
    return out


def verify_history(rows, digest, prior):
    if digest != prior["pcm_sha256"] or len(rows) != prior["count"]:
        raise ValueError("历史合成样例数量或 PCM 摘要变化")
    for row, expected in zip(rows, prior["rows"], strict=True):
        old = row["t7"]
        actual = {"case": row["case"], "id": row["id"], "truth": row["truth"], "t7": old["alert"]}
        actual.update({k: v for k, v in old.items() if k not in ("ns", "alert")})
        if actual != {k: v for k, v in expected.items() if k != "t6"}:
            raise ValueError(f"T7 历史判定或区间未复现 {row['case']} {row['id']}")


def run(cases, checks, prior=None):
    rows, grouped = [], defaultdict(list)
    identity = hashlib.sha256()
    order = tuple(checks)
    for name, key, audio, truth in cases:
        identity.update(audio)
        audio.flags.writeable = False
        if not rows:
            for check in checks.values():
                check(audio)  # Unmeasured warm-up for each batch.
        row = {"case": name, "id": key, "truth": truth}
        for version in order if len(rows) % 2 == 0 else reversed(order):
            row[version] = inspect(checks[version], audio, truth)
        rows.append(row)
        grouped[name].append(row)
    digest = identity.hexdigest()
    if prior is not None:
        verify_history(rows, digest, prior)
    groups = {}
    for case, group in grouped.items():
        role = "control" if case in CONTROLS else "diagnostic" if case == "faint_white" else "positive"
        groups[case] = {"n": len(group), "role": role, **{v: summary(group, v, role) for v in checks}}
    return {
        "count": len(rows),
        "pcm_sha256": digest,
        "ms": {v: round(sum(r[v]["ns"] for r in rows) / 1e6, 3) for v in checks},
        "groups": groups,
        "rows": rows,
    }


def fixture(name, version):
    folder = t7.DATA / name
    if not re.fullmatch(rf"t{version}-voices-[a-f0-9]{{32}}", name) or folder.resolve() != folder:
        raise ValueError(f"请提供本地 T{version} 合成语料目录名")
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--t6", required=True)
    parser.add_argument("--t7", required=True)
    parser.add_argument("--t8", required=True)
    parser.add_argument("--reference", help="Optional archived T7 report name for exact historical replay")
    args = parser.parse_args()
    history = {}
    if args.reference:
        path = t7.DATA / args.reference
        if not re.fullmatch(r"t7-noise-[0-9]+\.json", args.reference) or path.resolve() != path:
            parser.error("请指定本地 T7 合成验收报告名")
        history = json.loads(path.read_bytes())
        if (args.t6, args.t7, T7_HASHES) != (history["t6"], history["t7"], history["detectors"]):
            parser.error("回放目录和源码须与 T7 原报告一致")
        if not all(history.get(key) for key in ("legacy", "replay", "fresh")):
            parser.error("T7 合成报告缺少回放组")
    # Keep the historical replay reproducible when run from a later stage.
    checks = {"t7": baseline(T7_HASHES), "t8": frozen_quality(T8_COMMIT, T8_HASHES)}
    result = {
        "synthetic": True,
        "fixtures": vars(args),
        "baseline_commit": BASE,
        "reference": args.reference,
        "detectors": {"t7": T7_HASHES, "t8": T8_HASHES},
        "metric": "Any noise flag per clip. On annotated clips, one-to-one temporal IoU >= 0.5 on merged intervals.",
        "legacy": run(t7.legacy(), checks, history.get("legacy")),
        "replay": run(t7.phrases(fixture(args.t6, 6), 4), checks, history.get("replay")),
        "fresh": run(t7.phrases(fixture(args.t7, 7), 6), checks, history.get("fresh")),
    }
    folder = fixture(args.t8, 8)
    split = json.loads((folder / "voices.json").read_bytes())["split"]
    result.update(split=split, seeds=SEEDS[split], blind=run(blind_cases(folder, SEEDS[split]), checks))
    target = Path(tempfile.mkdtemp(dir=t7.DATA, prefix="t8-noise-")) / "paired.json"
    with target.open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(target)


if __name__ == "__main__":
    main()
