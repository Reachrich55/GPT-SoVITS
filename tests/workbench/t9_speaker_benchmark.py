"""Paired T8/T9 CPU trials. Use --focus for an isolated speed and latency check."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path[:0] = [str(HERE.parents[1]), str(HERE)]

if __package__:
    from . import t8_speaker_benchmark as t8
else:
    import t8_speaker_benchmark as t8

t7 = t8.t7
BASE = "5622ed310f6663b4a446105a0034a1654ee438d2"
SPEAKER = "81d7f45f6bb166c8c812d2ce6b3be4bcc04035ce16c15d1877c179a1f2f8429f"
SHARED = {
    "speaker_enhanced.py": "62a867c8bd04de995b1119faa17350adac0b205ffb0cc6443b361468c007a5be",
    "broadband.py": "e0a0b3eb094c0fc2dd98620de5e8edea3aeb369c7f833f618f1283b74b71e9dc",
    "speaker_adaptive.py": t8.ADAPTIVE,
}
OPTIONS = {"t8": t8.OPTIONS["t8"], "t9": {**t8.OPTIONS["t8"], "slow": True}}
SEEDS = {"blind": 915809, "confirmation": 917047}
RATES = (91, 94, 97)
CONDITIONS = (
    *((r, 9, 500) for r in RATES),
    (94, 6, 500),
    (94, 12, 500),
    (100, 9, 500),
    (106, 9, 500),
    (93, 12, 550),
)


def hashes():
    files = t8.hashes()
    if any(files[k] != v for k, v in SHARED.items()):
        raise ValueError("T8 共用模块发生变化")
    files["speaker_slow.py"] = t7.protocol.fingerprint(Path(t7.speaker.__file__).with_name("speaker_slow.py"))
    return files


def run(folder, generation, focus):
    split = json.loads((folder / "voices.json").read_bytes())["split"]
    if generation == 8:
        cases = t8.challenge(folder)
    else:
        cases = t8.challenge(folder, seeds=SEEDS, center_ms=500, conditions=CONDITIONS)
        if focus:
            cases = [case for case in cases if case[1] in {f"speed{r}_9dB_500ms" for r in RATES}]
    before = hashes()
    modules = {"t8": t7.baseline(BASE, SPEAKER), "t9": t7.speaker}
    refs = {v: [t7.protocol.read(t8.DATA / f"t3-{v}-{i}.wav") for i in (0, 1)] for v in t7.protocol.VOICES}
    warm = t7.extra_trial(t7.protocol.read(t8.DATA / "t3-yaoyao-2.wav"), 12345)
    for v, module in modules.items():
        t7.check(module, warm, [(0, len(warm))], refs["zh"], 0.55, OPTIONS[v])
    result = t7.paired(modules, refs, cases, OPTIONS)
    if before != hashes():
        raise ValueError("声纹评测期间代码发生变化")
    result.update(
        synthetic=True,
        device="cpu",
        baseline=BASE,
        old_sha256=SPEAKER,
        hashes=before,
        options=OPTIONS,
        fixture=folder.name,
        weights_sha256=t7.speaker.SHA256,
        split=split,
        focus=focus,
        seed=(t8.SEEDS if generation == 8 else SEEDS)[split],
    )
    path = Path(tempfile.mkdtemp(dir=t8.DATA, prefix="t9-speaker-")) / "paired.json"
    with path.open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(path.parent.name, result["fixture"], result["seconds"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--t8", nargs="+")
    group.add_argument("--t9", nargs="+")
    parser.add_argument("--focus", action="store_true")
    args = parser.parse_args()
    if args.t8 and args.focus:
        parser.error("--focus 只适用于 T9")
    generation = 8 if args.t8 else 9
    for name in args.t8 or args.t9:
        run(t7.fixture(name, generation), generation, args.focus)


if __name__ == "__main__":
    main()
