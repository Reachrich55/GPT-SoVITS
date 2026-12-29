"""Revision-bound T3 previews. Never serialize uploaded reference names, audio or embeddings."""

import tempfile
import wave
from pathlib import Path

import numpy as np

from . import forced, media, overlap, speaker
from .export import RATE


def _decode(paths, temp, cancel, progress):
    clips = []
    with tempfile.TemporaryDirectory(dir=temp, prefix="enroll-") as folder:
        for i, path in enumerate(paths):
            progress(i / len(paths), f"读取参考音 {i + 1}/{len(paths)}")
            dest = Path(folder) / f"reference-{i}.wav"
            try:
                info = media.prepare(path, dest, cancel=cancel)
                if not RATE <= info["frames"] <= 60 * RATE:
                    raise ValueError()
                with wave.open(str(dest), "rb") as wav:
                    clips.append(np.frombuffer(wav.readframes(info["frames"]), dtype="<i2"))
            except InterruptedError:
                raise
            except Exception:  # noqa: BLE001 - do not include private upload paths in diagnostics
                raise ValueError(f"第 {i + 1} 条参考音不可用，需 1 至 60 秒的独立音频") from None
    return clips


def assess(project, args, cancel, progress, paths, temp):
    kind = args["kind"]
    old = project.data["segments"]
    intervals = [(s["start"], s["end"]) for s in old]
    if kind == "speaker":
        robust = args.get("robust", False)
        adaptive = args.get("adaptive", False)
        enhanced = args.get("enhanced", False)
        slow = args.get("slow", False)
        speaker.validate_recheck(robust, adaptive, enhanced, slow)
        modes = {"robust": robust, "adaptive": adaptive, "enhanced": enhanced, "slow": slow}
        params = {"threshold": args["threshold"], "references": len(paths), **modes}
        clips = _decode(paths, temp, cancel, lambda f, m: progress(f * 0.1, m))
        results = speaker.verify(
            project.samples,
            intervals,
            references=clips,
            threshold=params["threshold"],
            details=True,
            **modes,
            cancel=cancel,
            progress=lambda f, m: progress(0.1 + f * 0.9, m),
        )
        for info in results:
            info["reference_count"] = len(paths)
            info["robust_enabled"] = robust
            info["adaptive_enabled"] = adaptive
            info["enhanced_enabled"] = enhanced
            info["slow_enabled"] = slow
    elif kind == "overlap":
        params = {}
        results = overlap.detect(project.samples, intervals, cancel=cancel, progress=progress)
    elif kind == "forced":
        if args.get("original_language") is not True or type(args.get("trim")) is not bool:
            raise ValueError("请确认训练文本为同语种原文")
        params = {"trim": args["trim"]}
        results = forced.align(project.samples, old, cancel=cancel, progress=progress, **params)
    else:
        raise ValueError("未知检测")

    rows, preview = [], []
    for row, info in zip(old, results, strict=True):
        if cancel.is_set():
            raise InterruptedError()
        start, end = info["start"], info["end"]
        changed = (start, end) != (row["start"], row["end"])
        if changed and (
            kind != "forced"
            or row.get("boundary_locked")
            or info["status"] != "ok"
            or not row["start"] <= start < end <= row["end"]
        ):
            raise ValueError("检测结果区间不匹配，已停止应用")
        new = {**row, kind + "_info": info}
        if changed:
            new.update(start=start, end=end, review="pending", boundary_locked=False)
        rows.append(new)
        preview.append({**info, "text": row["text"], "changed": changed})
    # An unavailable detector cannot erase a previous successful analysis.
    if not any(info["status"] == "ok" for info in results):
        rows = []
    return {
        "action": kind,
        "parameters": params,
        "checks": {},
        "replace": [s["id"] for s in rows],
        "rows": rows,
        "preview": preview,
    }
