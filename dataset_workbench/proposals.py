"""Generate immutable, revision-bound candidate edits without changing the current project."""

from . import alignment, asr, multilingual
from .project import _new_segment


def _aligned(project, params):
    if not project.data["cues"]:
        raise ValueError("当前工程没有字幕时间轴")
    candidates = alignment.align(project.data, project.samples, **params)
    rows, preview = [], []
    for old, result in zip(project.data["segments"], candidates, strict=True):
        new_interval = [result["start"], result["end"]]
        original = [old["start"], old["end"]]
        changed = not result["skipped"] and new_interval != original
        preview.append({**result, "before": original, "text": old["subtitle"], "changed": changed})
        if changed:
            rows.append(
                {
                    **old,
                    "start": result["start"],
                    "end": result["end"],
                    "review": "pending",
                    "clamped": result["clamped"],
                    "alignment": {**params, "reason": result["reason"]},
                }
            )
    return {
        "action": "align",
        "parameters": params,
        "checks": {"alignment": "done"},
        "replace": [s["id"] for s in rows],
        "rows": rows,
        "preview": preview,
    }


def _recognition(rows, samples, cancel, progress, engine):
    intervals = [(s["start"], s["end"]) for s in rows]
    language = rows[0]["language"]
    if engine == "sensevoice":
        results = multilingual.recognize(samples, intervals, language=language, cancel=cancel, progress=progress)
    elif engine == "paraformer" and language == "ZH":
        results = asr.recognize(samples, intervals, cancel=cancel, progress=progress)
    else:
        raise ValueError("请选择与音频语种相符的识别引擎")
    for row, item in zip(rows, results, strict=True):
        if (item["start"], item["end"]) != (row["start"], row["end"]):
            raise ValueError("识别结果区间不匹配，未采用本次候选")
        if item["status"] not in ("done", "not_run", "empty", "failed"):
            raise ValueError("识别结果状态无效")
        if item["status"] == "done" and not item["text"].strip():
            item = {**item, "status": "empty", "reason": "识别返回空文本"}
        row["asr_info"] = {**item, "language": language}
        row["asr"] = item["text"].strip() if item["status"] == "done" else None
        # A retry records a candidate. Only populate a blank, unedited draft.
        if not row["text"] and not row.get("text_edited") and row["asr"]:
            row.update(text=row["asr"], review="pending")


def _transcription(project, action, args, cancel, progress):
    old = project.data["segments"]
    params = {}
    checks = {}
    if action == "draft":
        if not project.can_draft():
            raise ValueError("请在无字幕的空白全轨工程中生成初稿。已有修订请逐句识别。")
        ref = old[0]
        recognize = args["recognize"]
        if type(recognize) is not bool:
            raise ValueError("请选择是否识别")
        params = {key: args[key] for key in ("threshold_db", "min_silence_ms", "max_seconds")}
        if not 1 <= params["max_seconds"] <= 60 or not 1 <= params["min_silence_ms"] <= 10000:
            raise ValueError("请将分段上限设为 1 至 60 秒，最短静音设为 1 至 10000 毫秒")
        intervals = alignment.segment(project.samples, **params)
        if not intervals:
            raise ValueError("未检测到超过阈值的区间。可降低阈值或手工标注，未运行 ASR。")
        rows = [_new_segment(ref["speaker"], ref["language"], start, end) for start, end in intervals]
        for s in rows:
            s["source"] = "silence_split"
        replace = [ref["id"]]
        checks["silence_split"] = "done"
        params["recognize"] = recognize
    elif action == "transcribe":
        rows = [dict(s) for s in old]
        replace = [s["id"] for s in rows]
        recognize = True
    else:
        ref = next((s for s in old if s["id"] == args["id"]), None)
        if not ref:
            raise ValueError("请选择有效的句子")
        if not 0 <= ref["start"] < ref["end"] <= len(project.samples):
            raise ValueError("请先修正本句切点")
        long_clip = ref["end"] - ref["start"] > 60 * 32000
        if long_clip or ref.get("asr_info", {}).get("model") == multilingual.MODEL:
            args = {"engine": "sensevoice", **args}
        if long_clip and args.get("engine") == "paraformer":
            raise ValueError("Paraformer 单句限 60 秒，请先拆分或使用多语种识别")
        rows = [dict(ref)]
        replace = [ref["id"]]
        recognize = True
    if cancel.is_set():
        raise InterruptedError()
    if recognize:
        engine = args.get(
            "engine", "sensevoice" if action == "transcribe" or rows[0]["language"] != "ZH" else "paraformer"
        )
        params["engine"] = engine
        groups = {}
        for row in rows:
            groups.setdefault(row["language"], []).append(row)
        for i, group in enumerate(groups.values()):
            _recognition(group, project.samples, cancel, lambda f, m, i=i: progress((i + f) / len(groups), m), engine)
    preview = []
    originals = {s["id"]: s for s in old}
    for s in rows:
        item = s.get("asr_info", {})
        preview.append(
            {
                "id": s["id"],
                "start": s["start"],
                "end": s["end"],
                "text": s["asr"] or "",
                "status": item.get("status", "not_run"),
                "reason": item.get("reason", "仅分段，未运行识别"),
                "model": item.get("model", ""),
                "elapsed_ms": item.get("elapsed_ms", 0),
                "language": s["language"],
                "chunks": item.get("chunk_count"),
                "preserved": s["id"] in originals
                and bool(originals[s["id"]]["text"] or originals[s["id"]].get("text_edited")),
            }
        )
    return {
        "action": action,
        "parameters": params,
        "checks": checks,
        "replace": replace,
        "rows": rows,
        "preview": preview,
    }


def propose(project, args, cancel, progress):
    action = args["kind"]
    if action == "align":
        return _aligned(project, {k: args[k] for k in ("offset_ms", "window_ms", "threshold_db")})
    if action in ("draft", "retry", "transcribe"):
        return _transcription(project, action, args, cancel, progress)
    raise ValueError("未知的处理类型")
