"""Generate immutable, revision-bound candidate edits without changing the current project."""

from . import alignment, asr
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


def _recognition(rows, samples, cancel, progress):
    intervals = [(s["start"], s["end"]) for s in rows]
    results = asr.recognize(samples, intervals, cancel=cancel, progress=progress)
    for row, item in zip(rows, results, strict=True):
        if (item["start"], item["end"]) != (row["start"], row["end"]):
            raise ValueError("识别结果区间不匹配，未采用本次候选")
        if item["status"] not in ("done", "not_run", "empty", "failed"):
            raise ValueError("识别结果状态无效")
        if item["status"] == "done" and not item["text"].strip():
            item = {**item, "status": "empty", "reason": "识别返回空文本"}
        row["asr_info"] = item
        row["asr"] = item["text"].strip() if item["status"] == "done" else None
        # A retry records a candidate. Only populate a blank, unedited draft.
        if not row["text"] and not row.get("text_edited") and row["asr"]:
            row.update(text=row["asr"], review="pending")


def _status(rows):
    statuses = {s["asr_info"]["status"] for s in rows if s.get("asr_info")}
    if statuses & {"empty", "failed"}:
        return "failed"
    return "done" if "done" in statuses else "not_run"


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
        if recognize and ref["language"] != "ZH":
            raise ValueError("当前识别仅支持普通话，其他语种可仅用静音分段")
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
    else:
        ref = next((s for s in old if s["id"] == args["id"]), None)
        if not ref or ref["language"] != "ZH":
            raise ValueError("请选择普通话句子")
        if not 0 <= ref["start"] < ref["end"] <= len(project.samples):
            raise ValueError("请先修正本句切点")
        if ref["end"] - ref["start"] > 60 * 32000:
            raise ValueError("单句识别限 60 秒，请先拆分或用静音分段生成初稿")
        rows = [dict(ref)]
        replace = [ref["id"]]
        recognize = True
    if cancel.is_set():
        raise InterruptedError()
    if recognize:
        _recognition(rows, project.samples, cancel, progress)
    remaining = [s for s in old if s["id"] not in replace]
    checks["asr"] = _status(remaining + rows)
    preview = []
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
                "preserved": action == "retry" and bool(ref["text"] or ref.get("text_edited")),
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
    if action in ("draft", "retry"):
        return _transcription(project, action, args, cancel, progress)
    raise ValueError("未知的处理类型")
