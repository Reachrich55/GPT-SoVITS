"""Connect selected video / bitmap frames to subtitle events on the container timeline."""

import threading
from time import perf_counter

from . import ocr, subtitle_frames


def capability():
    decoder = subtitle_frames.capability()
    return ocr.capability() if decoder["available"] else decoder


def read(source, info, options, cancel=None, progress=None, *, audio_index=None):
    if not isinstance(options, dict) or options.get("kind") not in ("hard", "bitmap"):
        raise ValueError("请选择硬字幕视频轨或图形字幕轨")
    kind = options["kind"]
    tracks = info["video"] if kind == "hard" else [t for t in info["subtitles"] if t.get("bitmap")]
    index = options.get("index")
    track = next((t for t in tracks if type(index) is int and t["index"] == index), None)
    if not track:
        raise ValueError("所选轨道不支持当前 OCR 方式")
    region = options.get("region")
    if (
        not isinstance(region, (list, tuple))
        or len(region) != 4
        or any(type(n) is not int for n in region)
        or not 0 <= region[0] < region[2] <= 100
        or not 0 <= region[1] < region[3] <= 100
    ):
        raise ValueError("请用 0 到 100 的整数设置有效字幕区域")
    interval = options.get("interval_ms", 200)
    if type(interval) is not int or not 100 <= interval <= 2000:
        raise ValueError("OCR 抽帧间隔须在 100 到 2000 毫秒之间")
    started = perf_counter()
    cancel = cancel or threading.Event()
    position = 0.0

    def report(f, message):
        nonlocal position
        if cancel.is_set():
            raise InterruptedError()
        position = max(position, min(f, 1.0))
        if progress:
            progress(position, message)

    report(0, "准备字幕识别")
    if audio_index is None and len(info.get("audio", [])) == 1:
        audio_index = info["audio"][0]["index"]
    subtitle_frames.validate_audio(source, index=audio_index, cancel=cancel, progress=lambda f, m: report(0.1 * f, m))
    frames = subtitle_frames.frames(
        source,
        kind=kind,
        index=index,
        region=tuple(region),
        interval_ms=interval,
        cancel=cancel,
        progress=lambda f, m: report(0.1 + 0.9 * f, m),
    )
    try:
        rows = ocr.recognize(frames, cancel=cancel, progress=report)
    finally:
        if hasattr(frames, "close"):
            frames.close()
    report(1, "汇总 OCR 结果")
    if not rows:
        raise ValueError("未识别到文字。请调整字幕区域、缩短抽帧间隔或改用无字幕路径。")
    events = []
    for row in rows:
        a, b = row["start_ms"], row["end_ms"]
        confidence = row["confidence"]
        if type(a) is not int or type(b) is not int or a >= b or not 0 <= confidence <= 1:
            raise ValueError("OCR 返回无效时间或置信度，请重新预览")
        events.append(
            {
                "original_ms": [a, b],
                "text": " ".join(row["text"].splitlines()).strip(),
                "speaker": "",
                "raw_text": row["text"],
                "confidence": confidence,
                "frames": row.get("frames"),
            }
        )
    label = "画面硬字幕" if kind == "hard" else "图形字幕"
    sub = {**track, "name": f"{label} OCR #{index}", "kind": "ocr"}
    details = {
        "model": ocr.MODEL,
        "status": "done",
        "mode": kind,
        "index": index,
        "region": list(region),
        "interval_ms": interval if kind == "hard" else None,
        "seconds": round(perf_counter() - started, 3),
        "events": len(events),
    }
    return events, sub, details
