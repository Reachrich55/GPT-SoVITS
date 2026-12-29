"""Sample-based, model-free checks for a 32 kHz PCM16 master."""

import math

import numpy as np

from . import breath, intermittent, narrowband, review
from .broadband import strong_broadband, weak_noise
from .export import RATE, field_errors

DEFAULT_THRESHOLDS = {
    "low_dbfs": -45.0,
    "min_ms": 300,
    "max_ms": 15_000,
    "clip_samples": 1,
    "edge_silence_ms": 700,
}
_SAMPLES_PER_MS = RATE // 1000


def _flag(segment, kind, reason, value, threshold, interval=None, *, intervals=None):
    start, end = interval or (segment["start"], segment["end"])
    flag = {"type": kind, "reason": reason, "value": value, "threshold": threshold, "start": start, "end": end}
    if intervals:
        # One sentence-level warning. The outer bounds only enclose the disjoint hits.
        flag.update(scope="intervals", intervals=intervals, start=intervals[0][0], end=intervals[-1][1])
    segment["flags"].append(flag)


def _check_audio(segment, samples, limits, broadband_cache):
    start, end = segment["start"], segment["end"]
    peak = clipped = 0
    energy = 0.0
    first, last = end, start
    # Bound scratch memory even when a long unannotated track is a single segment.
    chunk = 512 * 1024
    for pos in range(start, end, chunk):
        block = samples[pos : min(pos + chunk, end)]
        lo, hi = int(block.min()), int(block.max())
        if lo == hi == 0:
            continue
        peak = max(peak, -lo, hi)  # negate after widening: abs(int16(-32768)) overflows
        if lo == -32768:
            clipped += int(np.count_nonzero(block == -32768))
        if hi == 32767:
            clipped += int(np.count_nonzero(block == 32767))
        energy += float(np.square(block, dtype=np.float64).sum())
        if first == end:
            first = pos + int(np.argmax(block != 0))
        last = pos + len(block) - int(np.argmax(block[::-1] != 0))

    db = 10 * math.log10(energy / ((end - start) * 32768**2)) if peak else None
    segment["metrics"] = {"rms_dbfs": db, "peak": peak, "clipped_samples": clipped}
    if not peak:
        segment["intermittent_info"] = {"status": "not_run", "reason": "静音段跳过间歇噪声检测", "intervals": []}
        _flag(segment, "silence", f"全段静音，{end - start} 个采样点均为 0", 0, 0)
        return
    low = limits["low_dbfs"]
    if db < low:
        _flag(segment, "low_level", f"极低电平，RMS 为 {db:.2f} dBFS，低于 {low:g} dBFS", db, low)
    count = limits["clip_samples"]
    if clipped >= count:
        _flag(segment, "clipping", f"疑似削波，{clipped} 个采样点达到 PCM16 满幅，阈值 {count} 点", clipped, count)
    if (start, end) not in broadband_cache:
        broadband_cache[start, end] = inspect_noise(samples[start:end], start)
    strong, hint, noise = broadband_cache[start, end]
    if strong:
        _flag(segment, "broadband", "疑似强宽带噪声，至少一半有效抽样窗呈宽频平坦谱，请试听核对", True, "≥50%")
    elif hint:
        segment["metrics"]["noise_floor_dbfs"] = hint["floor_dbfs"]
        _flag(segment, "weak_noise", hint["reason"], hint["value"], hint["threshold"])
    segment["intermittent_info"] = noise
    for kind, item in noise.get("sources", {}).items():
        _flag(segment, kind, item["reason"], item["value"], item["threshold"], intervals=item["intervals"])
    limit = limits["edge_silence_ms"]
    for label, a, b in (("句首", start, first), ("句尾", last, end)):
        ms = (b - a) / _SAMPLES_PER_MS
        if ms >= limit:
            _flag(segment, "edge_silence", f"{label}连续静音 {ms:g} ms，阈值 {limit:g} ms", ms, limit, (a, b))


def _on_master(result, start):
    return {**result, "intervals": [[start + a, start + b] for a, b in result["intervals"]]}


def _union(sources):
    """Merge only for playback. The flags retain disjoint per-detector evidence."""
    spans = []
    for a, b in sorted(span for entry in sources.values() for span in entry["intervals"]):
        if spans and a <= spans[-1][1]:
            spans[-1][1] = max(b, spans[-1][1])
        else:
            spans.append([a, b])
    return spans


def inspect_noise(audio, start=0):
    """Run the model-free checks once for this immutable PCM16 master interval."""
    strong = strong_broadband(audio)
    hint = None if strong else weak_noise(audio)
    if not intermittent.MIN_SAMPLES <= len(audio) <= intermittent.MAX_SAMPLES:
        reason = "片段过短" if len(audio) < intermittent.MIN_SAMPLES else "请先分段"
        return strong, hint, {"status": "not_run", "reason": "间歇噪声未检查，" + reason, "intervals": []}
    broad = intermittent.detect(audio)
    narrow = narrowband.detect(audio)
    sources = {}
    info = {"status": "ok", "sources": sources}
    guard = breath.coupled(audio) if not strong and (hint or broad) else None
    if guard:
        # Keep the original indications available for audit. The narrowband
        # detector is independent and cannot be suppressed by this decision.
        info["breath_like"] = {**guard, "weak_noise": hint, "intermittent": _on_master(broad, start) if broad else None}
        hint = None
    elif broad:
        sources["intermittent"] = _on_master(broad, start)
    if narrow:
        sources["narrowband"] = _on_master(narrow, start)

    spans = _union(sources)
    info.update(intervals=spans, duration_samples=sum(b - a for a, b in spans))
    if sources:
        info["reason"] = "。".join(s["reason"] for s in sources.values())
        if len(sources) == 1:
            item = next(iter(sources.values()))
            info.update(value=item["value"], threshold=item["threshold"])
    return strong, hint, info


def _check_overlaps(segments):
    """Intersect each sentence with the union of timeline ranges covered at least twice."""
    ordered = sorted(segments, key=lambda s: s["start"])
    runs = []
    furthest = 0
    for segment in ordered:
        start, end = segment["start"], segment["end"]
        if start < furthest:
            stop = min(end, furthest)
            if runs and start <= runs[-1][1]:
                runs[-1] = runs[-1][0], max(runs[-1][1], stop)
            else:
                runs.append((start, stop))
        furthest = max(furthest, end)

    # A single shared run suffices even if many subtitles have identical timestamps.
    cursor = 0
    for segment in ordered:
        start, end = segment["start"], segment["end"]
        while cursor < len(runs) and runs[cursor][1] <= start:
            cursor += 1
        i = cursor
        while i < len(runs) and runs[i][0] < end:
            a, b = max(start, runs[i][0]), min(end, runs[i][1])
            reason = f"时间轴与其他句子重叠 {b - a} 帧，区间 [{a}, {b})"
            _flag(segment, "overlap", reason, b - a, 0, (a, b))
            i += 1


def analyze(project: dict, samples: np.ndarray, *, broadband_cache=None) -> None:
    """Refresh flags and metrics in place. Preserve manual decisions, source data and order."""
    if samples.ndim != 1 or samples.dtype != np.int16:
        raise ValueError("质检需要单声道 PCM16 母带")
    limits = {**DEFAULT_THRESHOLDS, **project.get("thresholds", {})}
    if (
        any(type(v) not in (int, float) or not math.isfinite(v) for v in limits.values())
        or not 0 <= limits["min_ms"] < limits["max_ms"]
        or limits["edge_silence_ms"] <= 0
        or limits["low_dbfs"] > 0
        or type(limits["clip_samples"]) is not int
        or limits["clip_samples"] < 1
    ):
        raise ValueError("质检阈值无效，请检查时长范围、静音长度、低电平和满幅样本数")

    if broadband_cache is None:
        broadband_cache = {}
    valid = []
    for segment in project["segments"]:
        segment["flags"] = []
        segment["metrics"] = {}
        segment["intermittent_info"] = {"status": "not_run", "reason": "切点无效，未检查间歇噪声", "intervals": []}
        start, end = segment["start"], segment["end"]
        text = segment.get("text")
        confidence = segment.get("ocr_confidence")
        if confidence is not None and confidence < review.OCR_MIN and not segment.get("ocr_replaced"):
            _flag(segment, "ocr_low", f"OCR 置信度 {confidence:.1%}，请核对字幕", confidence, review.OCR_MIN)
        result = segment.get("asr_info")
        if result:
            status = result["status"]
            if (start, end) != (result["start"], result["end"]) or segment["language"] != result.get("language", "ZH"):
                _flag(segment, "asr_stale", "识别时的切点或语种与当前不同，请重新核对", status, "当前区间")
            elif status != "done":
                label = {"not_run": "识别未运行", "empty": "识别为空", "failed": "识别失败"}[status]
                _flag(segment, "asr_" + status, f"{label}，{result['reason']}", status, "done")
            elif text and segment.get("asr") and text.strip() != segment["asr"]:
                _flag(segment, "asr_diff", "校订文和识别文不同，已保留校订文，请试听核对", status, "文本一致")
        for key, title in (("forced", "强制对齐"), ("speaker", "声纹"), ("overlap", "串音")):
            info = segment.get(key + "_info")
            if info and info["status"] != "ok":
                _flag(segment, key + "_unavailable", title + "无结果，" + info["reason"], info["status"], "ok")
        voice = segment.get("speaker_info", {})
        if voice.get("status") == "ok" and not voice["match"]:
            _flag(
                segment,
                "speaker_low",
                f"声纹相似度 {voice['score']:.3f} 低于 {voice['threshold']:g}，请试听核对角色",
                voice["score"],
                voice["threshold"],
            )
        if voice.get("status") == "ok" and voice.get("review_hint"):
            _flag(
                segment,
                "speaker_hint",
                "声纹需复听，" + "。".join(voice["warnings"]),
                voice["warning_codes"],
                "参考音一致且判定明确",
            )
        if segment.get("music_info", {}).get("status") == "present":
            _flag(segment, "residual_music", "人工听审标记了残余音乐", "present", "absent")
        speech = segment.get("overlap_info", {})
        if speech.get("status") == "ok":
            for a, b in speech["intervals"]:
                _flag(
                    segment,
                    "simultaneous",
                    f"疑似多人同时发声 [{a}, {b})，{(b - a) / RATE:.3f} 秒",
                    b - a,
                    speech["min_samples"],
                    (a, b),
                )
            if speech["turn_hint"]:
                _flag(segment, "turn", "可能有说话人交替，请试听核对", True, False)
        for field, error in field_errors(segment).items():
            if field == "text" and (not isinstance(text, str) or not text.strip()):
                reason = "翻译仅供参考，请录入原语台词" if segment.get("reference_only") else "训练文本为空，请录入台词"
                _flag(segment, "empty_text", reason, 0, 1)
            else:
                _flag(segment, "invalid_field", error, field, "有效的训练清单字段")

        if segment.get("clamped"):
            original = segment.get("original_samples")
            if original and segment.get("alignment"):
                shift = segment["alignment"]["offset_ms"] * _SAMPLES_PER_MS
                original = [sample + shift for sample in original]
            source = f"原始区间 [{original[0]}, {original[1]})" if original else "原始区间"
            reason = f"{source} 越界，当前区间为 [{start}, {end})，请核对切点"
            _flag(segment, "clamped", reason, original, [0, len(samples)])
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(samples):
            reason = f"非法时长或越界，[{start}, {end}) 必须满足 0 ≤ 起点 < 终点 ≤ {len(samples)}，单位为整帧"
            _flag(segment, "invalid_duration", reason, [start, end], [0, len(samples)])
            continue
        valid.append(segment)
        ms = (end - start) / _SAMPLES_PER_MS
        low, high = limits["min_ms"], limits["max_ms"]
        if ms < low:
            _flag(segment, "short", f"时长 {ms:g} ms，短于 {low:g} ms", ms, low)
        if ms > high:
            _flag(segment, "long", f"时长 {ms:g} ms，长于 {high:g} ms", ms, high)
        _check_audio(segment, samples, limits, broadband_cache)
    _check_overlaps(valid)
    for segment in project["segments"]:
        segment["risk"] = review.score(segment)
