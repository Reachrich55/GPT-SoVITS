"""Model-free timing proposals. RMS activity alone does not identify speech."""

import numpy as np

from .export import RATE

_MS = RATE // 1000
_FRAME = 10 * _MS


def _validate(samples, threshold_db):
    if not isinstance(samples, np.ndarray) or samples.ndim != 1 or samples.dtype != np.int16:
        raise ValueError("需要 32 kHz 单声道 PCM16 母带")
    if type(threshold_db) not in (float, int) or not -100 <= threshold_db <= 0:
        raise ValueError("静音阈值应为 -100 至 0 dBFS")


def _activity(samples, threshold_db):
    """Use mean square for RMS comparisons. No frame rounding or zero padding at EOF."""
    count, tail = divmod(len(samples), _FRAME)
    power = np.empty(count + bool(tail), dtype=np.float64)
    blocks = samples[: count * _FRAME].reshape(count, _FRAME)
    # Cast while multiplying, without materializing a float64 copy of the whole master.
    power[:count] = np.einsum("ij,ij->i", blocks, blocks, dtype=np.float64) / _FRAME
    if tail:
        power[-1] = np.square(samples[-tail:], dtype=np.float64).mean()
    active = power >= 32768**2 * 10 ** (threshold_db / 10)
    edges = np.flatnonzero(np.diff(active, prepend=False, append=False)) * _FRAME
    starts, ends = edges[::2], edges[1::2]
    if ends.size:
        ends[-1] = min(ends[-1], len(samples))
        # Resolve digital silence inside transition blocks without moving the two file edges.
        for i in np.flatnonzero((starts > 0) & (samples[starts] == 0)):
            starts[i] += np.argmax(samples[starts[i] : starts[i] + _FRAME] != 0)
        for i in np.flatnonzero((ends < len(samples)) & (samples[ends - 1] == 0)):
            ends[i] -= np.argmax(samples[ends[i] - _FRAME : ends[i]][::-1] != 0)
    return power, starts, ends


def _cut(power, start, end, limit):
    """Prefer a local energy minimum near the cap, leaving a useful final chunk."""
    earliest = start + limit * 3 // 4
    latest = min(start + limit, end - min(limit // 4, RATE // 2))
    # Consider cuts at the centers of actual analysis blocks, never beyond the cap.
    first = (earliest + _FRAME // 2 - 1) // _FRAME
    stop = (latest + _FRAME // 2) // _FRAME
    region = power[first:stop]
    if not region.size or region.min() == region.max():
        return latest
    index = stop - 1 - int(np.argmin(region[::-1]))
    return index * _FRAME + _FRAME // 2


def segment(
    samples: np.ndarray, *, threshold_db: float = -42, min_silence_ms: int = 350, max_seconds: int = 15
) -> list[tuple[int, int]]:
    """Return half-open energy candidates, joining short pauses, without altering the audio."""
    _validate(samples, threshold_db)
    if type(min_silence_ms) is not int or min_silence_ms < 1 or type(max_seconds) is not int or max_seconds < 1:
        raise ValueError("最短静音毫秒数和最长分段秒数必须是正整数")
    power, starts, ends = _activity(samples, threshold_db)
    if not starts.size:
        return []
    limit = max_seconds * RATE
    pause = min(min_silence_ms * _MS, limit)
    breaks = np.flatnonzero(starts[1:] - ends[:-1] >= pause)
    result = []
    for left, right in zip(starts[np.r_[0, breaks + 1]], ends[np.r_[breaks, len(ends) - 1]]):
        start, end = int(left), int(right)
        while end - start > limit:
            cut = _cut(power, start, end, limit)
            # A requested pause longer than the duration cap can span an entire
            # forced chunk. Never send a silence-only candidate to recognition.
            first = int(np.searchsorted(ends, start, side="right"))
            if starts[first] < cut:
                result.append((start, cut))
            start = cut
        result.append((start, end))
    return result


def _shift(row, shift, size):
    candidate = {
        "id": row["id"],
        "start": row["start"],
        "end": row["end"],
        "clamped": bool(row.get("clamped")),
        "skipped": True,
        "reason": "",
    }
    original = row.get("original_samples")
    if row.get("boundary_locked") or row.get("source", "subtitle") != "subtitle":
        candidate["reason"] = "保留人工切点或非字幕区间"
    elif not isinstance(original, (list, tuple)) or len(original) != 2 or any(type(p) is not int for p in original):
        candidate["reason"] = "缺少导入时的原始采样点，请手工校准"
    else:
        # Import already compensates track PTS and the external subtitle offset.
        start, end = (p + shift for p in original)
        left, right = max(0, start), min(size, end)
        if left >= right:
            candidate["reason"] = "偏移后越界或区间为空，保留当前切点，请手工校准"
        else:
            clipped = (start, end) != (left, right)
            candidate.update(start=left, end=right, clamped=clipped, skipped=False)
            if clipped:
                candidate["reason"] = "已限制越界切点；"
    return candidate


def _protect_neighbors(rows, candidates):
    """A shift may not move a subtitle into or across an immovable neighbor."""
    order = sorted(range(len(rows)), key=lambda i: (rows[i]["start"], rows[i]["end"]))
    # Mirror the same sweep to protect both sides. A blocked cue becomes a new barrier.
    for indices, side, other, sign in ((order, "start", "end", 1), (reversed(order), "end", "start", -1)):
        barrier = None
        for i in indices:
            item, row = candidates[i], rows[i]
            if not item["skipped"] and barrier is not None and sign * item[side] < barrier:
                item.update(
                    start=row["start"],
                    end=row["end"],
                    clamped=bool(row.get("clamped")),
                    skipped=True,
                    reason="偏移会越过或重叠固定邻句，保留当前切点",
                )
            if item["skipped"] and item["start"] < item["end"]:
                edge = sign * item[other]
                barrier = edge if barrier is None else max(edge, barrier)


def _snap(item, starts, ends, window, size, left, right):
    start, end = item["start"], item["end"]
    first = int(np.searchsorted(ends, start, side="right"))
    last = int(np.searchsorted(starts, end, side="left")) - 1
    if first > last:
        return "区间内仅检测到静音，保留偏移后的切点，请试听"
    # Use the outer active edges, not a pause in the middle of the sentence.
    onset, release = int(starts[first]), int(ends[last])
    result = []
    for key, label, point, target in (("start", "句首", start, onset), ("end", "句尾", end, release)):
        if point == target or target in (0, size) or abs(target - point) > window:
            continue
        if not left <= target <= right:
            result.append(f"{label}避让邻句")
        else:
            item[key] = target
            result.append(f"{label}吸附至 {target} 帧")
    return "，".join(result) if result else "窗口内无须或无法调整边界，仅应用偏移"


def align(
    project: dict, samples: np.ndarray, *, offset_ms: int = 0, window_ms: int = 250, threshold_db: float = -42
) -> list[dict]:
    """Preview absolute subtitle timing changes without editing source text or project state."""
    _validate(samples, threshold_db)
    if type(offset_ms) is not int or type(window_ms) is not int or not 0 <= window_ms <= 5000:
        raise ValueError("偏移须为整数毫秒，吸附窗口须为 0 至 5000 整数毫秒")
    rows = project["segments"]
    size = len(samples)
    candidates = [_shift(row, offset_ms * _MS, size) for row in rows]
    _protect_neighbors(rows, candidates)
    ordered = sorted((c for c in candidates if c["start"] < c["end"]), key=lambda c: c["start"])
    if window_ms and any(not c["skipped"] for c in ordered):
        _, starts, ends = _activity(samples, threshold_db)
    # Reserve half each gap for each side. Nearby cues cannot both claim the same pause.
    previous_end = 0
    for i, item in enumerate(ordered):
        start, end = item["start"], item["end"]
        next_start = ordered[i + 1]["start"] if i + 1 < len(ordered) else size
        if not item["skipped"]:
            if start < previous_end or end > next_start:
                item["reason"] += "与邻句时间重叠，仅应用偏移，请手工校准"
            elif not window_ms:
                item["reason"] += "仅应用全局偏移"
            else:
                left = (previous_end + start) // 2 if i else 0
                right = (end + next_start) // 2 if i + 1 < len(ordered) else size
                item["reason"] += _snap(item, starts, ends, window_ms * _MS, size, left, right)
        previous_end = max(previous_end, end)
    return candidates
