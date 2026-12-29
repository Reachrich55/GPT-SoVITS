"""Offline overlapping speech detection. Never download weights at runtime."""

from __future__ import annotations

import hashlib
import threading
from bisect import bisect_left, bisect_right
from collections.abc import Callable
from importlib.util import find_spec
from itertools import pairwise
from pathlib import Path
from time import perf_counter

import numpy as np

from .export import RATE

MODEL = "sherpa-onnx-pyannote-segmentation-3-0"
MODEL_DIR = Path(__file__).resolve().parents[1] / ".workbench-data" / "models" / "overlap"
ASSETS = {
    "LICENSE": (1061, "14d7016ad68e7394d6e6b78d96cc2ae431c905287b89674cfdf021e79e62b8ba"),
    "README.md": (115, "0380ed76a50efcc421dc62f251ed06e8349688466beac3177bee6e00dc336bfc"),
    "model.onnx": (5992913, "220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079"),
}

# Model metadata: 10 s @ 16 kHz, 589 frames. Each receptive field spans
# 991 input samples, advanced by 270. All constants below use the 32 kHz master.
_WINDOW = 10 * RATE
_HOP = 2 * 270
_FIRST_CENTRE = 991
_FRAMES = 589
_SHIFT = 296  # 4.995 s, exactly on the global frame grid
_THRESHOLD = 0.5
_MIN_OVERLAP = 80 * RATE // 1000


def check_asset(path: Path, *, verify=True) -> bytes:
    size, digest = ASSETS[path.name]
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"未找到本地重叠语音模型文件 {path.name}")
    if path.stat().st_size != size:
        raise ValueError(f"重叠语音模型文件不完整 {path.name}")
    if not verify:
        return b""
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError(f"重叠语音模型文件校验失败 {path.name}")
    return payload


def capability() -> dict:
    """Lightweight local check, with full SHA-256 verification on load."""
    try:
        for name in ASSETS:
            check_asset(MODEL_DIR / name, verify=False)
        for dep in ("onnxruntime", "scipy"):
            if find_spec(dep) is None:
                raise ValueError(f"未安装 {dep}")
    except (OSError, ValueError, ImportError) as exc:
        return {"available": False, "model": MODEL, "reason": str(exc)}
    return {"available": True, "model": MODEL, "reason": ""}


def _load():
    import onnxruntime as ort

    for name in ("LICENSE", "README.md"):
        check_asset(MODEL_DIR / name)
    payload = check_asset(MODEL_DIR / "model.onnx")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(payload, sess_options=options, providers=["CPUExecutionProvider"])


def _check(cancel: threading.Event) -> None:
    if cancel.is_set():
        raise InterruptedError("已取消重叠语音检测")


def _edge(index: int) -> int:
    """Boundary half-way between consecutive receptive-field centres."""
    return 0 if index == 0 else _FIRST_CENTRE + index * _HOP - _HOP // 2


def _turns(probs: np.ndarray, offset: int) -> list[tuple[int, int]]:
    """Evidence of successive local singleton classes. IDs never cross a window."""
    # Class 0 = no speech, 1:4 = one of three speakers, 4:7 = speaker pairs.
    labels = np.where(probs[:, 1:4].max(axis=1) >= 0.65, probs[:, 1:4].argmax(axis=1) + 1, 0)
    edges = np.flatnonzero(np.diff(np.r_[-1, labels, -1])).tolist()
    previous, previous_end = 0, 0
    support = RATE // 4
    result = []
    for i, j in pairwise(edges):
        start, end = _edge(i), _edge(j)
        if not labels[i] or end - start < support:
            continue
        if previous and previous != labels[i] and start - previous_end <= 2 * RATE:
            result.append((offset + previous_end - support, offset + start + support))
        previous, previous_end = labels[i], end
    return result


def _predict(engine, chunk):
    from scipy.signal import resample_poly

    waveform = resample_poly(chunk.astype(np.float32) / 32768.0, 1, 2)
    waveform = np.pad(waveform, (0, _WINDOW // 2 - len(waveform)))
    log_probs = engine.run(["y"], {"x": waveform[None, None]})[0]
    if log_probs.shape != (1, _FRAMES, 7) or not np.isfinite(log_probs).all():
        raise ValueError("重叠语音模型返回的帧或类别无效")
    probs = np.exp(log_probs[0])
    if not np.allclose(probs.sum(axis=1), 1, atol=1e-4):
        raise ValueError("重叠语音模型返回的概率无效")
    return probs


def _timeline(samples, engine, cancel, progress):
    """Fuse pair posteriors first, then compute one union on the master clock."""
    size = len(samples)
    if size < 2 * _FIRST_CENTRE:
        raise ValueError("母带小于模型感受野（约 62 毫秒），无法检测")
    step = _HOP * _SHIFT
    blocks = 1 + (max(0, size - _WINDOW) + step - 1) // step
    scores = np.zeros(_FRAMES + _SHIFT * (blocks - 1), dtype=np.float32)
    weights = np.zeros_like(scores)
    taper = np.hamming(_FRAMES).astype(np.float32)
    turns = []
    for i in range(blocks):
        _check(cancel)
        start = i * step
        probs = _predict(engine, samples[start : start + _WINDOW])
        _check(cancel)
        view = slice(i * _SHIFT, i * _SHIFT + _FRAMES)
        # Speaker labels are window-local, but the event "a pair is speaking"
        # is permutation invariant. Never average individual speaker identities.
        scores[view] += taper * probs[:, 4:].sum(axis=1)
        weights[view] += taper
        turns.extend(_turns(probs, start))
        progress(0.05 + 0.90 * (i + 1) / blocks, f"检测同时发声 {i + 1} / {blocks} 窗")
    mask = scores >= _THRESHOLD * weights
    runs = np.flatnonzero(np.diff(np.r_[0, mask, 0])).reshape(-1, 2)
    regions = []
    for i, j in runs.tolist():
        begin = _edge(i)
        end = size if j == len(scores) else min(size, _edge(j))
        if end - begin >= _MIN_OVERLAP:
            regions.append((begin, end))
    return regions, sorted(set(turns))


def _annotate(results, regions, turns, cancel):
    stops = [b for _, b in regions]
    for row in results:
        _check(cancel)
        if row["status"] == "failed":
            continue
        start, end = row["start"], row["end"]
        hits = []
        for i in range(bisect_right(stops, start), len(regions)):
            a, b = regions[i]
            if a >= end:
                break
            hits.append([max(a, start), min(b, end)])
        duration = sum(b - a for a, b in hits)
        # A turn requires at least 250 ms of each singleton *inside this sentence*.
        first, last = bisect_left(turns, (start,)), bisect_left(turns, (end,))
        turn = any(b <= end for _, b in turns[first:last])
        if hits:
            reason = "检测到疑似多人同时发声"
        elif turn:
            reason = "可能轮流说话，未检出同时发声"
        else:
            reason = "未检出多人同时发声"
        row.update(
            status="ok",
            intervals=hits,
            duration_samples=duration,
            ratio=duration / (end - start),
            turn_hint=turn,
            reason=reason + "。未检测残余音乐。",
        )


def detect(
    samples: np.ndarray,
    intervals: list[tuple[int, int]],
    *,
    cancel: threading.Event,
    progress: Callable[[float, str], None],
) -> list[dict]:
    """Report overlap on half-open master intervals. Elapsed time is shared across the batch."""
    if not isinstance(samples, np.ndarray) or samples.ndim != 1 or samples.dtype != np.int16:
        raise ValueError("重叠语音检测需要 32 kHz 单声道 PCM16 母带")
    _check(cancel)
    if not intervals:
        return []
    began = perf_counter()
    info = capability()
    results = []
    for a, b in intervals:
        valid = all(type(point) is int or isinstance(point, np.integer) for point in (a, b))
        valid = valid and 0 <= a < b <= len(samples)
        results.append(
            {
                "start": int(a) if isinstance(a, np.integer) else a,
                "end": int(b) if isinstance(b, np.integer) else b,
                "status": "not_run" if valid else "failed",
                "intervals": [],
                "duration_samples": None,
                "ratio": None,
                "turn_hint": None,
                "music_status": "not_run",
                "reason": info["reason"] if valid else "请先修正句子时间区间",
                "model": MODEL,
                "provider": "cpu",
                "threshold": _THRESHOLD,
                "min_samples": _MIN_OVERLAP,
            }
        )
    if info["available"] and any(row["status"] == "not_run" for row in results):
        progress(0.03, "校验并加载本地重叠语音模型")
        _check(cancel)
        try:
            engine = _load()
            regions, turns = _timeline(samples, engine, cancel, progress)
        except InterruptedError:
            raise
        except Exception as exc:  # noqa: BLE001 - native runtime errors must never become a clean result
            for row in results:
                if row["status"] == "not_run":
                    row.update(status="failed", reason=f"重叠语音检测失败，{exc}")
        else:
            _annotate(results, regions, turns, cancel)
    _check(cancel)
    elapsed = round(1000 * (perf_counter() - began), 2)
    for row in results:
        row["elapsed_ms"] = elapsed
    progress(1.0, "重叠语音检查结束")
    _check(cancel)
    return results
