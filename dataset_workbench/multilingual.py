"""Offline SenseVoiceSmall by FunAudioLLM / FunASR, Alibaba Group.

Original model: https://huggingface.co/FunAudioLLM/SenseVoiceSmall
FunASR Model License v1.1: https://github.com/QwenAudio/SenseVoice/blob/main/MODEL_LICENSE.md
"""

import hashlib
import threading
from bisect import bisect_left
from collections.abc import Callable
from importlib.util import find_spec
from itertools import pairwise
from pathlib import Path
from time import perf_counter

import numpy as np

from .export import RATE

MODEL = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
MODEL_DIR = Path(__file__).resolve().parents[1] / ".workbench-data" / "models" / "multilingual"
ASSETS = {
    "model.int8.onnx": (239233841, "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51"),
    "tokens.txt": (315894, "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc"),
}
LANGUAGES = {"ZH", "EN", "JA", "KO", "YUE"}
CORE = 20 * RATE
CONTEXT = 3 * RATE // 2
STEP = 60 * RATE // 1000  # SenseVoice emits CTC frames at a 60 ms stride.


def check_asset(path: Path, *, verify=True) -> None:
    size, expected = ASSETS[path.name]
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"未找到本地多语种模型文件 {path.name}")
    if path.stat().st_size != size:
        raise ValueError(f"多语种模型文件不完整 {path.name}")
    if verify:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"多语种模型文件校验失败 {path.name}")


def capability() -> dict:
    """Check for installed dependencies without loading models or accessing the network."""
    try:
        for name in ASSETS:
            check_asset(MODEL_DIR / name, verify=False)
        for name in ("sherpa_onnx", "scipy"):
            if find_spec(name) is None:
                raise ValueError(f"未安装 {name}")
    except (OSError, ValueError, ImportError) as exc:
        return {"available": False, "model": MODEL, "reason": str(exc)}
    return {"available": True, "model": MODEL, "reason": ""}


availability = capability


def _load(language):
    import sherpa_onnx
    from scipy.signal import resample_poly

    for name in ASSETS:
        check_asset(MODEL_DIR / name)
    recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(MODEL_DIR / "model.int8.onnx"),
        tokens=str(MODEL_DIR / "tokens.txt"),
        num_threads=2,
        provider="cpu",
        language=language.lower(),
        use_itn=False,
    )
    return recognizer, resample_poly


def _windows(start, end):
    # Balanced cores avoid sending an extremely short tail through the model.
    n = (end - start + CORE - 1) // CORE
    for i in range(n):
        a = start + (end - start) * i // n
        b = start + (end - start) * (i + 1) // n
        yield max(start, a - CONTEXT), min(end, b + CONTEXT), a, b


def _splice(left, right, seam, language):
    """Join two sorted (absolute frame, token) streams once, inside the shared context."""
    a, b = bisect_left(left, (seam,)), bisect_left(right, (seam,))
    first = bisect_left(left, (seam - CONTEXT,))
    last = bisect_left(right, (seam + CONTEXT,))
    # Match token identity and absolute time together. If there is no
    # credible common anchor, each half-open core owns its own timestamps.
    x = [word.strip().casefold() for _, word in left[first:]]
    y = [word.strip().casefold() for _, word in right[:last]]
    best = None
    for index, word in enumerate(x):
        i = first + index
        for j, other in enumerate(y):
            if not word or word != other:
                continue
            t, u = left[i][0], right[j][0]
            if abs(t - u) > 3 * STEP:
                continue
            # Larger timestamp drift also requires neighboring words to agree.
            if abs(t - u) > STEP and not (
                (index and j and x[index - 1] == y[j - 1])
                or (index + 1 < len(x) and j + 1 < len(y) and x[index + 1] == y[j + 1])
            ):
                continue
            score = (abs(t - seam) + abs(u - seam) + abs(t - u), abs(t - u))
            if best is not None and score >= best:
                continue
            if j + 1 == len(right) or t < right[j + 1][0]:
                a, b, best = i + 1, j + 1, score
            elif not i or left[i - 1][0] < u:
                a, b, best = i, j, score

    if a and not b and right and language == "EN" and not right[0][1].startswith(" "):
        # Two utterances separated by silence have independent leading tokens.
        right[0] = (right[0][0], " " + right[0][1])
    left[a:] = right[b:]


def _decode(engine, clip, start):
    recognizer, resample = engine
    stream = recognizer.create_stream()
    audio = resample(clip.astype(np.float32) / 32768.0, 1, 2)
    stream.accept_waveform(RATE // 2, audio)
    recognizer.decode_stream(stream)
    result = stream.result
    text = result.text.strip()
    if not text:
        return "", []
    words, times = list(result.tokens), list(result.timestamps)
    if not words or len(times) != len(words) or not np.isfinite(times).all():
        return text, []
    frames = [start + round(t * RATE) for t in times]
    if frames[0] < start or frames[-1] >= start + len(clip) or any(a >= b for a, b in pairwise(frames)):
        raise ValueError("模型返回的时间戳越界或顺序异常")
    return text, list(zip(frames, words, strict=True))


def _check_cancel(cancel):
    if cancel.is_set():
        raise InterruptedError("已取消多语种识别")


def _transcribe(engine, samples, row, cancel, report):
    start, end = row["start"], row["end"]
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(samples):
        raise ValueError("请先修正识别区间")
    if end - start < RATE // 10 and samples[start:end].any():
        raise ValueError("识别区间短于 100 毫秒，请核对切点")

    combined = []
    row["chunk_count"] = (end - start + CORE - 1) // CORE
    for i, (lo, hi, a, b) in enumerate(_windows(start, end)):
        _check_cancel(cancel)
        report(i, row["chunk_count"])
        _check_cancel(cancel)
        clip = samples[lo:hi]
        text, tokens = "", []
        if clip.any():
            text, tokens = _decode(engine, clip, lo)
            row["inferred"] = True
            _check_cancel(cancel)
        row["chunks"].append({"start": lo, "end": hi, "core_start": a, "core_end": b, "tokens": len(tokens)})
        if row["chunk_count"] > 1 and text and not tokens:
            raise ValueError(f"第 {i + 1} 块缺少时间戳，无法可靠拼接，请缩短识别区间")
        if i:
            _splice(combined, tokens, a, row["language"])
        else:
            combined.extend(tokens)

    if row["chunk_count"] > 1:
        text = "".join(word for _, word in combined).strip()
    row["discarded_context_tokens"] = sum(c["tokens"] for c in row["chunks"]) - len(combined)
    row["tokens"] = [word for _, word in combined]
    row["token_starts"] = [frame for frame, _ in combined]
    if text:
        row.update(status="done", text=text)
    else:
        reason = "模型未返回文字，请重试或手工标注" if row["inferred"] else "整句为数字静音，未运行推理"
        row.update(status="empty", reason=reason)


def recognize(
    samples: np.ndarray,
    intervals: list[tuple[int, int]],
    *,
    language: str = "JA",
    cancel: threading.Event,
    progress: Callable[[float, str], None],
) -> list[dict]:
    """Return one candidate per interval, preserving the 32 kHz half-open coordinates."""
    if not isinstance(samples, np.ndarray) or samples.ndim != 1 or samples.dtype != np.int16:
        raise ValueError("识别需要 32 kHz 单声道 PCM16 母带")
    if language not in LANGUAGES:
        raise ValueError("请选择普通话、英语、日语、韩语或粤语")
    _check_cancel(cancel)
    if not intervals:
        return []
    info = capability()
    status, reason = "not_run", info["reason"]
    engine = None
    if info["available"]:
        progress(0.03, "校验并加载本地 SenseVoiceSmall 模型")
        _check_cancel(cancel)
        try:
            engine = _load(language)
        except InterruptedError:
            raise
        except (ImportError, FileNotFoundError) as exc:
            reason = f"缺少本地多语种识别依赖或权重，{exc}"
        except Exception as exc:  # noqa: BLE001 - native engine exceptions vary by runtime
            status, reason = "failed", f"多语种模型加载失败，{exc}"

    results = []
    count = len(intervals)
    for i, (start, end) in enumerate(intervals):
        _check_cancel(cancel)
        row = {
            "start": int(start) if isinstance(start, np.integer) else start,
            "end": int(end) if isinstance(end, np.integer) else end,
            "text": "",
            "model": MODEL,
            "language": language,
            "provider": "cpu",
            "inferred": False,
            "status": status,
            "reason": reason,
            "tokens": [],
            "token_starts": [],
            "chunks": [],
            "chunk_count": 0,
            "discarded_context_tokens": 0,
        }
        began = perf_counter()
        if engine is not None:

            def report(j, n, index=i):
                progress(
                    0.03 + 0.97 * ((index + j / n) / count), f"多语种识别 {index + 1}/{count} 句，第 {j + 1}/{n} 块"
                )

            try:
                _transcribe(engine, samples, row, cancel, report)
            except InterruptedError:
                raise
            except Exception as exc:  # noqa: BLE001 - retain valid results for unrelated utterances
                row.update(status="failed", reason=f"本句识别失败，{exc}")
        row["elapsed_ms"] = round((perf_counter() - began) * 1000, 2)
        results.append(row)
        _check_cancel(cancel)
        progress(0.03 + 0.97 * ((i + 1) / count), f"多语种识别已处理 {i + 1}/{count} 句")
    _check_cancel(cancel)
    return results
