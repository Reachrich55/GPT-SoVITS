"""Optional offline Mandarin ASR. Only an explicit fetch_asr command uses the network."""

import hashlib
import threading
from collections.abc import Callable
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter

import numpy as np

from .export import RATE

MODEL = "sherpa-onnx-paraformer-zh-2023-09-14"
MODEL_DIR = Path(__file__).resolve().parents[1] / ".workbench-data" / "models" / "asr"
ASSETS = {
    "model.int8.onnx": (243371218, "f36a0433bcf096bd6d6f11b80a3ac8bed110bdca632fe0d731df8d1a84475945"),
    "tokens.txt": (75756, "59aba8873a2ed1e122c25fee421e25f283b63290efbde85c1f01a853d83cb6e6"),
}


def check_asset(path: Path, *, verify=True) -> None:
    size, expected = ASSETS[path.name]
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"未找到本地普通话模型文件 {path.name}")
    if path.stat().st_size != size:
        raise ValueError(f"普通话模型文件不完整 {path.name}")
    if not verify:
        return
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"普通话模型文件校验失败 {path.name}")


def availability() -> dict:
    """Discover installed files and dependencies without importing any inference code."""
    try:
        for name in ASSETS:
            check_asset(MODEL_DIR / name, verify=False)
        for name in ("sherpa_onnx", "scipy"):
            if find_spec(name) is None:
                raise ValueError(f"未安装 {name}")
    except (OSError, ValueError, ImportError) as exc:
        return {"available": False, "model": MODEL, "reason": str(exc)}
    return {"available": True, "model": MODEL, "reason": ""}


def _load():
    import sherpa_onnx
    from scipy.signal import resample_poly

    for name in ASSETS:
        check_asset(MODEL_DIR / name)
    recognizer = sherpa_onnx.OfflineRecognizer.from_paraformer(
        paraformer=str(MODEL_DIR / "model.int8.onnx"),
        tokens=str(MODEL_DIR / "tokens.txt"),
        num_threads=2,
        provider="cpu",
    )
    return recognizer, resample_poly


def _decode(engine, samples, row):
    start, end = row["start"], row["end"]
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(samples):
        raise ValueError("请先修正识别区间")
    if end - start > 60 * RATE:
        raise ValueError("单句识别限 60 秒，请先拆分")
    clip = samples[start:end]
    if not clip.any():
        # Paraformer can hallucinate a short utterance on all-zero input.
        row.update(status="empty", reason="整句为数字静音，未运行推理")
        return
    if len(clip) < RATE // 10:
        raise ValueError("识别区间短于 100 毫秒，请核对切点")
    recognizer, resample = engine
    audio = resample(clip.astype(np.float32) / 32768.0, 1, 2)
    stream = recognizer.create_stream()
    stream.accept_waveform(RATE // 2, audio)
    recognizer.decode_stream(stream)
    result = stream.result
    row["inferred"] = True
    text = result.text.strip()
    if not text:
        row.update(status="empty", reason="模型未返回文字，请重试或手工标注")
        return
    # Paraformer supplies token onsets, not verified word boundaries or end times.
    tokens = list(getattr(result, "tokens", []))
    times = list(getattr(result, "timestamps", []))
    if times and len(times) == len(tokens) and np.isfinite(times).all():
        row["token_starts"] = [max(start, min(end - 1, start + round(t * RATE))) for t in times]
    row.update(status="done", text=text, tokens=tokens)


def recognize(
    samples: np.ndarray,
    intervals: list[tuple[int, int]],
    *,
    cancel: threading.Event,
    progress: Callable[[float, str], None],
) -> list[dict]:
    """Decode each interval independently, reporting absolute 32 kHz frame positions."""
    if not isinstance(samples, np.ndarray) or samples.ndim != 1 or samples.dtype != np.int16:
        raise ValueError("识别需要 32 kHz 单声道 PCM16 母带")

    def checkpoint():
        if cancel.is_set():
            raise InterruptedError("已取消普通话识别")

    checkpoint()
    if not intervals:
        return []
    info = availability()
    engine = None
    status, reason = "not_run", info["reason"]
    if info["available"]:
        progress(0.03, "校验并加载本地普通话识别模型")
        checkpoint()
        try:
            engine = _load()
        except InterruptedError:
            raise
        except (ImportError, FileNotFoundError) as exc:
            reason = f"缺少本地识别依赖或模型，{exc}"
        except Exception as exc:  # noqa: BLE001 - native engine exceptions vary by runtime
            status, reason = "failed", f"普通话模型加载失败，{exc}"
    results = []
    for i, (start, end) in enumerate(intervals, 1):
        checkpoint()
        row = {
            "start": int(start) if isinstance(start, np.integer) else start,
            "end": int(end) if isinstance(end, np.integer) else end,
            "text": "",
            "status": status,
            "reason": reason,
            "model": MODEL,
            "provider": "cpu",
            "inferred": False,
            "tokens": [],
            "token_starts": [],
        }
        began = perf_counter()
        if engine is not None:
            try:
                _decode(engine, samples, row)
            except InterruptedError:
                raise
            except Exception as exc:  # noqa: BLE001 - keep unrelated segments on inference errors
                row.update(status="failed", reason=f"本句识别失败，{exc}")
        row["elapsed_ms"] = round((perf_counter() - began) * 1000, 2)
        checkpoint()
        results.append(row)
        progress(0.03 + 0.97 * (i / len(intervals)), f"普通话识别已处理 {i} / {len(intervals)} 句")
    checkpoint()
    return results
