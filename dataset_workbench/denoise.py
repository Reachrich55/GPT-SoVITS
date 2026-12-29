"""Optional offline DPDFNet-2 HR denoising of a selected, time-aligned master."""

from __future__ import annotations

import hashlib
import threading
import wave
from collections.abc import Callable
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter

import numpy as np

from .export import RATE

MODEL = "DPDFNet-2 48 kHz HR"
MODEL_DIR = Path(__file__).resolve().parents[1] / ".workbench-data" / "models" / "denoise"
FILENAME = "dpdfnet2_48khz_hr.onnx"
ASSETS = {
    "LICENSE": (11_357, "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"),
    FILENAME: (10_596_848, "0b399f8a58dc4d70d8cd97541f5c39869406145193b957d00a03b66070944928"),
}

_MODEL_RATE = 48000
_LIMIT_DB = 20
# Master samples. All block origins are exact multiples of the model's 10 ms hop.
_HOP = RATE // 100
_STEP = 5 * RATE
_CONTEXT = 50 * _HOP
_BLEND = 20 * _HOP
_GUARD = 8 * _HOP


def check_asset(path: Path, *, verify=True):
    size, digest = ASSETS[path.name]
    if path.resolve() != path or not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"未找到完整的深度降噪文件 {path.name}")
    if verify and hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"深度降噪文件校验失败 {path.name}")


def capability() -> dict:
    """Inspect only local file metadata and dependencies. Never fetch automatically."""
    try:
        for name in ASSETS:
            check_asset(MODEL_DIR / name, verify=False)
        for name in ("sherpa_onnx", "scipy"):
            if find_spec(name) is None:
                raise ValueError(f"未安装 {name}")
    except (ImportError, OSError, ValueError) as exc:
        return {"available": False, "model": MODEL, "reason": str(exc)}
    return {"available": True, "model": MODEL, "reason": ""}


def _load():
    import sherpa_onnx as so

    for name in ASSETS:
        check_asset(MODEL_DIR / name)
    config = so.OfflineSpeechDenoiserConfig(
        model=so.OfflineSpeechDenoiserModelConfig(
            dpdfnet=so.OfflineSpeechDenoiserDpdfNetModelConfig(
                model=str(MODEL_DIR / FILENAME), attenuation_limit_db=_LIMIT_DB
            ),
            provider="cpu",
            num_threads=1,
        )
    )
    if not config.validate():
        raise ValueError("深度降噪模型配置无效")
    engine = so.OfflineSpeechDenoiser(config)
    if engine.sample_rate != _MODEL_RATE:
        raise ValueError("深度降噪模型采样率不匹配")
    return engine, so.__version__


def _check(cancel):
    if cancel.is_set():
        raise InterruptedError("已取消深度降噪")


def _enhance(engine, audio):
    """Centred STFT in the offline engine and zero-phase conversions preserve time zero."""
    from scipy.signal import resample_poly

    native = resample_poly(audio, 3, 2)
    result = engine.run(native, _MODEL_RATE)
    y = np.asarray(result.samples, dtype=np.float32)
    if result.sample_rate != _MODEL_RATE or y.shape != native.shape or not np.isfinite(y).all():
        raise ValueError("降噪返回的采样率、长度或数值异常，未改动母带")
    return resample_poly(y, 2, 3)


def _lag(before, after):
    """Measure a confident relative delay. Do not infer one from silence or a weak peak."""
    from scipy.signal import correlate

    before, after = before - before.mean(), after - after.mean()
    norm = np.linalg.norm(before) * np.linalg.norm(after)
    if norm < 1e-8:
        return None
    radius = min(len(after) - 1, RATE // 20)
    zero = len(before) - 1
    scores = correlate(after, before, method="fft")[zero - radius : zero + radius + 1] / norm
    peak = int(np.argmax(scores))
    if scores[peak] < 0.25:
        return None
    lag = peak - radius
    if abs(lag) > 2 and scores[peak] > 0.5 and scores[peak] - scores[radius] > 0.1:
        raise ValueError(f"检测到明显时间偏移（{lag} 点），请核对模型版本及素材")
    return lag


def _stream(src, dst, engine, stats, cancel, progress):
    total = src.getnframes()
    previous = None
    ramp = np.linspace(0, 1, _BLEND, dtype=np.float32)
    for pos in range(0, total, _STEP):
        _check(cancel)
        left = max(0, pos - _CONTEXT)
        end = min(total, pos + _STEP + _BLEND)
        # The offline engine discards a final incomplete 480-sample model hop.
        # Give it lookahead and a full hop, then crop the result, never the input.
        right = ((end + _GUARD + _HOP - 1) // _HOP) * _HOP
        read = min(total, right) - left
        src.setpos(left)
        raw = np.frombuffer(src.readframes(read), dtype="<i2")
        if len(raw) != read:
            raise ValueError("降噪输入 WAV 已截断")
        audio = np.pad(raw.astype(np.float32) / 32768.0, (0, right - left - read))
        progress(0.05 + 0.90 * pos / total, f"深度降噪 · 第 {stats['blocks'] + 1} 块")
        _check(cancel)
        enhanced = _enhance(engine, audio)
        _check(cancel)
        stats["blocks"] += 1
        start = pos - left
        block = enhanced[start : end - left]
        if previous is not None:
            block[:_BLEND] = previous * (1 - ramp) + block[:_BLEND] * ramp
        if end < total:
            previous = block[_STEP:].copy()
            block = block[:_STEP]
        else:
            stats["tail_padding_samples"] = right - total
        # Boundaries are fixed by the two sample clocks. Check shifts without
        # moving speech to an incidental correlation peak in non-speech audio.
        lag = _lag(audio[start : start + len(block)], block)
        if lag is not None and (
            stats["observed_delay_samples"] is None or abs(lag) > abs(stats["observed_delay_samples"])
        ):
            stats["observed_delay_samples"] = lag
        pcm = np.rint(block * 32768)
        stats["clipped"] += int(np.count_nonzero((pcm < -32768) | (pcm > 32767)))
        dst.writeframesraw(pcm.clip(-32768, 32767).astype("<i2").tobytes())
        if end == total:
            break


def process(
    source: Path,
    dest: Path,
    *,
    cancel: threading.Event,
    progress: Callable[[float, str], None],
) -> dict:
    """Write a new mono 32 kHz PCM16 preview or remove this attempt's partial file."""
    started = perf_counter()
    _check(cancel)
    if dest.exists() or dest.is_symlink():
        raise ValueError("降噪目标已存在，请指定新文件")
    info = capability()
    if not info["available"]:
        raise ValueError(info["reason"])
    owned = False
    try:
        with wave.open(str(source), "rb") as src:
            frames = src.getnframes()
            if src.getparams()[:3] != (1, 2, RATE) or not frames:
                raise ValueError("降噪需要非空的 32 kHz 单声道 PCM16 WAV")
            progress(0.02, "校验并加载本地深度降噪模型")
            _check(cancel)
            engine, version = _load()
            _check(cancel)
            stats = {
                "status": "done",
                "model": MODEL,
                "sha256": ASSETS[FILENAME][1],
                "provider": "cpu",
                "sherpa_onnx": version,
                "attenuation_limit_db": _LIMIT_DB,
                "sample_rate": RATE,
                "processing_rate": _MODEL_RATE,
                "frames": frames,
                "blocks": 0,
                "clipped": 0,
                "warnings": [],
                "delay_samples": 0,
                "compensation_samples": 0,
                "observed_delay_samples": None,
                "alignment": "offline_centered_stft_zero_phase",
                "tail_padding_samples": 0,
            }
            with dest.open("xb") as output:
                owned = True
                with wave.open(output, "wb") as dst:
                    dst.setparams((1, 2, RATE, 0, "NONE", ""))
                    _stream(src, dst, engine, stats, cancel, progress)
                    if dst.tell() != frames:
                        raise ValueError("降噪后母带帧数不符")
        lag = stats["observed_delay_samples"]
        if lag is None:
            stats["warnings"].append("静音或相关性较弱，无法实测相对延迟，请对比试听。")
        elif abs(lag) > 2:
            stats["warnings"].append(f"波形相关峰偏移 {lag} 个采样点，未自动移动切点，请对比试听。")
        if stats["clipped"]:
            stats["warnings"].append(f"降噪后有 {stats['clipped']} 个样本超过 PCM16 范围，请复核。")
        progress(1.0, "深度降噪完成")
        _check(cancel)
        stats["seconds"] = round(perf_counter() - started, 4)
        return stats
    except BaseException as exc:
        if owned:
            dest.unlink(missing_ok=True)
        if isinstance(exc, (ValueError, InterruptedError, KeyboardInterrupt, SystemExit)):
            raise
        raise ValueError(f"深度降噪失败，原始母带未改动（{type(exc).__name__}）") from exc
