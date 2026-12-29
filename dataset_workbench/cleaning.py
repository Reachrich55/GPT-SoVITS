"""Optional CPU vocal extraction and multichannel late reverb suppression.

Models are never fetched during probe or inference. Only the pinned MDX Voc_FT
graph is accepted; its direct prediction, not its residual, is the vocal stem.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import subprocess
import tempfile
import threading
import time
import wave
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

import numpy as np

_DATA = Path(__file__).resolve().parents[1] / ".workbench-data"
MODEL = _DATA / "models" / "cleaning" / "UVR-MDX-NET-Voc_FT.onnx"
MODEL_BYTES = 66_762_490
SHA256 = "534b2070fcc7df514b13ef660dc8cbb328679c2374d04354a5c42bb14ecce111"
# UVR MDX metadata key 77d07b2667ddf05b9e3175941b4454a0, primary_stem = Vocals.
# https://raw.githubusercontent.com/TRvlvr/application_data/main/mdx_model_data/model_data.json
_FFT, _BINS, _HOP, _TICKS = 7680, 3072, 1024, 256
_RATE, _OUT = 44100, 32000
_BLOCK = _HOP * (_TICKS - 1)
# A five-second stride with half a second of crossfade and 200 ms context
# on either side. Offsets map exactly between the two sample clocks.
_STRIDE, _FADE, _CONTEXT = 5 * _OUT, _OUT // 2, _OUT // 5


def availability() -> dict:
    """Only check file metadata. No inference engine loaded and no network."""
    from . import media

    reasons = []
    if not importlib.util.find_spec("scipy"):
        reasons.append("缺少 scipy")
    try:
        media._tool("ffmpeg")
    except (OSError, ValueError):
        reasons.append("找不到独立环境中的 FFmpeg")
    common = "、".join(reasons)
    if not importlib.util.find_spec("onnxruntime"):
        reasons.append("缺少 onnxruntime")
    try:
        if MODEL.resolve() != MODEL or not MODEL.is_file() or MODEL.stat().st_size != MODEL_BYTES:
            reasons.append("缺少或不完整的 Voc_FT 人声模型")
    except OSError:
        reasons.append("无法访问本地 Voc_FT 人声模型")
    return {
        "separation": {"available": not reasons, "model": "UVR-MDX-NET Voc_FT", "reason": "、".join(reasons)},
        "dereverb": {"available": not common, "model": "WPE 多通道延迟预测", "reason": common},
    }


def _check(cancel: threading.Event) -> None:
    if cancel.is_set():
        raise InterruptedError("已取消音频净化。")


def checked_model(path: Path) -> bytes:
    if path.resolve() != path or not path.is_file() or path.stat().st_size != MODEL_BYTES:
        raise ValueError("请检查本地人声模型的位置和大小。")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError("人声模型校验不符，拒绝使用未知模型或伴奏模型。")
    return payload


def _session():
    import onnxruntime as ort

    payload = checked_model(MODEL)
    options = ort.SessionOptions()
    options.intra_op_num_threads = min(4, os.cpu_count() or 1)
    session = ort.InferenceSession(payload, sess_options=options, providers=["CPUExecutionProvider"])
    for tensors in (session.get_inputs(), session.get_outputs()):
        if len(tensors) != 1 or tensors[0].shape[1:] != [4, _BINS, _TICKS]:
            raise ValueError("模型输入或输出与 Voc_FT 不匹配。")
    return session, ort.__version__


def _vocals(x: np.ndarray, session) -> np.ndarray:
    from scipy import signal

    # Reproduce the model's centered, unnormalised Hann STFT. The channels
    # are L.real, L.imag, R.real, R.imag, in that order.
    _, _, spectrum = signal.stft(x, nperseg=_FFT, noverlap=_FFT - _HOP, boundary="even", padded=False)
    spectrum *= _FFT / 2
    part = spectrum[:, :_BINS]
    features = np.stack([part.real, part.imag], axis=1).reshape(1, 4, _BINS, _TICKS)
    features[:, :, :3] = 0
    prediction = session.run(["output"], {"input": np.ascontiguousarray(features)})[0][0]
    spectrum[:, :_BINS] = (prediction[::2] + 1j * prediction[1::2]) / (_FFT / 2)
    spectrum[:, _BINS:] = 0
    return signal.istft(spectrum, nperseg=_FFT, noverlap=_FFT - _HOP)[1]


def _dereverb(x: np.ndarray, cancel: threading.Event) -> np.ndarray:
    """Two WPE iterations, preserving the direct signal and early reflections."""
    from scipy import signal

    nfft, hop = 2048, 512
    delay, taps = 3, 10
    _, _, spec = signal.stft(x, nperseg=nfft, noverlap=nfft - hop)
    # Work in frequency groups so the delayed observations use bounded memory.
    bands = spec.transpose(1, 2, 0)
    for start in range(0, len(bands), 32):
        _check(cancel)
        y = bands[start : start + 32]
        if not y.any():
            continue
        # For each (frequency, time), regress against prior frames from every
        # channel. A 35 ms prediction gap keeps the direct path out of the fit.
        history = np.pad(y, ((0, 0), (delay + taps - 1, 0), (0, 0)))
        past = np.concatenate([history[:, i : i + y.shape[1]] for i in range(taps)], axis=2)
        estimate = y
        for _ in range(2):
            variance = (np.abs(estimate) ** 2).mean(axis=2, keepdims=True)
            floor = np.maximum(variance.max(axis=1, keepdims=True) * 1e-3, 1e-12)
            weighted = (past.conj() / np.maximum(variance, floor)).transpose(0, 2, 1)
            gram = weighted @ past
            # Ridge term also handles mono tracks duplicated across both channels.
            ridge = gram.trace(axis1=1, axis2=2).real * (1e-4 / gram.shape[-1]) + 1e-5
            diag = np.arange(gram.shape[-1])
            gram[:, diag, diag] += ridge[:, None]
            coefficients = np.linalg.solve(gram, weighted @ y)
            estimate = y - past @ coefficients
        y[:] = estimate
    return signal.istft(spec, nperseg=nfft, noverlap=nfft - hop)[1][:, : x.shape[1]]


def _decode(source: Path, audio: dict, raw: BinaryIO, frames: int, cancel, progress) -> tuple[int, int]:
    from . import media

    channels = 1 if audio["channels"] == 1 else 2
    filters = ["asetpts=PTS-STARTPTS"]
    if "aac_playable_samples" in audio:
        filters.append(f"atrim=end_sample={audio['aac_playable_samples']}")
    cmd = [
        media._tool("ffmpeg"),
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        *media._INPUT,
        "-i",
        str(source),
        "-map",
        f"0:{audio['index']}",
        "-vn",
        "-sn",
        "-dn",
        "-af",
        ",".join(filters),
        "-ac",
        str(channels),
        "-ar",
        str(_RATE),
        "-f",
        "f32le",
        "pipe:1",
    ]
    expected = frames * _RATE / _OUT
    stride = 4 * channels
    with subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as proc:
        try:
            while chunk := proc.stdout.read(1 << 19):
                _check(cancel)
                raw.write(chunk)
                progress(0.1 * min(1, raw.tell() / (stride * expected)), "解码所选音轨")
        except BaseException:
            proc.terminate()
            raise
        if proc.wait():
            raise ValueError("源音轨解码失败，请重新检查素材。")
    count, remainder = divmod(raw.tell(), stride)
    if remainder or not count or abs(count - expected) > 2:
        raise ValueError("所选音轨与原母带时长不符，已停止处理，请重新核对音轨。")
    return count, channels


def _filter_blocks(raw, out, frames, count, channels, session, dereverb, cancel, progress, stats):
    from scipy.signal import resample_poly

    previous = None
    ramp = np.linspace(0, 1, _FADE, dtype=np.float32)
    for pos in range(0, frames, _STRIDE):
        _check(cancel)
        # Input and output origins are absolute, never accumulated durations.
        left = (pos - _CONTEXT) * _RATE // _OUT
        begin = max(0, left)
        size = min(count, left + _BLOCK) - begin
        raw.seek(begin * channels * 4)
        sample = np.frombuffer(raw.read(size * channels * 4), "<f4").reshape(size, channels)
        # MDX always takes stereo. With WPE alone keep mono input mono.
        x = np.zeros((2 if session is not None else channels, _BLOCK), np.float32)
        x[:, begin - left : begin - left + size] = sample.T
        if not np.isfinite(x).all():
            raise ValueError("输入音轨含无效数值。")
        # A model's bias must never turn literal digital silence into audio.
        silent = not x.any()
        if session is not None and not silent:
            progress(0.1 + 0.85 * pos / frames, "分离人声 · Voc_FT")
            _check(cancel)
            t = time.monotonic()
            x = _vocals(x, session)
            stats["separation"]["status"] = "done"
            stats["separation"]["seconds"] += time.monotonic() - t
        if dereverb and not silent:
            progress(0.1 + 0.85 * pos / frames, "抑制混响 · WPE")
            _check(cancel)
            t = time.monotonic()
            x = _dereverb(x, cancel)
            stats["dereverb"]["status"] = "done"
            stats["dereverb"]["seconds"] += time.monotonic() - t
        _check(cancel)
        # The model's stereo signal is collapsed only after both optional stages.
        mono = resample_poly(x.mean(axis=0), 320, 441)
        end = min(frames, pos + _STRIDE + _FADE)
        block = mono[_CONTEXT : _CONTEXT + end - pos]
        if previous is not None:
            block[:_FADE] = previous * (1 - ramp) + block[:_FADE] * ramp
        if end != frames:
            previous = block[_STRIDE:].copy()
            block = block[:_STRIDE]
        if not np.isfinite(block).all():
            raise ValueError("净化结果含无效数值，未生成母带。")
        pcm = np.rint(block * 32768)
        stats["peak"] = max(stats["peak"], int(np.max(np.abs(pcm))))
        stats["clipped"] += int(np.count_nonzero((pcm > 32767) | (pcm < -32768)))
        out.writeframesraw(pcm.clip(-32768, 32767).astype("<i2").tobytes())
        if end == frames:
            break


def process(
    source: Path,
    audio_index: int,
    dest: Path,
    frames: int,
    *,
    separation: bool,
    dereverb: bool,
    cancel: threading.Event,
    progress: Callable[[float, str], None],
) -> dict:
    """Process one verified audio track; never overwrite an existing output."""
    from . import media

    started = time.monotonic()
    _check(cancel)
    if type(audio_index) is not int or type(frames) is not int or frames <= 0:
        raise ValueError("请指定正确的音轨与母带帧数。")
    if type(separation) is not bool or type(dereverb) is not bool:
        raise ValueError("请分别选择人声分离和去混响。")
    if os.path.lexists(dest):
        raise ValueError("净化目标已存在，请使用新文件。")
    try:
        source = media._local(source)
        info = media.probe(source)
        audio = media._select(info["audio"], audio_index)
    except OSError as exc:
        raise ValueError("无法读取原始音轨。") from exc
    if separation or dereverb:
        options = availability()
        for key, use in (("separation", separation), ("dereverb", dereverb)):
            if use and not options[key]["available"]:
                raise ValueError(options[key]["reason"])
    stats = {
        "warnings": [],
        "track": audio,
        "audio_index": audio_index,
        "device": "CPU",
        "frames": frames,
        "sample_rate": _OUT,
        "delay_samples": 0,
        "clipped": 0,
        "separation": {"status": "not_run"},
        "dereverb": {"status": "not_run"},
    }
    owned = False
    try:
        if not separation and not dereverb:
            with dest.open("xb") as target:
                owned = True
                if media._decode(source, audio, info.get("pcm", False), target, cancel=cancel) != frames:
                    raise ValueError("母带长度不符。")
        else:
            import scipy

            stats.update(scipy=scipy.__version__, processing_rate=_RATE, alignment="centered_stft_zero_phase", peak=0)
            if audio["channels"] and audio["channels"] > 2:
                stats["warnings"].append("多声道音轨已按立体声解码。")
            tmp = _DATA / "tmp"
            if tmp.resolve() != tmp:
                raise ValueError("工作台临时目录不能重定向。")
            tmp.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryFile(dir=tmp) as raw:
                count, channels = _decode(source, audio, raw, frames, cancel, progress)
                stats.update(decoded_frames=count, decoded_channels=channels)
                _check(cancel)
                session = None
                if separation:
                    progress(0.1, "校验并加载本地人声模型")
                    _check(cancel)
                    session, version = _session()
                    stats["separation"] = {
                        "status": "not_run",
                        "model": MODEL.name,
                        "sha256": SHA256,
                        "stem": "Vocals",
                        "onnxruntime": version,
                        "seconds": 0.0,
                    }
                if dereverb:
                    stats["dereverb"] = {
                        "status": "not_run",
                        "model": "WPE",
                        "iterations": 2,
                        "taps": 10,
                        "delay_frames": 3,
                        "seconds": 0.0,
                    }
                with dest.open("xb") as target:
                    owned = True
                    with wave.open(target, "wb") as out:
                        out.setparams((1, 2, _OUT, 0, "NONE", ""))
                        _filter_blocks(raw, out, frames, count, channels, session, dereverb, cancel, progress, stats)
                        if out.tell() != frames:
                            raise ValueError("净化母带长度不符。")
            if stats["peak"] < 32:
                stats["warnings"].append("净化输出近乎无声，请核对音轨并对比原声。数字静音块已跳过。")
        if stats["clipped"]:
            stats["warnings"].append(f"输出有 {stats['clipped']} 个样本超出 PCM16 范围，请试听检查。")
        progress(1.0, "净化完成" if separation or dereverb else "保留原声")
        _check(cancel)
        stats["seconds"] = time.monotonic() - started
        return stats
    except BaseException as exc:
        if owned:
            dest.unlink(missing_ok=True)
        if isinstance(exc, (InterruptedError, ValueError, KeyboardInterrupt, SystemExit)):
            raise
        raise ValueError(f"音频净化失败，原母带未改动。{exc}") from exc
