"""Ephemeral multi-reference voice matching on the 32 kHz workbench master."""

import hashlib
import threading
from collections.abc import Callable
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter

import numpy as np

from .export import RATE

MODEL = "3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common"
MODEL_DIR = Path(__file__).resolve().parents[1] / ".workbench-data" / "models" / "speaker"
FILENAME = MODEL + ".onnx"
SIZE = 71_441_527
SHA256 = "eda0bf86422a9725a3523d5a1d3d75dedf340664e0ba65cfc1c7b2a78b6cf0b5"
DEFAULT_THRESHOLD = 0.55
# Optional preset from the Mandarin calibration split in speaker_benchmark.py.
# Keep the original threshold for existing projects and uncalibrated domains.
MANDARIN_THRESHOLD = 0.62
REVIEW_MARGIN = 0.05

_WARNINGS = {
    "reference_short": "有参考音短于 2 秒，建议换用较长的独白",
    "reference_clipping": "有参考音至少 1% 的样本达到满幅，可能削波",
    "reference_conflict": "有参考音之间的相似度低于本次阈值，请核对是否同一角色",
    "short_clip": "片段短于 1 秒，声纹证据较少",
    "disagreement": "部分单条参考音的判定与合并判定不一致",
    "borderline": "分数距阈值不超过 0.05，建议试听",
    "robust_adjusted": "原声低于阈值，变速复算达标，请对照原声复听",
    "robust_failed": "短句复算失败，已保留原声判定",
    "unstable_match": "原声达到阈值，但临界复核不稳定，请对照参考音复听",
}


class _VoiceError(ValueError):
    """Safe to display and to include in review data without runtime paths."""


def check_asset(path: Path, *, verify=True):
    if path.resolve() != path or not path.is_file():
        raise _VoiceError("未找到本地 ERes2NetV2 声纹权重")
    if path.stat().st_size != SIZE:
        raise _VoiceError("声纹模型文件长度不符")
    if verify:
        digest = hashlib.sha256()
        with path.open("rb") as src:
            for chunk in iter(lambda: src.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != SHA256:
            raise _VoiceError("声纹模型 SHA-256 校验失败")


def capability() -> dict:
    """Probe local metadata only. Hash and session initialization run on explicit use."""
    try:
        check_asset(MODEL_DIR / FILENAME, verify=False)
        for name in ("sherpa_onnx", "scipy"):
            if find_spec(name) is None:
                raise _VoiceError(f"未安装 {name}")
    except _VoiceError as exc:
        return {"available": False, "model": MODEL, "reason": str(exc)}
    except (OSError, ImportError, ValueError):
        return {"available": False, "model": MODEL, "reason": "无法读取本地声纹模型或依赖"}
    return {"available": True, "model": MODEL, "reason": ""}


availability = capability


def _load():
    import sherpa_onnx
    from scipy.signal import resample_poly

    path = MODEL_DIR / FILENAME
    check_asset(path)
    config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(path), num_threads=2, provider="cpu")
    if not config.validate():
        raise _VoiceError("无法初始化声纹模块配置")
    return sherpa_onnx.SpeakerEmbeddingExtractor(config), resample_poly


def _unit(vector):
    values = np.asarray(vector, dtype=np.float64)
    norm = np.linalg.norm(values)
    if values.ndim != 1 or not np.isfinite(norm) or norm < 1e-10:
        raise _VoiceError("声纹无效，请换用清晰的单人录音")
    return values / norm


def _embed(engine, pcm):
    extractor, resample = engine
    clip = resample(pcm.astype(np.float32) / 32768.0, 1, 2)
    stream = extractor.create_stream()
    stream.accept_waveform(sample_rate=RATE // 2, waveform=clip)
    stream.input_finished()
    if not extractor.is_ready(stream):
        raise _VoiceError("可用音频过短，无法提取声纹")
    return _unit(extractor.compute(stream))


def _pcm(samples):
    return isinstance(samples, np.ndarray) and samples.ndim == 1 and samples.dtype == np.int16


def _signal_error(clip, *, reference=False):
    if not _pcm(clip):
        return "需要 32 kHz 单声道 PCM16"
    if len(clip) < (RATE if reference else RATE // 2):
        return "参考音短于 1 秒" if reference else "片段短于 0.5 秒"
    if len(clip) > 60 * RATE:
        return "音频超过 60 秒，请先拆分"
    # A DC offset is not evidence of voice. Suppress essentially silent inputs
    # rather than accepting arbitrary embeddings from the inference runtime.
    if np.std(clip) < 32768 * 10 ** (-60 / 20):
        return "静音或去直流后电平低于 -60 dBFS"
    return ""


def _enroll(engine, references, checkpoint, progress):
    embeddings = []
    for i, clip in enumerate(references):
        checkpoint()
        error = _signal_error(clip, reference=True)
        if error:
            raise _VoiceError(f"第 {i + 1} 条参考音不可用，{error}")
        if any(np.array_equal(clip, other) for other in references[:i]):
            raise _VoiceError("参考音重复，请提供同一角色的不同片段")
        embeddings.append(_embed(engine, clip))
        progress(0.05 + 0.25 * (i + 1) / len(references), f"声纹注册 {i + 1} / {len(references)}")
    # Normalize each reference independently so duration and vector magnitude
    # cannot disproportionately weight one recording. Nothing is cached.
    return _unit(np.mean(embeddings, axis=0)), np.stack(embeddings)


def _reference_warnings(references, embeddings, threshold):
    codes = []
    if any(len(clip) < 2 * RATE for clip in references):
        codes.append("reference_short")
    if any(np.count_nonzero((clip == -32768) | (clip == 32767)) * 100 >= len(clip) for clip in references):
        codes.append("reference_clipping")
    similarities = embeddings @ embeddings.T
    pairs = similarities[np.triu_indices(len(references), 1)]
    if np.any(np.clip(pairs, -1, 1) < threshold):
        codes.append("reference_conflict")
    return codes


def _review(row, reference_codes, embeddings, query):
    """Keep only plain-language checks. Never return per-reference scores or vectors."""
    codes = reference_codes.copy()
    if row["end"] - row["start"] < RATE:
        codes.append("short_clip")
    votes = np.clip(embeddings @ query, -1, 1) >= row["threshold"]
    if np.any(votes != row["match"]):
        codes.append("disagreement")
    if abs(row["score"] - row["threshold"]) <= REVIEW_MARGIN + 1e-12:
        codes.append("borderline")
    if codes:
        notes = [_WARNINGS[code] for code in codes]
        row.update(warning_codes=codes, warnings=notes, review_hint=True)
        row["reason"] += "。" + "。".join(notes) + "。"


def _variant(row, clip, engine, checkpoint, percent):
    checkpoint()
    # Always resample the original clip. Never borrow neighboring speech.
    signal = engine[1](clip.astype(np.float32), 100, percent)
    audio = np.rint(signal).clip(-32768, 32767).astype("<i2")
    checkpoint()
    row["robust_attempts"] += 1
    query = _embed(engine, audio)
    checkpoint()
    return query


def _retry_short(row, clip, engine, target, references, reference_codes, checkpoint, adaptive=None):
    """Keep the raw verdict, and check speed stability or require a pair for promotion."""
    row.update(raw_score=row["score"], raw_match=row["match"], robust_status="skipped")
    threshold = row["threshold"]
    if row["match"]:
        row["robust_reason"] = "原声已达到阈值"
        if row.get("enhanced_enabled") and not reference_codes:
            adaptive.confirm_match(row, clip)
        return
    if len(clip) >= RATE:
        row["robust_reason"] = "只复算 0.5 秒至不足 1 秒的短句"
        return
    if reference_codes:
        row["robust_reason"] = "参考音有疑点，未复算"
        return
    if adaptive is not None and row["score"] < threshold - adaptive.max_deficit:
        row["robust_reason"] = "原声分数低于阈值超过 0.20，跳过变速复算"
        return
    if adaptive is None and threshold + REVIEW_MARGIN >= 1:
        row["robust_reason"] = "当前阈值不允许额外的确认余量"
        return

    def variant(percent):
        query = _variant(row, clip, engine, checkpoint, percent)
        if adaptive is not None or np.all(np.clip(references @ query, -1, 1) >= threshold):
            return query
        return None

    best = threshold + REVIEW_MARGIN
    selected = []
    try:
        if adaptive is not None:
            best, selected = adaptive.recheck(row, clip, variant)
        else:
            for first, second in ((96, 94), (104, 106)):
                a = variant(first)
                if a is None:
                    continue
                b = variant(second)
                if b is None:
                    continue
                score = float(np.clip(target @ _unit(a + b), -1, 1))
                if score > best + 1e-12:
                    best = score
                    selected = [first, second]
    except InterruptedError:
        raise
    except Exception:  # noqa: BLE001 - keep the prior verdict and protect reference data
        row.update(robust_status="failed", robust_reason=_WARNINGS["robust_failed"])
        code = "robust_failed"
    else:
        if not selected:
            note = "变速复算未满足多参考和分数余量要求，保留原判"
            if adaptive is not None:
                note = "未通过两档变速和多参考一致性检查，保留原判"
                if row.get("slow_attempts"):
                    note = "已追加极短句减速补偿，未通过多参考确认，保留原判"
            row.update(robust_status="unchanged", robust_reason=note)
            return
        rates = f"{selected[0]}% 与 {selected[1]}%"
        note = f"{rates} 两档均通过每条参考音，合并分数与阈值之差大于 0.05"
        if adaptive is not None:
            label = (
                "原始与加噪参考融合，合并分数高出阈值 0.05 以上" if row["adaptive_profile"] == "mixed" else "原始参考"
            )
            if row["adaptive_profile"] == "slow":
                label = "极短句减速补偿，9 dB 加噪参考融合"
            note = f"{label}，{rates} 两档均达标，合并结果通过每条参考音，请复听原声"
        row.update(
            score=best,
            match=True,
            robust_status="adjusted",
            robust_rates=selected,
            robust_reason=note,
        )
        # These hints refer to the original decision, before speed compensation.
        row["warnings"] = [
            "原声比对时，" + note if key in {"disagreement", "borderline"} else note
            for key, note in zip(row["warning_codes"], row["warnings"], strict=True)
        ]
        code = "robust_adjusted"
    row["review_hint"] = True
    row["warning_codes"].append(code)
    row["warnings"].append(_WARNINGS[code])
    row["reason"] = "。".join(row["warnings"]) + "。"


def validate_recheck(robust, adaptive, enhanced, slow=False):
    if type(robust) is not bool:
        raise ValueError("请明确选择是否开启短句声纹复算")
    if type(adaptive) is not bool or (adaptive and not robust):
        raise ValueError("自适应复算需要开启短句声纹复算")
    if type(enhanced) is not bool or (enhanced and not adaptive):
        raise ValueError("噪声与临界复核需要开启自适应复算")
    if type(slow) is not bool or (slow and not enhanced):
        raise ValueError("极短句减速补偿需要开启噪声与临界复核")


def verify(
    samples: np.ndarray,
    intervals: list[tuple[int, int]],
    *,
    references: list[np.ndarray],
    threshold: float = DEFAULT_THRESHOLD,
    cancel: threading.Event,
    progress: Callable[[float, str], None],
    details: bool = False,
    robust: bool = False,
    adaptive: bool = False,
    enhanced: bool = False,
    slow: bool = False,
) -> list[dict]:
    """Optional short-clip rechecking includes the original scores and review hints."""
    validate_recheck(robust, adaptive, enhanced, slow)
    details = details or robust
    if not _pcm(samples):
        raise ValueError("声纹比对需要 32 kHz 单声道 PCM16 母带")
    if type(threshold) not in (int, float) or not -1 <= threshold <= 1:
        raise ValueError("声纹余弦阈值须在 -1 至 1 之间")

    def checkpoint():
        if cancel.is_set():
            raise InterruptedError("已取消声纹比对")

    checkpoint()
    if not intervals:
        return []
    rows = [
        {
            "start": int(a) if isinstance(a, np.integer) else a,
            "end": int(b) if isinstance(b, np.integer) else b,
            "model": MODEL,
            "provider": "cpu",
            "score": None,
            "threshold": threshold,
            "match": None,
            "status": "not_run",
            "reason": "",
            "elapsed_ms": 0,
        }
        for a, b in intervals
    ]
    if details:
        for row in rows:
            row.update(review_hint=False, warnings=[], warning_codes=[])
            if robust:
                row.update(
                    raw_score=None,
                    raw_match=None,
                    robust_status="not_run",
                    robust_reason="原声无有效分数，未复算",
                    robust_attempts=0,
                    robust_rates=[],
                )
                if adaptive:
                    row.update(
                        adaptive_enabled=True,
                        adaptive_reference_attempts=0,
                        adaptive_profile="none",
                    )
                if enhanced:
                    row.update(enhanced_enabled=True)
                if slow:
                    row.update(slow_enabled=True, slow_attempts=0)

    def unavailable(message, status="not_run"):
        checkpoint()
        for row in rows:
            row.update(status=status, reason=message)
        progress(1.0, message)
        checkpoint()
        return rows

    if references is None or len(references) < 2:
        return unavailable("请提供至少两条同一角色的不同参考录音")
    if len(references) > 16:
        return unavailable("一次最多注册 16 条参考录音")
    info = capability()
    if not info["available"]:
        return unavailable(info["reason"])
    progress(0.01, "校验并加载本地 ERes2NetV2 声纹模型")
    checkpoint()
    try:
        engine = _load()
        target, embeddings = _enroll(engine, references, checkpoint, progress)
        reference_codes = _reference_warnings(references, embeddings, threshold) if details else []
    except InterruptedError:
        raise
    except (ImportError, FileNotFoundError):
        return unavailable("缺少声纹模型或运行依赖")
    except _VoiceError as exc:
        return unavailable(str(exc), "failed")
    except Exception as exc:  # noqa: BLE001 - keep native runtime paths and buffers out of saved results
        return unavailable(f"模型加载或注册失败（{type(exc).__name__}）", "failed")

    profile = None
    if slow:
        from .speaker_slow import SlowEnrollment

        profile = SlowEnrollment(engine, references, target, embeddings, threshold, checkpoint)
    elif enhanced:
        from .speaker_enhanced import EnhancedEnrollment

        profile = EnhancedEnrollment(engine, references, target, embeddings, threshold, checkpoint)
    elif adaptive:
        from .speaker_adaptive import AdaptiveEnrollment

        profile = AdaptiveEnrollment(engine, references, target, embeddings, threshold, checkpoint)
    for i, row in enumerate(rows, 1):
        checkpoint()
        started = perf_counter()
        start, end = row["start"], row["end"]
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(samples):
            row.update(status="failed", reason="采样区间无效，请先修正切点")
        elif error := _signal_error(samples[start:end]):
            row["reason"] = error
        else:
            try:
                embedding = _embed(engine, samples[start:end])
                score = float(np.clip(np.dot(target, embedding), -1, 1))
                match = score >= threshold
                reason = "达到参考阈值" if match else "低于参考阈值，请人工试听复核"
                row.update(status="ok", score=score, match=match, reason=reason)
                if details:
                    _review(row, reference_codes, embeddings, embedding)
                if robust:
                    _retry_short(
                        row,
                        samples[start:end],
                        engine,
                        target,
                        embeddings,
                        reference_codes,
                        checkpoint,
                        profile,
                    )
            except InterruptedError:
                raise
            except Exception as exc:  # noqa: BLE001 - isolate individual inference failures
                row.update(
                    status="failed",
                    score=None,
                    match=None,
                    reason=f"本句声纹提取失败（{type(exc).__name__}）",
                )
        row["elapsed_ms"] = round((perf_counter() - started) * 1000, 2)
        checkpoint()
        progress(0.3 + 0.7 * (i / len(rows)), f"声纹比对 {i} / {len(rows)}")
    checkpoint()
    return rows
