"""Local, transcript-constrained CTC alignment of the current, original-language text."""

import itertools
import re
import unicodedata
from importlib.util import find_spec
from time import perf_counter

import numpy as np

from . import multilingual
from .export import RATE

HOP = 6 * RATE // 100
MAX_SECONDS = 30
MODEL = "SenseVoiceSmall int8 · CTC"


def capability():
    try:
        for name in multilingual.ASSETS:
            multilingual.check_asset(multilingual.MODEL_DIR / name, verify=False)
        for name in ("onnxruntime", "kaldi_native_fbank", "scipy"):
            if find_spec(name) is None:
                raise ValueError(f"未安装 {name}")
    except (ImportError, OSError, ValueError) as exc:
        return {"available": False, "model": MODEL, "reason": str(exc)}
    return {"available": True, "model": MODEL, "reason": ""}


def transcript(row):
    # Never fall back to subtitle or ASR here. Training text is the only target.
    text = unicodedata.normalize("NFKC", row["text"]).casefold().strip()
    if not text:
        raise ValueError("没有原语训练文本，请先识别或录入台词")
    if row.get("reference_only") and text == unicodedata.normalize("NFKC", row["subtitle"]).casefold().strip():
        raise ValueError("参考字幕不能作为对齐原文")
    if len(text) > 1024:
        raise ValueError("台词太长，请先拆分")
    lang = row["language"]
    kana = bool(re.search("[ぁ-ヿ]", text))
    hangul = bool(re.search("[가-힣]", text))
    han = bool(re.search("[㐀-鿿]", text))
    if not {
        "JA": kana and not hangul,
        "ZH": han and not (kana or hangul),
        "YUE": han and not (kana or hangul),
        "EN": bool(re.search("[a-z]", text)) and not (kana or hangul or han),
        "KO": hangul and not kana,
    }.get(lang):
        raise ValueError("文字与语种不匹配或原语不明确，日语需包含假名")
    if any(c.isnumeric() and not c.isalpha() for c in text):
        raise ValueError("请先把数字写成原语读法")
    cleaned = "".join(c if c.isalpha() or c == "'" else " " for c in text)
    return ("▁" if lang in ("EN", "KO") else "").join(cleaned.split())


def viterbi(scores, ids):
    """Highest probability CTC path with blanks between identical consecutive labels."""
    if not ids or len(ids) + sum(a == b for a, b in itertools.pairwise(ids)) > len(scores):
        raise ValueError("有效帧不足，无法容纳完整台词")
    states = np.zeros(2 * len(ids) + 1, dtype=int)
    states[1::2] = ids
    skip = np.zeros(len(states), dtype=bool)
    skip[3::2] = states[3::2] != states[1:-2:2]
    back = np.zeros((len(scores), len(states)), dtype=np.uint8)
    paths = np.full((3, len(states)), -np.inf)
    best = paths[0]
    best[0] = 0.0
    for t, frame in enumerate(scores):
        paths[1, 1:] = best[:-1]
        paths[2, 2:] = best[:-2]
        paths[2, ~skip] = -np.inf
        back[t] = paths.argmax(axis=0)
        best[:] = paths.max(axis=0) + frame[states]
    state = int(best[-2:].argmax()) + len(states) - 2
    if not np.isfinite(best[state]):
        raise ValueError("找不到完整对齐路径")
    path = np.empty(len(scores), dtype=int)
    for t in reversed(range(len(scores))):
        path[t] = state
        state -= int(back[t, state])
    return [int(np.flatnonzero(path == 2 * i + 1)[0]) for i in range(len(ids))]


def _pieces(text, vocab, scores):
    # The ONNX export has a vocabulary but no SentencePiece encoder. Choose an
    # exact spelling, preferring subwords with emission evidence in this clip.
    peaks = scores.max(axis=0)
    best = {0: (0.0, [])}
    for i in range(len(text)):
        if i not in best:
            continue
        cost, ids = best[i]
        for j in range(i + 1, min(len(text), i + 32) + 1):
            key = text[i:j]
            choices = vocab.get(key, [])
            if not i:
                choices = choices + vocab.get("▁" + key, [])
            if choices:
                token = max(choices, key=peaks.__getitem__)
                score = cost + float(peaks[token]) - 0.01
                if j not in best or score > best[j][0]:
                    best[j] = score, ids + [token]
    if len(text) not in best:
        raise ValueError("词表无法完整表示台词，请核对拼写和读音")
    return best[len(text)][1]


class Engine:
    def __init__(self):
        import onnxruntime as ort

        d = multilingual.MODEL_DIR
        for name in multilingual.ASSETS:
            multilingual.check_asset(d / name)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        self.session = ort.InferenceSession(str(d / "model.int8.onnx"), options, providers=["CPUExecutionProvider"])
        self.meta = self.session.get_modelmeta().custom_metadata_map
        self.mean = np.fromstring(self.meta["neg_mean"], sep=",", dtype=np.float32)
        self.scale = np.fromstring(self.meta["inv_stddev"], sep=",", dtype=np.float32)
        self.tokens, self.vocab = {}, {}
        for line in (d / "tokens.txt").read_text("utf8").splitlines():
            piece, index = line.rsplit(" ", 1)
            if int(index) > 2 and not piece.startswith("<"):
                self.tokens[int(index)] = piece
                self.vocab.setdefault(piece.casefold(), []).append(int(index))

    def _scores(self, audio, language):
        import kaldi_native_fbank as knf
        from scipy.signal import resample_poly

        opts = knf.FbankOptions()
        opts.frame_opts.dither = 0
        opts.frame_opts.window_type = "hamming"
        opts.mel_opts.num_bins = 80
        fbank = knf.OnlineFbank(opts)
        fbank.accept_waveform(16000, resample_poly(audio.astype(np.float32), 1, 2).tolist())
        mel = np.stack([fbank.get_frame(i) for i in range(fbank.num_frames_ready)])
        # SenseVoice v2 expects 7 stacked frames, a 6 frame stride and raw PCM amplitude.
        index = np.arange(0, len(mel), 6)[:, None] + np.arange(-3, 4)
        features = mel[index.clip(0, len(mel) - 1)].reshape(-1, 560)
        inputs = {
            "x": ((features + self.mean) * self.scale)[None],
            "x_length": np.array([len(features)], np.int32),
            "language": np.array([self.meta["lang_" + language.lower()]], np.int32),
            "text_norm": np.array([self.meta["without_itn"]], np.int32),
        }
        # Skip the four non-acoustic control outputs.
        scores = self.session.run(["logits"], inputs)[0][0, 4:]
        scores -= scores.max(axis=1, keepdims=True)
        scores -= np.log(np.exp(scores).sum(axis=1, keepdims=True))
        return scores

    def align(self, audio, row, text):
        scores = self._scores(audio, row["language"])
        ids = _pieces(text, self.vocab, scores)
        frames = viterbi(scores, ids)
        log_probs = scores[frames, ids]
        support = float(np.exp(log_probs.mean()))
        # A perfect match to just the last phrase is not a full transcript.
        # Also require the path to explain strong nonblank acoustic peaks.
        greedy = scores.argmax(axis=1)
        peaks = np.flatnonzero((greedy != 0) & (greedy != np.r_[0, greedy[:-1]]) & (scores.max(axis=1) > np.log(0.55)))
        covered = sum(
            any(label == greedy[p] and abs(t - p) <= 1 for label, t in zip(ids, frames, strict=True)) for p in peaks
        )
        if not len(peaks) or covered / len(peaks) < 0.8 or support < 0.15 or np.mean(log_probs < -4) > 0.2:
            raise ValueError("原文与声音匹配证据不足，保留原切点，请核对语种、漏字和时间轴")
        anchors = [
            {"piece": self.tokens[label], "sample": row["start"] + t * HOP, "probability": float(np.exp(p))}
            for t, label, p in zip(frames, ids, log_probs, strict=True)
        ]
        return anchors, support


def align(samples, rows, *, trim, cancel, progress):
    """Return token anchors, never invented word ends. Optional cuts can only shrink a row."""
    engine = None
    error = capability()["reason"]
    results = []
    for i, row in enumerate(rows):
        if cancel.is_set():
            raise InterruptedError()
        progress(i / len(rows), f"原语强制对齐 · {i + 1}/{len(rows)}")
        start, end = row["start"], row["end"]
        began = perf_counter()
        result = {
            "status": "not_run",
            "start": start,
            "end": end,
            "before": [start, end],
            "text": row["text"],
            "language": row["language"],
            "model": MODEL,
            "anchors": [],
            "reason": "",
        }
        try:
            if error:
                raise ValueError(error)
            text = transcript(row)
            if not 0 <= start < end <= len(samples) or not RATE // 5 <= end - start <= MAX_SECONDS * RATE:
                raise ValueError("需有效的 0.2 至 30 秒句子，请先修正切点或拆分")
            if not np.any(samples[start:end]):
                raise ValueError("全段静音，无法对齐")
            result["status"] = "failed"
            if engine is None:
                try:
                    engine = Engine()
                except Exception as exc:
                    error = f"无法加载本地对齐模型，{exc}"
                    raise ValueError(error) from exc
            anchors, support = engine.align(samples[start:end], row, text)
            reason = "已定位原文，保留原切点"
            if trim and row.get("boundary_locked"):
                reason = "仅记录原文位置，已保护手工切点"
            elif trim:
                # CTC peaks are approximate. Only remove quiet margins outside
                # the supported text. Never expand, overlap a neighbor or crop a loud tail.
                a = max(start, anchors[0]["sample"] - RATE * 12 // 100)
                b = min(end, anchors[-1]["sample"] + RATE * 30 // 100)
                active = np.flatnonzero(np.abs(samples[start:end].astype(np.int32)) >= 150)
                if active.size:
                    a = min(a, start + int(active[0]))
                    b = max(b, start + int(active[-1]) + 1)
                    result.update(start=a, end=b)
                    if (a, b) != (start, end):
                        reason = "按原文定位收紧首尾静音，请试听复核"
            result.update(status="ok", anchors=anchors, support=support, reason=reason)
        except InterruptedError:
            raise
        except Exception as exc:  # noqa: BLE001 - retain other rows on a per-clip inference failure
            result["reason"] = str(exc) or "强制对齐失败"
        result["elapsed_ms"] = round((perf_counter() - began) * 1000)
        results.append(result)
    return results
