"""CPU subtitle OCR using the Chinese/English PP-OCRv4 ONNX models from RapidOCR."""

import hashlib
import threading
import unicodedata
from collections.abc import Callable, Iterable
from importlib.util import find_spec
from pathlib import Path

import numpy as np

MODEL = "PP-OCRv4 · 中英文"
MODEL_DIR = Path(__file__).resolve().parents[1] / ".workbench-data" / "models" / "ocr"
DET = "ch_PP-OCRv4_det_infer.onnx"
REC = "ch_PP-OCRv4_rec_infer.onnx"
ASSETS = {
    DET: (4745517, "d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9"),
    REC: (10857958, "48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b"),
}


def check_asset(path: Path, *, verify=True) -> None:
    size, digest = ASSETS[path.name]
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"未找到 OCR 模型 {path.name}")
    if path.stat().st_size != size:
        raise ValueError(f"OCR 模型文件不完整 {path.name}")
    if verify:
        actual = hashlib.sha256()
        with path.open("rb") as src:
            for block in iter(lambda: src.read(1 << 20), b""):
                actual.update(block)
        if actual.hexdigest() != digest:
            raise ValueError(f"OCR 模型校验失败 {path.name}")


def capability() -> dict:
    """Only inspect local metadata. Loading the OCR engines is always explicit."""
    try:
        for name in ASSETS:
            check_asset(MODEL_DIR / name, verify=False)
        for module in ("onnxruntime", "scipy", "PIL"):
            if find_spec(module) is None:
                raise ValueError(f"未安装 OCR 依赖 {module}")
    except (OSError, ImportError):
        return {"available": False, "model": MODEL, "reason": "无法读取 OCR 模型或依赖"}
    except ValueError as exc:
        return {"available": False, "model": MODEL, "reason": str(exc)}
    return {"available": True, "model": MODEL, "reason": ""}


def _checkpoint(cancel):
    if cancel.is_set():
        raise InterruptedError("已取消字幕识别")


def _lines(probability, width, height):
    """Find horizontal text bands in the detector's shrunken probability map."""
    from scipy import ndimage

    h, w = probability.shape
    labels, _ = ndimage.label(probability >= 0.30)
    boxes = []
    for index, (y, x) in enumerate(ndimage.find_objects(labels), 1):
        if y.stop - y.start < 4 or x.stop - x.start < 3:
            continue
        values = probability[y, x][labels[y, x] == index]
        if len(values) < 16 or values.mean() < 0.65:
            continue
        boxes.append((x.start, y.start, x.stop, y.stop))

    # DB may split one sentence into pieces. Group them before recognition,
    # keeping separate baselines in reading order and limiting noisy regions.
    rows = []
    for left, top, right, bottom in sorted(boxes, key=lambda b: b[1]):
        if rows and rows[-1][3] - top >= min(bottom - top, rows[-1][3] - rows[-1][1]) / 2:
            x0, y0, x1, y1 = rows.pop()
            rows.append((min(left, x0), y0, max(right, x1), max(bottom, y1)))
        else:
            rows.append((left, top, right, bottom))
    for i, (left, top, right, bottom) in enumerate(rows[:8]):
        # Restore glyph margins but keep neighboring lines out of this crop.
        margin = (bottom - top) * 0.9
        upper = (rows[i - 1][3] + top) / 2 if i else 0
        lower = (rows[i + 1][1] + bottom) / 2 if i + 1 < len(rows) else h
        box = (
            round(max(0, left - margin) * width / w),
            round(max(upper, top - margin) * height / h),
            round(min(w, right + margin) * width / w),
            round(min(lower, bottom + margin) * height / h),
        )
        if box[2] - box[0] >= 3 and box[3] - box[1] >= 5:
            yield box


def _ctc(probabilities, alphabet):
    """Score the emitted characters, excluding CTC blanks and repeated frames."""
    ids = probabilities.argmax(axis=1)
    keep = (ids != 0) & np.r_[True, ids[1:] != ids[:-1]]
    text = "".join(alphabet[i] for i in ids[keep]).strip()
    if not any(c.isalnum() for c in text):
        return "", 0.0
    score = float(probabilities.max(axis=1)[keep].mean())
    if not np.isfinite(score) or score < (0.95 if len(text) == 1 else 0.80):
        return "", 0.0
    return text, min(score, 1.0)


class _Engine:
    def __init__(self):
        import onnxruntime as ort

        for name in ASSETS:
            check_asset(MODEL_DIR / name)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.detector, self.reader = [
            ort.InferenceSession(str(MODEL_DIR / name), opts, providers=["CPUExecutionProvider"]) for name in (DET, REC)
        ]
        characters = self.reader.get_modelmeta().custom_metadata_map["character"]
        self.alphabet = ["", *characters.splitlines(), " "]
        if len(self.alphabet) != self.reader.get_outputs()[0].shape[-1]:
            raise ValueError("OCR 字表与识别模型不匹配")
        self.previous = None
        self.result = ("", 0.0)

    def _detect(self, image):
        from PIL import Image

        width, height = image.size
        scale = min(960 / max(image.size), max(1, min(2, 128 / height)))
        size = tuple(32 * max(1, round(n * scale / 32)) for n in image.size)
        # The pinned PaddleOCR models expect BGR, not the RGB decoder format.
        bgr = np.asarray(image.resize(size, Image.Resampling.BILINEAR), dtype=np.float32)[:, :, ::-1]
        bgr /= 255.0
        bgr -= (0.485, 0.456, 0.406)
        bgr /= (0.229, 0.224, 0.225)
        p = self.detector.run(None, {"x": bgr.transpose(2, 0, 1)[None]})[0]
        return _lines(p[0, 0], width, height)

    def _read(self, line):
        from PIL import Image

        width = max(1, min(1600, round(48 * line.width / line.height)))
        resized = line.resize((width, 48), Image.Resampling.BILINEAR)
        bgr = np.asarray(resized, dtype=np.float32)[:, :, ::-1]
        batch = np.zeros((1, 3, 48, max(width, 320)), dtype=np.float32)
        batch[0, :, :, :width] = bgr.transpose(2, 0, 1) / 127.5 - 1
        return _ctc(self.reader.run(None, {"x": batch})[0][0], self.alphabet)

    def scan(self, rgb, cancel):
        from PIL import Image, ImageChops

        image = Image.fromarray(rgb)
        # Compare with the last *decoded* picture so a slow fade cannot accumulate.
        if self.previous is not None and self.previous.size == image.size:
            diff = ImageChops.difference(image, self.previous)
            if max(hi for _, hi in diff.getextrema()) <= 10:
                return self.result
        self.previous = image
        parts = []
        if max(hi - lo for lo, hi in image.getextrema()) >= 20:
            for box in self._detect(image):
                _checkpoint(cancel)
                text, confidence = self._read(image.crop(box))
                if text:
                    parts.append((text, confidence))
        length = sum(len(text) for text, _ in parts)
        confidence = sum(len(text) * p for text, p in parts) / length if length else 0.0
        self.result = (" ".join(text for text, _ in parts), confidence)
        return self.result


def recognize(
    frames: Iterable[tuple[int, int, np.ndarray]],
    *,
    cancel: threading.Event,
    progress: Callable[[float, str], None],
) -> list[dict]:
    """Return subtitle events in absolute milliseconds. Never offset them to the audio track here."""
    _checkpoint(cancel)
    info = capability()
    if not info["available"]:
        raise ValueError(info["reason"])
    progress(0.0, "加载中英文字幕识别模型")
    _checkpoint(cancel)
    engine = _Engine()
    _checkpoint(cancel)
    events = []
    last_start = previous = None
    total = len(frames) if hasattr(frames, "__len__") else None
    for number, (start, end, rgb) in enumerate(frames, 1):
        _checkpoint(cancel)
        if (
            type(start) is not int
            or type(end) is not int
            or start >= end
            or (last_start is not None and start < last_start)
        ):
            raise ValueError("字幕帧必须按时间排列，且具有有效的毫秒区间")
        if (
            not isinstance(rgb, np.ndarray)
            or rgb.dtype != np.uint8
            or rgb.ndim != 3
            or rgb.shape[2] != 3
            or not rgb.size
        ):
            raise ValueError("字幕帧需为非空 RGB uint8 图像")
        last_start = start
        text, score = engine.scan(rgb, cancel)
        _checkpoint(cancel)
        key = " ".join(unicodedata.normalize("NFKC", text).split())
        if key:
            # An explicit blank or a gap always separates two utterances, even
            # if the speaker later repeats exactly the same line.
            if previous == key and start <= events[-1]["end_ms"]:
                event = events[-1]
                event["end_ms"] = max(event["end_ms"], end)
                event["frames"] += 1
                event["confidence"] += (score - event["confidence"]) / event["frames"]
            else:
                events.append({"start_ms": start, "end_ms": end, "text": text, "confidence": score, "frames": 1})
        previous = key
        progress(number / total if total else 0.0, f"已读取 {number} 帧，识别到 {len(events)} 条字幕")
        _checkpoint(cancel)
    progress(1.0, f"字幕识别完成，共 {len(events)} 条")
    _checkpoint(cancel)
    return events
