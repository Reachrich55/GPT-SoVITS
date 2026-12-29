"""Stream cropped RGB frames on the original container clock; never subtract audio PTS here."""

import math
from collections.abc import Iterable
from fractions import Fraction
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from .media import _local

_OPTIONS = {
    "protocol_whitelist": "file",
    "format_whitelist": "matroska,webm,mov,mp4,m4a,3gp,3g2,mj2,avi,asf,flv,mpeg,mpegts",
}
_PGS = {"pgssub", "hdmv_pgs_subtitle"}


def capability() -> dict:
    try:
        available = find_spec("av") is not None
    except (ValueError, ImportError):
        available = False
    return {"available": available, "model": "PyAV", "reason": "" if available else "未安装 PyAV 视频和图形字幕解码器"}


def _deny_external(url, flags, options):
    raise ValueError("不允许读取容器引用的外部文件或网络资源")


def validate_audio(source: Path, *, index: int, cancel, progress) -> None:
    """Check the selected track before spending time on OCR.

    The PCM decoder concatenates samples, while video/PGS retain their PTS.
    Compare each decoded frame with the cumulative sample clock. Packet duration
    can include a hole, and stream duration is often absent in Matroska.
    """
    if type(index) is not int or index < 0:
        raise ValueError("请先选择 OCR 要对齐的音轨")
    if cancel.is_set():
        raise InterruptedError("已取消音轨时间戳检查")
    try:
        import av
    except ImportError as exc:
        raise ValueError("未安装 PyAV，无法校验 OCR 音轨时间戳") from exc
    try:
        with (
            _local(source).open("rb") as handle,
            av.open(handle, container_options=_OPTIONS, io_open=_deny_external) as container,
        ):
            track = next((s for s in container.streams.audio if s.index == index), None)
            if track is None:
                raise ValueError(f"找不到 OCR 对应的音轨 #{index}")
            origin = expected = None
            message = f"正在检查音轨 #{index} 的时间戳"
            progress(0.0, message)
            last = 0.0
            for frame in container.decode(track):
                if cancel.is_set():
                    raise InterruptedError("已取消音轨时间戳检查")
                if frame.pts is None or not frame.time_base or not frame.sample_rate:
                    raise ValueError(f"音轨 #{index} 缺少时间戳或采样率，无法安全对齐 OCR 字幕")
                pos = frame.pts * frame.time_base
                if origin is None:
                    origin = expected = pos
                # Leave the initial offset to media.prepare. Allow timestamp
                # quantization (notably 44.1 kHz PCM on a 1 ms Matroska clock).
                drift = pos - expected
                if abs(drift) > max(frame.time_base, Fraction(2, 1000)):
                    raise ValueError(
                        f"音轨 #{index} 在约 {float(expected - origin):.3f} 秒处时间戳不连续"
                        f"（偏差 {float(drift * 1000):+.1f} 毫秒），OCR 字幕会错位。请换轨或先修复时间轴。"
                    )
                expected += Fraction(frame.samples, frame.sample_rate)
                if container.duration:
                    ratio = min(0.99, float(expected - origin) * 1_000_000 / container.duration)
                    if ratio >= last + 0.02:
                        progress(ratio, message)
                        last = ratio
            if origin is None:
                raise ValueError(f"音轨 #{index} 没有可对齐的音频帧")
            progress(1.0, "音轨时间戳检查完成")
    except av.error.FFmpegError as exc:
        raise ValueError(f"无法解码音轨 #{index}，请核对音轨和时间戳") from exc


def _ms(pts, time_base):
    if pts is None or not time_base:
        raise ValueError("缺少有效的呈现时间戳，请检查时间轴")
    return math.floor(pts * time_base * 1000 + Fraction(1, 2))


def _roi(region, width, height):
    if width < 1 or height < 1 or width * height > 8192 * 4320:
        raise ValueError("字幕画面尺寸无效或过大")
    x, y, r, b = region
    return (
        math.floor(width * x / 100),
        math.floor(height * y / 100),
        math.ceil(width * r / 100),
        math.ceil(height * b / 100),
    )


def _hard(container, track, region, interval_ms, update):
    selected = None
    next_ms = last = stop = None
    for frame in container.decode(track):
        pos = _ms(frame.pts, frame.time_base)
        update(pos)
        if last is not None and pos < last:
            raise ValueError("视频时间戳回退，请先修复时间轴")
        last = pos
        stop = _ms(frame.pts + frame.duration, frame.time_base) if frame.duration else None
        if next_ms is None:
            next_ms = pos
        if pos < next_ms:
            continue
        if selected is not None:
            yield selected[0], pos, selected[1]
            update(None)
        x, y, r, b = _roi(region, frame.width, frame.height)
        image = frame.to_ndarray(format="rgb24")
        selected = pos, image[y:b, x:r].copy()
        # Anchor the cadence to the first PTS, not the last (possibly late) frame.
        next_ms += ((pos - next_ms) // interval_ms + 1) * interval_ms
    if selected is None:
        raise ValueError("视频轨没有可读取的画面")
    if stop is None and track.average_rate:
        stop = last + round(1000 / track.average_rate)
    if stop is None or stop <= selected[0]:
        raise ValueError("视频末帧缺少有效时长")
    yield selected[0], stop, selected[1]


class _Graphics:
    """PyAV exposes PGS index planes but not their color table or display dimensions."""

    def __init__(self):
        self.width = self.height = 0
        self.palette_id = None
        self.palettes = {}

    def update(self, packet):
        # Read only PCS and PDS metadata. FFmpeg handles image RLE, object
        # reuse, composition, and display-set assembly in decode2().
        data = memoryview(packet)
        pos = 0
        while pos < len(data):
            kind = data[pos]
            size = int.from_bytes(data[pos + 1 : pos + 3], "big")
            pos += 3
            if pos + size > len(data):
                raise ValueError("PGS 图形字幕数据不完整")
            block = data[pos : pos + size]
            pos += size
            if kind == 0x16:
                if len(block) < 11:
                    raise ValueError("PGS 画面描述不完整")
                self.width = int.from_bytes(block[:2], "big")
                self.height = int.from_bytes(block[2:4], "big")
                self.palette_id = block[9]
                if block[7] & 0x80:
                    self.palettes.clear()
            elif kind == 0x14:
                if len(block) < 2 or (len(block) - 2) % 5:
                    raise ValueError("PGS 颜色表不完整")
                table = self.palettes.setdefault(block[0], np.zeros((256, 4), np.uint8))
                colors = np.frombuffer(block[2:], np.uint8).reshape(-1, 5)
                ids, luma, cr, cb, alpha = colors.astype(np.int32).T
                y = (luma - 16) * (255 / 219)
                red, blue = (cr - 128) * (255 / 224), (cb - 128) * (255 / 224)
                kr, kb = (0.2126, 0.0722) if self.height > 576 else (0.299, 0.114)
                r, b = y + 2 * (1 - kr) * red, y + 2 * (1 - kb) * blue
                g = (y - kr * r - kb * b) / (1 - kr - kb)
                table[ids] = np.clip(np.rint(np.stack((r, g, b, alpha), axis=1)), 0, 255)

    def render(self, display, region):
        x, y, r, b = _roi(region, self.width, self.height)
        colors = self.palettes.get(self.palette_id)
        if colors is None:
            raise ValueError("PGS 图形字幕缺少颜色表")
        # Composite transparent glyphs on a contrasting background, without video content.
        bright = np.any((colors[:, 3] > 0) & (colors[:, :3].max(axis=1) >= 128))
        canvas = np.full((b - y, r - x, 3), 0 if bright else 255, dtype=np.uint8)
        for rect in display:
            if rect.type != b"bitmap" or not rect.planes:
                raise ValueError("无法读取 PGS 图形平面")
            x0, y0 = max(x, rect.x), max(y, rect.y)
            x1, y1 = min(r, rect.x + rect.width), min(b, rect.y + rect.height)
            if x0 >= x1 or y0 >= y1:
                continue
            pixels = np.frombuffer(rect.planes[0], np.uint8).reshape(rect.height, rect.width)
            rgba = colors[pixels[y0 - rect.y : y1 - rect.y, x0 - rect.x : x1 - rect.x]]
            target = canvas[y0 - y : y1 - y, x0 - x : x1 - x]
            alpha = rgba[:, :, 3:].astype(np.uint16)
            target[:] = (rgba[:, :, :3] * alpha + target * (255 - alpha) + 127) // 255
        return canvas


def _bitmap(container, track, region, update):
    graphics = _Graphics()
    pending = None
    for packet in container.demux(track):
        if not packet.size:
            continue
        update(None)
        graphics.update(packet)
        display = track.codec_context.decode2(packet)
        if display is None:
            continue  # Incomplete display set, not a clear screen.
        if display.pts == -(1 << 63):
            base = _ms(packet.pts, packet.time_base)
        else:
            base = _ms(display.pts, Fraction(1, 1_000_000))
        pos = base + display.start_display_time
        update(pos)
        if pending is not None:
            start, stop, image = pending
            if pos < start:
                raise ValueError("PGS 字幕时间戳回退")
            if pos > start:
                cutoff = min(stop, pos) if stop is not None else pos
                if cutoff > start:
                    yield start, cutoff, image
                    update(None)
            pending = None
        if display.rects:
            stop = None
            if display.start_display_time < display.end_display_time < 0xFFFFFFFF:
                stop = base + display.end_display_time
            elif packet.duration:
                stop = pos + _ms(packet.duration, packet.time_base)
            pending = pos, stop, graphics.render(display, region)
    if pending is not None:
        if pending[1] is None or pending[1] <= pending[0]:
            raise ValueError("PGS 末条字幕缺少结束时间或清屏标记")
        yield pending


def frames(
    source: Path, *, kind: str, index: int, region: tuple, interval_ms: int, cancel, progress
) -> Iterable[tuple[int, int, np.ndarray]]:
    """Read one absolute stream index. PGS uses display events, not periodic sampling."""
    if kind not in ("hard", "bitmap") or type(index) is not int or index < 0:
        raise ValueError("字幕类型或轨道索引无效")
    if type(interval_ms) is not int or interval_ms <= 0:
        raise ValueError("抽帧间隔须为正整数毫秒")
    if not isinstance(region, (tuple, list)) or len(region) != 4 or not all(type(v) in (int, float) for v in region):
        raise ValueError("请选择左、上、右、下四个百分比坐标")
    if not (0 <= region[0] < region[2] <= 100 and 0 <= region[1] < region[3] <= 100):
        raise ValueError("识别区域须在画面内且面积大于零")
    if cancel.is_set():
        raise InterruptedError("已取消字幕解码")
    try:
        import av
    except ImportError as exc:
        raise ValueError("未安装 PyAV 视频和图形字幕解码器") from exc
    path = _local(source)
    try:
        # Supply the only permitted input ourselves. Even local child resources
        # referenced from an uploaded container may not open another file.
        with (
            path.open("rb") as handle,
            av.open(handle, container_options=_OPTIONS, io_open=_deny_external) as container,
        ):
            track = next((s for s in container.streams if s.index == index), None)
            if track is None:
                raise ValueError("所选字幕或视频轨不存在")
            if kind == "hard" and track.type != "video":
                raise ValueError("硬字幕需要选择视频轨")
            if kind == "bitmap" and (
                track.type != "subtitle" or not track.codec_context or track.codec_context.name not in _PGS
            ):
                raise ValueError("图形字幕目前支持 PGS 轨道")
            last = -1.0

            def update(pos):
                nonlocal last
                if cancel.is_set():
                    raise InterruptedError("已取消字幕解码")
                if pos is not None:
                    elapsed = pos * 1000 - (container.start_time or 0)
                    ratio = max(0, min(0.99, elapsed / container.duration)) if container.duration else 0.0
                    if ratio >= last + 0.01:
                        progress(ratio, "正在读取字幕画面")
                        last = ratio
                        if cancel.is_set():
                            raise InterruptedError("已取消字幕解码")

            iterator = (
                _hard(container, track, region, interval_ms, update)
                if kind == "hard"
                else _bitmap(container, track, region, update)
            )
            yield from iterator
            update(None)
            progress(1.0, "字幕画面读取完成")
    except av.error.FFmpegError as exc:
        raise ValueError("无法解码所选视频或 PGS 轨道，请确认容器和画面完整") from exc
