"""Build a bilingual MKV with video, 32 kHz PCM and an independently decodable PGS track."""

import io
import os
import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / ".workbench-data" / "tests"
WIDTH, HEIGHT = 1280, 720
CUES = ((600, 3600, "你好欢迎使用语音工作台"), (4000, 6600, "Welcome to our English conversation class."))


def _packet(ms, kind, data=b""):
    return struct.pack(">2sIIBH", b"PG", ms * 90, 0, kind, len(data)) + data


def _rle(mask):
    # Non-zero palette indices are literal pixels. Encode transparent runs separately.
    payload = bytearray()
    for line in mask:
        previous = 0
        for index in np.flatnonzero(line):
            count = int(index) - previous
            if count:
                payload.extend((0, 0x40 | count >> 8, count & 255) if count >= 64 else (0, count))
            payload.append(line[index])
            previous = int(index) + 1
        count = len(line) - previous
        if count:
            payload.extend((0, 0x40 | count >> 8, count & 255) if count >= 64 else (0, count))
        payload.extend((0, 0))
    return bytes(payload)


def _pgs(number, begin, end, mask):
    height, width = mask.shape
    x, y = (WIDTH - width) // 2, 578
    display = struct.pack(">HHB", WIDTH, HEIGHT, 0x30)
    composition = display + struct.pack(">HBBBBHBBHH", number, 0x80, 0, 0, 1, 0, 0, 0, x, y)
    window = struct.pack(">BBHHHH", 1, 0, x, y, width, height)
    # BT.709 white, with per-index alpha for the glyphs and transparent background.
    palette = b"\0\0" + b"".join(bytes((i, 235, 128, 128, i)) for i in range(256))
    pixels = _rle(mask)
    image = b"\0\0\0\xc0" + (len(pixels) + 4).to_bytes(3, "big") + struct.pack(">HH", width, height) + pixels
    clear = display + struct.pack(">HBBBB", number + 1, 0, 0, 0, 0)
    return (
        _packet(begin, 0x16, composition)
        + _packet(begin, 0x17, window)
        + _packet(begin, 0x14, palette)
        + _packet(begin, 0x15, image)
        + _packet(begin, 0x80)
        + _packet(end, 0x16, clear)
        + _packet(end, 0x80)
    )


def _audio(dest):
    # Use only the workbench's generated speech fixtures. Never read project media.
    audio = np.zeros(32 * 6600, dtype="<i2")
    for name, start, stop, dest_ms in (
        ("t2-voice.wav", 16000, 107342, 200),
        ("t3-en-1.wav", 0, 83200, 3600),
    ):
        source = DATA / name
        if source.is_file():
            with wave.open(str(source), "rb") as wav:
                if wav.getparams()[:3] != (1, 2, 32000):
                    raise ValueError("需要 32 kHz 单声道测试音频")
                wav.setpos(start)
                signal = np.frombuffer(wav.readframes(stop - start), dtype="<i2")
        else:
            # A fresh checkout may lack the Windows synthesis fixtures.
            signal = np.random.default_rng(dest_ms).integers(-2000, 2001, stop - start, dtype="<i2")
        offset = dest_ms * 32
        audio[offset : offset + len(signal)] = signal
    with wave.open(str(dest), "wb") as wav:
        wav.setparams((1, 2, 32000, 0, "NONE", ""))
        wav.writeframes(audio.tobytes())


def make(dest: Path):
    from PIL import Image, ImageDraw, ImageFont

    from dataset_workbench.media import _tool

    if dest.exists():
        raise FileExistsError(dest)
    folder = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    fonts = [folder / "msyhbd.ttc", folder / "msyh.ttc", Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")]
    font_path = next((path for path in fonts if path.is_file()), None)
    if font_path is None:
        raise FileNotFoundError("未找到微软雅黑或 Noto Sans CJK 测试字体")
    font = ImageFont.truetype(str(font_path), 48)
    blank = Image.new("RGB", (WIDTH, HEIGHT), (12, 20, 35))
    pictures = []
    pgs = bytearray()
    for i, (start, stop, text) in enumerate(CUES):
        mask = Image.new("L", (1184, 96))
        ImageDraw.Draw(mask).text((592, 48), text, fill=255, font=font, anchor="mm")
        pgs.extend(_pgs(i * 2, start, stop, np.asarray(mask)))
        image = blank.copy()
        image.paste((255, 255, 255), (48, 578, 1232, 674), mask)
        pictures.append(image)
    images = []
    for image in [blank, *pictures]:
        output = io.BytesIO()
        image.save(output, format="PNG")
        images.append(output.getvalue())
    frames = bytearray()
    for timestamp in range(200, 7000, 100):
        selected = next((i for i, (a, b, _) in enumerate(CUES, 1) if a <= timestamp < b), 0)
        frames.extend(images[selected])
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix="ocr-") as tmp:
        path = Path(tmp)
        (path / "sub.sup").write_bytes(pgs)
        _audio(path / "clip.wav")
        subprocess.run(
            [
                _tool("ffmpeg"),
                "-v",
                "error",
                "-nostdin",
                "-copyts",
                "-itsoffset",
                "0.2",
                "-f",
                "image2pipe",
                "-framerate",
                "10",
                "-i",
                "pipe:0",
                "-itsoffset",
                "0.4",
                "-i",
                str(path / "clip.wav"),
                "-f",
                "sup",
                "-i",
                str(path / "sub.sup"),
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-map",
                "2:s",
                "-c:v",
                "ffv1",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "copy",
                "-c:s",
                "copy",
                "-avoid_negative_ts",
                "disabled",
                "-fps_mode",
                "passthrough",
                "-n",
                str(path / "sample.mkv"),
            ],
            check=True,
            input=frames,
            timeout=60,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        (path / "sample.mkv").rename(dest)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    target = DATA / "t4-ocr.mkv"
    make(target)
    print(target)
