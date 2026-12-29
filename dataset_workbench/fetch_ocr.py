"""Explicit one-time fetch of the PP-OCRv4 ONNX files (Apache-2.0, SWHL/RapidOCR)."""

import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

from .ocr import ASSETS, MODEL_DIR, check_asset

REVISION = "1cfba2e90fc938db55889873735088de210cc173"
BASE = f"https://huggingface.co/SWHL/RapidOCR/resolve/{REVISION}/PP-OCRv4/"


def main():
    if MODEL_DIR.resolve() != MODEL_DIR:
        raise ValueError("OCR 模型目录不得重定向至其他目录")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=MODEL_DIR, prefix=".download-") as tmp:
        for name, (size, _) in ASSETS.items():
            target = MODEL_DIR / name
            if os.path.lexists(target):
                check_asset(target)
            else:
                print(f"下载 {name}（{size} 字节）", flush=True)
                partial = Path(tmp) / name
                with urlopen(BASE + name, timeout=60) as response, partial.open("xb") as output:
                    while chunk := response.read(1 << 20):
                        if output.tell() + len(chunk) > size:
                            raise ValueError(f"文件过大，已中止下载 {name}")
                        output.write(chunk)
                check_asset(partial)
                partial.rename(target)
            print(f"已校验 {name}")


if __name__ == "__main__":
    main()
