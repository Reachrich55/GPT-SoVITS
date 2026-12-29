"""Explicit download of the pinned SenseVoice data files; never run on startup."""

import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

from .multilingual import ASSETS, MODEL, MODEL_DIR, check_asset

REVISION = "2365baeacb507f821a0c8120fcee3d484dba7a07"
BASE = f"https://huggingface.co/csukuangfj/{MODEL}/resolve/{REVISION}/"


def main():
    if MODEL_DIR.resolve() != MODEL_DIR:
        raise ValueError("模型目录不得重定向至其他目录")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=MODEL_DIR, prefix=".download-") as tmp:
        for name, (size, _) in ASSETS.items():
            target = MODEL_DIR / name
            if os.path.lexists(target):
                check_asset(target)
            else:
                print(f"下载 {name}（{size} 字节）", flush=True)
                partial = Path(tmp) / name
                with urlopen(BASE + name, timeout=90) as response, partial.open("xb") as output:
                    while chunk := response.read(1 << 20):
                        if output.tell() + len(chunk) > size:
                            raise ValueError(f"文件过大，已中止下载 {name}")
                        output.write(chunk)
                check_asset(partial)
                partial.rename(target)
            print(f"已校验 {name}")


if __name__ == "__main__":
    main()
