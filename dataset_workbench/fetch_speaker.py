"""Explicit download of the pinned ONNX conversion of iic/speech_eres2netv2_sv_zh-cn_16k-common."""

import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

from .speaker import FILENAME, MODEL_DIR, SIZE, check_asset

REVISION = "7829dca2f727a909e19d85983779c16db91a8f98"
URL = f"https://huggingface.co/csukuangfj/speaker-embedding-models/resolve/{REVISION}/{FILENAME}"


def main():
    if MODEL_DIR.resolve() != MODEL_DIR:
        raise ValueError("模型目录不得重定向至其他目录")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    target = MODEL_DIR / FILENAME
    if os.path.lexists(target):
        check_asset(target)
        print(f"已校验 {FILENAME}")
        return
    print(f"下载 {FILENAME}（{SIZE} 字节）", flush=True)
    with tempfile.TemporaryDirectory(dir=MODEL_DIR, prefix=".download-") as tmp:
        partial = Path(tmp) / FILENAME
        with urlopen(URL, timeout=90) as response, partial.open("xb") as output:
            while chunk := response.read(1 << 20):
                if output.tell() + len(chunk) > SIZE:
                    raise ValueError("声纹模型下载内容超过预期长度")
                output.write(chunk)
        check_asset(partial)
        if os.path.lexists(target):
            raise FileExistsError("已有同名声纹模型，已取消覆盖")
        partial.rename(target)
    print(f"已校验 {FILENAME}")


if __name__ == "__main__":
    main()
