"""Explicit installer for CEVA DPDFNet-2 HR (Apache-2.0) from the Sherpa-ONNX release."""

import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

from .denoise import ASSETS, FILENAME, MODEL_DIR, check_asset

URLS = {
    "LICENSE": "https://raw.githubusercontent.com/ceva-ip/DPDFNet/1333776d470f01ecf4a533f098f4e8aeb3d00b89/LICENSE",
    FILENAME: f"https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/{FILENAME}",
}


def main():
    if MODEL_DIR.resolve() != MODEL_DIR:
        raise ValueError("模型目录不得重定向至其他目录")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=MODEL_DIR, prefix=".download-") as folder:
        for name, url in URLS.items():
            target = MODEL_DIR / name
            if os.path.lexists(target):
                check_asset(target)
            else:
                limit = ASSETS[name][0]
                print(f"下载 {name}（{limit} 字节）", flush=True)
                partial = Path(folder) / name
                with urlopen(url, timeout=90) as response:
                    partial.write_bytes(response.read(limit + 1))
                check_asset(partial)
                os.link(partial, target)
            print(f"已校验 {name}")


if __name__ == "__main__":
    main()
