"""Explicitly install the pinned UVR Voc_FT ONNX file. Never run on import."""

import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

from .cleaning import MODEL, MODEL_BYTES, checked_model

URL = "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/" + MODEL.name


def main():
    if MODEL.parent.resolve() != MODEL.parent:
        raise ValueError("模型目录不得重定向至其他目录。")
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(MODEL):
        checked_model(MODEL)
    else:
        print(f"下载 {MODEL.name}（{MODEL_BYTES} 字节）", flush=True)
        with tempfile.TemporaryDirectory(dir=MODEL.parent, prefix=".download-") as tmp:
            partial = Path(tmp) / MODEL.name
            with urlopen(URL, timeout=90) as response, partial.open("xb") as output:
                while chunk := response.read(1 << 20):
                    if output.tell() + len(chunk) > MODEL_BYTES:
                        raise ValueError("模型超出预期大小，已中止下载。")
                    output.write(chunk)
            checked_model(partial)
            # Publish only the verified file, without replacing an existing one.
            os.link(partial, MODEL)
    print(f"已校验 {MODEL.name}")


if __name__ == "__main__":
    main()
