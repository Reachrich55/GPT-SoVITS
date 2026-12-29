"""Explicit installation of the public Sherpa ONNX segmentation model (MIT, CNRS)."""

import hashlib
import io
import os
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlopen

from .overlap import ASSETS, MODEL, MODEL_DIR, check_asset

# https://k2-fsa.github.io/sherpa/onnx/speaker-diarization/models.html
URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/{MODEL}.tar.bz2"
ARCHIVE_SIZE = 6_958_444
ARCHIVE_SHA256 = "24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488"


def main():
    if MODEL_DIR.resolve() != MODEL_DIR:
        raise ValueError("模型目录不得重定向至其他目录")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    missing = []
    for name in ASSETS:
        if os.path.lexists(MODEL_DIR / name):
            check_asset(MODEL_DIR / name)
        else:
            missing.append(name)
    if missing:
        print(f"下载公开的 Sherpa ONNX 分割模型包（{ARCHIVE_SIZE} 字节，MIT，© 2022 CNRS）", flush=True)
        with urlopen(URL, timeout=90) as response:
            data = response.read(ARCHIVE_SIZE + 1)
        if len(data) != ARCHIVE_SIZE or hashlib.sha256(data).hexdigest() != ARCHIVE_SHA256:
            raise ValueError("重叠语音模型归档校验失败")
        with (
            tempfile.TemporaryDirectory(dir=MODEL_DIR, prefix=".download-") as tmp,
            tarfile.open(fileobj=io.BytesIO(data), mode="r:bz2") as archive,
        ):
            for name in missing:
                member = archive.getmember(f"{MODEL}/{name}")
                if not member.isfile() or member.size != ASSETS[name][0]:
                    raise ValueError(f"归档条目无效 {name}")
                partial = Path(tmp) / name
                with archive.extractfile(member) as source:
                    partial.write_bytes(source.read())
                check_asset(partial)
            for name in missing:
                os.link(Path(tmp) / name, MODEL_DIR / name)
    print(f"已校验 {MODEL}、模型说明及 MIT 许可文件。")


if __name__ == "__main__":
    main()
