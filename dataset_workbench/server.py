"""Single-user loopback HTTP interface. Browser clients pass opaque IDs, never paths."""

import argparse
import io
import json
import re
import tempfile
import threading
import traceback
import wave
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import numpy as np

from . import (
    asr,
    cleaning,
    denoise,
    export,
    forced,
    media,
    multilingual,
    overlap,
    speaker,
    subtitle_import,
)
from .processing import Preview
from .project import Project, identifier, json_bytes

STATIC = Path(__file__).parent / "static"
ROOT = Path(__file__).resolve().parents[1] / ".workbench-data"
ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/processing.js": ("processing.js", "text/javascript"),
    "/assessment.js": ("assessment.js", "text/javascript"),
    "/review.js": ("review.js", "text/javascript"),
    "/queue.js": ("queue.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
}


def _demo(root, temp):
    # Use a clean test tone for the normal rows. Modulated random noise really
    # does trigger the intermittent detector, obscuring the two demo defects.
    with tempfile.TemporaryDirectory(dir=temp) as folder:
        source = Path(folder) / "合成样例.wav"
        sub = source.with_suffix(".srt")
        times = np.arange(160000) / 32000
        envelope = (0.6 + 0.3 * np.sin(18 * times)) * np.square(np.sin(9 * times))
        phase = 2 * np.pi * (185 * times + 9 * times**2)
        signal = (8200 * np.sin(phase) + 3100 * np.sin(2 * phase)) * envelope
        signal[76800:108800] = 0
        signal[126000] = 32767
        with wave.open(str(source), "wb") as f:
            f.setparams((1, 2, 32000, 0, "NONE", "not compressed"))
            f.writeframes(signal.astype("<i2").tobytes())
        sub.write_text(
            "1\n00:00:00,000 --> 00:00:01,000\n第一段测试信号。\n\n"
            "2\n00:00:01,000 --> 00:00:02,400\n这是第二段。\n\n"
            "3\n00:00:02,400 --> 00:00:03,400\n这里是静音。\n\n"
            "4\n00:00:03,400 --> 00:00:05,000\n最后一段包含满幅采样点。\n",
            encoding="utf-8",
        )
        return Project.create(root, source, subtitle=sub, speaker="示例")


class Workspace:
    def __init__(self, root, temp):
        self.projects = root / "projects"
        self.projects.mkdir(parents=True, exist_ok=True)
        self.temp = temp
        self.uploads = {}
        self.current = None
        self.confirmation = None
        self.job = None
        self.lock = threading.Lock()

    def upload(self, name, stream, length):
        if (
            not name
            or name in (".", "..")
            or name != Path(name).name
            or re.search(r'[\x00-\x1f\\/:*?"<>|]', name)
            or Path(name).is_reserved()
        ):
            raise ValueError("素材文件名无效")
        token = identifier()
        path = self.temp / token / name
        path.parent.mkdir()
        try:
            with path.open("xb") as output:
                remaining = length
                while remaining:
                    block = stream.read(min(1 << 20, remaining))
                    if not block:
                        raise ValueError("上传中断")
                    output.write(block)
                    remaining -= len(block)
        except BaseException:
            path.unlink(missing_ok=True)
            path.parent.rmdir()
            raise
        self.uploads[token] = path
        return {"token": token}

    def enroll(self, stream, size, args):
        """One upload transaction. A truncated body cannot leave a partial enrollment."""
        robust, adaptive = args.get("robust", False), args.get("adaptive", False)
        enhanced = args.get("enhanced", False)
        slow = args.get("slow", False)
        speaker.validate_recheck(robust, adaptive, enhanced, slow)
        lengths = args["lengths"]
        if (
            not isinstance(lengths, list)
            or not 2 <= len(lengths) <= 16
            or any(type(n) is not int or n <= 0 for n in lengths)
            or sum(lengths) != size
        ):
            raise ValueError("请核对参考音的数量和大小")
        references = []
        try:
            for n in lengths:
                references.append(self.upload("reference.wav", stream, n)["token"])
            with self.lock:
                return self._process(
                    "process",
                    {
                        "project": args["project"],
                        "revision": args["revision"],
                        "kind": "speaker",
                        "references": references,
                        "threshold": args["threshold"],
                        "robust": robust,
                        "adaptive": adaptive,
                        "enhanced": enhanced,
                        "slow": slow,
                    },
                )
        finally:
            # Once Preview has taken ownership, these tokens no longer exist.
            for token in references:
                self.discard(token)

    def _list(self):
        items = []
        for path in self.projects.glob("*/project.json"):
            if not re.fullmatch("[0-9a-f]{32}", path.parent.name):
                continue
            try:
                data = json.loads(path.read_bytes())
                items.append(
                    {
                        "id": path.parent.name,
                        "name": data["name"],
                        "count": len(data["segments"]),
                        "revision": data["revision"],
                        "updated": data["updated"],
                    }
                )
            except (OSError, KeyError, ValueError, TypeError):
                items.append(
                    {"id": path.parent.name, "name": "损坏的工程，请检查 project.json", "updated": "", "count": 0}
                )
        return sorted(items, key=lambda item: item["updated"], reverse=True)

    def discard(self, token):
        path = self.uploads.pop(token, None)
        if path:
            path.unlink(missing_ok=True)
            path.parent.rmdir()

    def _process(self, action, arg):
        if action == "process":
            if self.job:
                if self.job.thread.is_alive():
                    raise ValueError("上一次处理尚未结束，请稍后重试")
                self.job.cleanup()
            job = Preview(self, arg)
            self.job = job
            job.thread.start()
            return {"job": job.id}
        job = self.job
        if not job or job.id != arg["job"]:
            raise ValueError("预览已过期，请重新运行")
        if action == "process_cancel" or job.cancel.is_set():
            return job.stop()
        if action == "process_status":
            return job.status()
        if action == "process_audio":
            return job.listen(arg["which"], arg["start"])
        if action == "process_apply":
            response = job.apply(self)
            self.job = None
            self.confirmation = None
            return response
        raise ValueError("无效的处理请求")

    def close(self):
        if self.job:
            self.job.cancel.set()
            self.job.thread.join()
            self.job.cleanup()

    def dispatch(self, action, arg):
        if action == "capabilities":
            return {
                **cleaning.availability(),
                "asr": asr.availability(),
                "multilingual": multilingual.capability(),
                "forced": forced.capability(),
                "speaker": {
                    **speaker.capability(),
                    "default_threshold": speaker.DEFAULT_THRESHOLD,
                    "mandarin_threshold": speaker.MANDARIN_THRESHOLD,
                },
                "overlap": overlap.capability(),
                "ocr": subtitle_import.capability(),
                "denoise": denoise.capability(),
            }
        if action in ("process", "process_status", "process_audio", "process_cancel", "process_apply"):
            return self._process(action, arg)
        if action == "list":
            return self._list()
        if action == "discard":
            self.discard(arg["token"])
            return {}
        if action in ("probe", "track", "create"):
            source = self.uploads[arg["token"]]
            if action == "probe":
                return media.probe(source)
            if action == "track":
                return media.preview(source, arg["audio_index"])
            sub = self.uploads[arg["subtitle"]] if arg.get("subtitle") else None
            if sub == source or type(arg["reference_only"]) is not bool:
                raise ValueError("请重新选择素材和字幕用途")
            self.current = Project.create(
                self.projects,
                source,
                speaker=arg["speaker"],
                language=arg["language"],
                reference_only=arg["reference_only"],
                audio_index=arg["audio_index"],
                subtitle=sub,
                subtitle_index=arg.get("subtitle_index"),
                offset_ms=arg["offset_ms"],
            )
            for path in (source, sub):
                if path:
                    self.discard(path.parent.name)
            return self.current.view()
        if action == "demo":
            self.current = _demo(self.projects, self.temp)
            return self.current.view()
        if action == "open":
            self.current = Project.open(self.projects, arg["project"])
            return self.current.view()
        pr = self.current
        if pr is None or arg["project"] != pr.data["id"] or arg["revision"] != pr.data["revision"]:
            raise ValueError("当前工程已切换或更新，请重新打开")
        if action == "edit":
            focus = pr.edit(arg)
            return {"project": pr.view(), "selected": focus}
        if action == "history":
            return pr.data["history"]
        if action in ("peaks", "audio"):
            start, end = arg["start"], arg["end"]
            if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(pr.samples):
                raise ValueError("试听区间无效")
            samples = pr.samples[start:end]
            if action == "peaks":
                bins = np.linspace(0, len(samples), min(len(samples), 2400), endpoint=False, dtype=int)
                return np.column_stack(
                    (np.minimum.reduceat(samples, bins), np.maximum.reduceat(samples, bins))
                ).tolist()
            if len(samples) > 32000 * 180:
                raise ValueError("单次试听最多 180 秒")
            buf = io.BytesIO()
            with wave.open(buf, "wb") as out:
                out.setparams((1, 2, 32000, 0, "NONE", "not compressed"))
                out.writeframes(samples.tobytes())
            return buf.getvalue()
        if action == "preview":
            token = identifier()
            batch = pr.directory / "exports" / (datetime.now().strftime("%Y%m%d-%H%M%S-") + token[:8])
            plan = export.preview(pr.data, pr.directory, batch)
            self.confirmation = (pr.data["id"], pr.data["revision"], token, batch)
            return dict(plan, token=token)
        if action == "export":
            if not self.confirmation or self.confirmation[:3] != (arg["project"], arg["revision"], arg["token"]):
                raise ValueError("导出预览已失效，请重新核对")
            batch = self.confirmation[3]
            self.confirmation = None
            if not batch.resolve().is_relative_to(pr.directory.resolve()):
                raise ValueError("导出位置必须在当前工程内")
            if json.loads((pr.directory / "project.json").read_bytes())["revision"] != arg["revision"]:
                raise ValueError("工程已更新，请重新打开后核对导出")
            return export.export_batch(pr.data, pr.directory, batch)
        raise ValueError("无效的请求")


class Handler(BaseHTTPRequestHandler):
    def respond(self, content, mime, code=200):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; media-src 'self' blob:; "
            "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'",
        )
        self.end_headers()
        self.wfile.write(content)

    def local(self):
        host = f"127.0.0.1:{self.server.server_port}"
        return self.headers.get("Host") == host and self.headers.get("Origin", f"http://{host}") == f"http://{host}"

    def do_GET(self):
        if not self.local() or self.path not in ASSETS:
            return self.send_error(404)
        name, mime = ASSETS[self.path]
        self.respond((STATIC / name).read_bytes(), mime + "; charset=utf-8")

    def do_POST(self):
        if not self.local() or self.headers.get("X-Workbench") != "1" or not self.path.startswith("/api/"):
            return self.send_error(403)
        try:
            ws = self.server.workspace
            action = self.path[5:]
            size = int(self.headers["Content-Length"])
            if size < 0 or (action not in ("upload", "enroll") and size > 2**20):
                raise ValueError("请求大小无效")
            if action == "upload":
                result = ws.upload(unquote(self.headers["X-Name"]), self.rfile, size)
            elif action == "enroll":
                result = ws.enroll(self.rfile, size, json.loads(self.headers["X-Settings"]))
            else:
                args = json.loads(self.rfile.read(size))
                with ws.lock:
                    result = ws.dispatch(action, args)
            if isinstance(result, bytes):
                self.respond(result, "audio/wav")
            else:
                self.respond(json_bytes(result), "application/json")
        except (ConnectionResetError, BrokenPipeError):
            return
        except (ValueError, OSError, KeyError, TypeError, wave.Error, EOFError) as exc:
            self.respond(json_bytes({"error": str(exc) or "输入内容无效"}), "application/json", 400)
        except Exception:  # noqa: BLE001 - always send an HTTP response on an unexpected handler failure
            traceback.print_exc()
            self.respond(json_bytes({"error": "处理失败，详见工作台终端"}), "application/json", 500)

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description="GPT-SoVITS 本地训练集工作台")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    with (
        tempfile.TemporaryDirectory(dir=ROOT, prefix="upload-") as temp,
        ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server,
    ):
        server.workspace = Workspace(ROOT, Path(temp))
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"工作台已启动 {url}  按 Ctrl+C 关闭", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.workspace.close()
