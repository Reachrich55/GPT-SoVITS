"""Single local preview at a time. Workers cannot write to an existing project."""

import io
import tempfile
import threading
import time
import wave
from pathlib import Path

from . import cleaning, denoise, media
from .assessment import assess
from .project import Project, identifier, json_bytes
from .proposals import propose


class Preview:
    def __init__(self, workspace, args):
        self.args = args
        self.kind = args["kind"]
        self.id = identifier()
        self.cancel = threading.Event()
        self.progress = (0.0, "正在准备")
        self.state = "running"
        self.error = ""
        self.temporary = None
        self.references = []
        self.temp = workspace.temp
        self.project = None
        self.result = None
        self.started = time.monotonic()
        self.thread = threading.Thread(target=self._run, name="workbench-preview")
        if self.kind == "clean":
            self.source = workspace.uploads[args["token"]]
            self.subtitle = workspace.uploads[args["subtitle"]] if args.get("subtitle") else None
            if self.source == self.subtitle or any(
                type(args[k]) is not bool for k in ("separation", "dereverb", "reference_only")
            ):
                raise ValueError("请核对音轨和净化选项")
            if type(args.get("denoise", False)) is not bool:
                raise ValueError("请核对深度降噪选项")
            if not (args["separation"] or args["dereverb"] or args.get("denoise") or args.get("ocr")):
                raise ValueError("未选择净化步骤，请直接创建工程")
            self.temporary = tempfile.TemporaryDirectory(dir=workspace.temp, prefix="clean-")
            self.raw = Path(self.temporary.name) / "original.wav"
            self.clean = self.raw.with_name("clean.wav")
        elif self.kind in ("align", "draft", "retry", "transcribe", "forced", "speaker", "overlap"):
            self.project = workspace.current
            self._validate(workspace)
            if self.kind == "speaker":
                tokens = args.get("references")
                if (
                    not isinstance(tokens, list)
                    or not 2 <= len(tokens) <= 16
                    or any(type(t) is not str or t not in workspace.uploads for t in tokens)
                    or len(set(tokens)) != len(tokens)
                ):
                    raise ValueError("请选择 2 至 16 条不同的同一角色参考音")
                # Take temporary uploads out of the shared token map before starting.
                self.references = [workspace.uploads.pop(t) for t in tokens]
        else:
            raise ValueError("未知的处理类型")

    def _validate(self, ws):
        if (
            self.project is None
            or ws.current is not self.project
            or self.project.data["id"] != self.args["project"]
            or self.project.data["revision"] != self.args["revision"]
        ):
            raise ValueError("工程已切换或更新，请重新预览")

    def _progress(self, fraction, message):
        if self.cancel.is_set():
            raise InterruptedError()
        self.progress = (float(fraction), message)

    def _prepare_clean(self):
        args = self.args
        base = 0.48 if args.get("ocr") else 0.08
        enhanced = args.get("denoise", False)
        use_t2 = args["separation"] or args["dereverb"]
        mid = base + (0.98 - base) / 2 if enhanced else 0.98
        self._progress(0.02, "读取原始音轨和字幕")
        self.info = media.prepare(
            self.source,
            self.raw,
            subtitle=self.subtitle,
            audio_index=args["audio_index"],
            subtitle_index=args.get("subtitle_index"),
            offset_ms=args["offset_ms"],
            ocr_options=args.get("ocr"),
            progress=lambda f, m: self._progress(0.02 + (base - 0.02) * f, m),
            cancel=self.cancel,
        )
        frames = self.info["frames"]
        self._progress(base, "检查音轨和净化选项")
        if use_t2:
            stats = cleaning.process(
                self.source,
                args["audio_index"],
                self.clean,
                frames,
                separation=args["separation"],
                dereverb=args["dereverb"],
                cancel=self.cancel,
                progress=lambda f, m: self._progress(base + (mid - base) * f, m),
            )
        else:
            self.clean = self.raw
            stats = {
                "audio_index": args["audio_index"],
                "frames": frames,
                "sample_rate": 32000,
                "warnings": [],
                "seconds": 0.0,
                "separation": {"status": "not_run"},
                "dereverb": {"status": "not_run"},
            }
        stats["denoise"] = {"status": "not_run"}
        if enhanced:
            start = mid if use_t2 else base
            target = self.raw.with_name("denoised.wav")
            step = denoise.process(
                self.clean,
                target,
                cancel=self.cancel,
                progress=lambda f, m: self._progress(start + (0.98 - start) * f, m),
            )
            if step["status"] != "done" or step["frames"] != frames:
                raise ValueError("深度降噪未成功或帧数不匹配")
            stats["denoise"] = step
            stats["seconds"] += step["seconds"]
            stats["warnings"].extend(step.get("warnings", []))
            self.clean = target
        if stats["audio_index"] != self.info["source"]["audio"]["index"]:
            raise ValueError("处理音轨与导入选择不一致")
        with wave.open(str(self.clean), "rb") as audio:
            if audio.getparams()[:4] != (1, 2, 32000, frames):
                raise ValueError("处理结果的格式或长度与原母带不匹配")
            audio.setpos(frames - 1)
            if len(audio.readframes(1)) != 2:
                raise ValueError("净化结果不完整")
        self.info["source"]["cleaning"] = stats
        self.info["warnings"].extend(stats["warnings"])
        return {
            "frames": frames,
            "stats": stats,
            "warnings": self.info["warnings"],
            "count": 1,
            "compare": bool(enhanced or use_t2),
            "ocr": self.info["source"].get("ocr"),
            "reference_only": args["reference_only"],
            "events": self.info["events"] if args.get("ocr") else [],
        }

    def _run(self):
        try:
            if self.kind == "clean":
                result = self._prepare_clean()
            else:
                self._progress(0.02, "定位语音区间")
                if self.kind in ("forced", "speaker", "overlap"):
                    try:
                        self.proposal = assess(
                            self.project, self.args, self.cancel, self._progress, self.references, self.temp
                        )
                    finally:
                        self._discard_references()
                else:
                    self.proposal = propose(self.project, self.args, self.cancel, self._progress)
                result = {"rows": self.proposal["preview"], "count": len(self.proposal["rows"])}
            self._progress(1, "预览就绪")
            json_bytes(result)
            self.result = result
            self.state = "ready"
        except InterruptedError:
            self.state = "cancelled"
        except Exception as exc:  # noqa: BLE001 - isolate optional engines from the edit server
            self.error = str(exc) or type(exc).__name__
            self.state = "failed"
        finally:
            self.elapsed_ms = round((time.monotonic() - self.started) * 1000)
            if self.state != "ready":
                self.cleanup()

    def status(self):
        done = not self.thread.is_alive()
        state = self.state if done else "running"
        percent, message = self.progress
        return {
            "job": self.id,
            "kind": self.kind,
            "state": state,
            "progress": percent,
            "message": message,
            "error": self.error,
            "result": self.result if state == "ready" else None,
            "elapsed_ms": self.elapsed_ms if done else round((time.monotonic() - self.started) * 1000),
        }

    def listen(self, which, start):
        if (
            self.kind != "clean"
            or self.state != "ready"
            or which not in ("original", "clean")
            or type(start) is not int
            or not 0 <= start < self.info["frames"]
        ):
            raise ValueError("请选择有效的试听区间")
        out = io.BytesIO()
        with wave.open(str(self.raw if which == "original" else self.clean), "rb") as src, wave.open(out, "wb") as dst:
            src.setpos(start)
            dst.setparams((1, 2, 32000, 0, "NONE", "not compressed"))
            dst.writeframes(src.readframes(10 * 32000))
        return out.getvalue()

    def apply(self, ws):
        if self.thread.is_alive() or self.state != "ready" or self.cancel.is_set() or not self.result["count"]:
            raise ValueError("没有可应用的预览")
        if self.kind == "clean":
            args = self.args
            if ws.uploads.get(args["token"]) != self.source:
                raise ValueError("导入已取消，请重新选择音轨")
            ws.current = Project.create(
                ws.projects,
                self.source,
                prepared=(self.clean, self.info),
                speaker=args["speaker"],
                language=args["language"],
                reference_only=args["reference_only"],
            )
            selected = ws.current.data["segments"][0]["id"]
            for path in (self.source, self.subtitle):
                if path:
                    ws.discard(path.parent.name)
        else:
            self._validate(ws)
            selected = self.project.apply(self.args["revision"], self.proposal)
        self.state = "applied"
        self.cleanup()
        return {"project": ws.current.view(), "selected": selected}

    def _discard_references(self):
        while self.references:
            path = self.references.pop()
            path.unlink(missing_ok=True)
            path.parent.rmdir()

    def cleanup(self):
        self._discard_references()
        if self.temporary:
            self.temporary.cleanup()
            self.temporary = None

    def stop(self):
        self.cancel.set()
        if not self.thread.is_alive():
            self.cleanup()
            self.state = "cancelled"
            self.result = None
        return self.status()
