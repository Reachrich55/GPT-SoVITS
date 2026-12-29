"""Durable projects. All edit coordinates are absolute, half-open sample intervals."""

import copy
import hashlib
import json
import os
import re
import tempfile
import uuid
import wave
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import media
from .export import LANGUAGES, RATE
from .quality import DEFAULT_THRESHOLDS, analyze

MASTER = "audio/master.wav"
EDITABLE = {"start", "end", "speaker", "language", "text"}


def identifier():
    return uuid.uuid4().hex


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def json_bytes(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


def _save(directory, data):
    """Do not discard the previous revision or publish a partial project on failure."""
    payload = json_bytes(data)
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as tmp:
        path = Path(tmp.name)
        try:
            tmp.write(payload)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            tmp.close()
            path.unlink(missing_ok=True)
            raise
    try:
        if json.loads(path.read_bytes()) != data:
            raise ValueError("工程回读校验失败")
        os.replace(path, directory / "project.json")
    finally:
        path.unlink(missing_ok=True)


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _samples(directory, master):
    path = directory / MASTER
    if (
        master["path"] != MASTER
        or master["sample_rate"] != RATE
        or not path.resolve().is_relative_to(directory.resolve())
        or _sha(path) != master["sha256"]
    ):
        raise ValueError("母带位置、版本或内容有变化，无法继续，原工程未改动")
    with wave.open(str(path), "rb") as wav:
        if wav.getparams()[:4] != (1, 2, RATE, master["frames"]) or not wav.getnframes():
            raise ValueError("母带须为非空 32 kHz 单声道 PCM16")
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
        if len(samples) != master["frames"]:
            raise ValueError("母带不完整")
        return samples


def _new_segment(speaker, language, start, end):
    return {
        "id": identifier(),
        "start": start,
        "end": end,
        "speaker": speaker,
        "language": language,
        "text": "",
        "source": "manual",
        "source_ids": [],
        "subtitle": "",
        "original_ms": None,
        "original_samples": [start, end],
        "asr": None,
        "review": "pending",
        "reference_only": False,
    }


def _initialize(info, pid, directory, speaker, language, reference_only):
    frames = info["frames"]
    master = {
        "id": "m_" + pid,
        "path": MASTER,
        "sample_rate": RATE,
        "frames": frames,
        "sha256": _sha(directory / MASTER),
    }
    cues = {}
    segments = []
    for i, event in enumerate(info["events"], 1):
        key = f"cue{i}"
        cues[key] = event
        raw = [event["start"], event["end"]]
        start, end = (max(0, min(t, frames)) for t in raw)
        seg = _new_segment(event.get("speaker", "").strip() or speaker, language, start, end)
        seg.update(
            source="subtitle",
            source_ids=[key],
            subtitle=event["text"],
            original_ms=event["original_ms"],
            original_samples=raw,
            clamped=raw != [start, end],
            reference_only=reference_only,
            text="" if reference_only else event["text"],
        )
        segments.append(seg)
    warnings = list(info["warnings"])
    if not segments:
        segments.append(_new_segment(speaker, language, 0, frames))
        warnings.append("无可用字幕，未运行 ASR。请手动拆分并录入台词。")
    if reference_only and cues:
        warnings.append("翻译仅作参考，请填写音频中的原语台词。")
    checks = {
        "level": "done",
        "timeline": "done",
        "fields": "done",
        "vad": "not_run",
        "asr": "not_run",
        "separation": "not_run",
        "speaker": "not_run",
        "overlap": "not_run",
    }
    return {
        "schema_version": 1,
        "id": pid,
        "name": info["source"]["name"],
        "source": info["source"],
        "master": master,
        "checks": checks,
        "cues": cues,
        "warnings": warnings,
        "thresholds": DEFAULT_THRESHOLDS.copy(),
        "segments": segments,
        "updated": now(),
        "revision": 0,
        "history": [],
        "undo": [],
    }


def _snapshot(segments):
    return [{k: v for k, v in seg.items() if k not in ("metrics", "flags")} for seg in segments]


def _bounds(start, end, frames):
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= frames:
        raise ValueError(f"切点必须是整数，且满足 0 ≤ 起点 < 终点 ≤ {frames}")


def _change(data, request):
    """Keep inverse edits as well as revisions, including after undo and reopen."""
    action = request["action"]
    segments = data["segments"]
    frames = data["master"]["frames"]
    before, after = [], []
    if action == "undo":
        if not data["undo"]:
            raise ValueError("没有可撤销的操作")
        revision = data["history"][data["undo"].pop()]
        before = revision["after"]
        after = copy.deepcopy(revision["before"])
    elif action == "add":
        start, end = request["start"], request["end"]
        _bounds(start, end, frames)
        ref = segments[0]
        after = [_new_segment(ref["speaker"], ref["language"], start, end)]
    else:
        index = next((i for i, s in enumerate(segments) if s["id"] == request["id"]), None)
        if index is None:
            raise ValueError("找不到这条句子，请重新打开工程")
        before = [segments[index]]
        row = dict(before[0])
        after = [row]
        if action == "review":
            if request["review"] not in ("pending", "keep", "exclude"):
                raise ValueError("无效的审核状态")
            row["review"] = request["review"]
        elif action == "edit":
            fields = request["fields"]
            if not isinstance(fields, dict) or fields.keys() - EDITABLE:
                raise ValueError("无法修改此字段")
            if any(not isinstance(fields[k], str) for k in fields.keys() - {"start", "end"}):
                raise ValueError("角色、语言和台词须为文本")
            row.update(fields)
            if type(row["start"]) is not int or type(row["end"]) is not int:
                raise ValueError("采样点必须是整数")
            if (row["start"], row["end"]) != (before[0]["start"], before[0]["end"]):
                _bounds(row["start"], row["end"], frames)
                row["clamped"] = False
            if row != before[0]:
                row["review"] = "pending"
        elif action == "split":
            at = request["at"]
            if type(at) is not int or not row["start"] < at < row["end"]:
                raise ValueError("请在本句内部选择拆分点")
            pos = request.get("position", len(row["text"]))
            if type(pos) is not int or not 0 <= pos <= len(row["text"]):
                raise ValueError("台词拆分位置无效")
            right = dict(row, id=identifier(), start=at, text=row["text"][pos:].lstrip(), review="pending")
            row.update(end=at, text=row["text"][:pos].rstrip(), review="pending")
            after.append(right)
        elif action == "merge":
            if index + 1 == len(segments):
                raise ValueError("当前已经是最后一句")
            other = segments[index + 1]
            if row["language"] != other["language"] or row["speaker"] != other["speaker"]:
                raise ValueError("请先核对两句的角色和语种，确保一致后再合并")
            before.append(other)
            joiner = " " if row["language"] == "EN" else ""
            origins = list(dict.fromkeys(row["source_ids"] + other["source_ids"]))
            row.update(
                end=max(row["end"], other["end"]),
                review="pending",
                source="merge",
                source_ids=origins,
                original_ms=None,
                original_samples=None,
                clamped=False,
                reference_only=row["reference_only"] or other["reference_only"],
                text=joiner.join([row["text"], other["text"]]).strip(),
                subtitle=" / ".join(data["cues"][k]["text"] for k in origins),
            )
            _bounds(row["start"], row["end"], frames)
        else:
            raise ValueError("未知的编辑操作")
    if action != "undo":
        data["undo"].append(len(data["history"]))
    data["history"].append({"action": action, "at": now(), "before": _snapshot(before), "after": _snapshot(after)})
    replaced = {s["id"] for s in before}
    data["segments"] = [s for s in segments if s["id"] not in replaced] + after
    return after[0]["id"] if after else data["segments"][0]["id"]


class Project:
    def __init__(self, directory, data):
        self.directory = directory
        self.samples = _samples(directory, data["master"])
        self.data = data
        self._recheck(data)

    def _recheck(self, data):
        data["segments"].sort(key=lambda s: (s["start"], s["end"], s["id"]))
        analyze(data, self.samples)

    @classmethod
    def create(cls, root: Path, source: Path, *, speaker="spk01", language="ZH", reference_only=False, **options):
        if not isinstance(speaker, str) or not speaker.strip() or language not in LANGUAGES:
            raise ValueError("请设置角色和音频语种")
        pid = identifier()
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root, prefix=".import-") as tmp:
            stage = Path(tmp)
            (stage / "audio").mkdir()
            info = media.prepare(source, stage / MASTER, **options)
            data = _initialize(info, pid, stage, speaker.strip(), language, reference_only)
            project = cls(stage, data)
            _save(stage, data)
            stage.rename(root / pid)
            project.directory = root / pid
        return project

    @classmethod
    def open(cls, root, pid):
        if not re.fullmatch("[0-9a-f]{32}", pid):
            raise ValueError("工程编号无效")
        directory = root / pid
        if directory.resolve().parent != root.resolve():
            raise ValueError("工程目录无效")
        data = json.loads((directory / "project.json").read_bytes())
        if data["id"] != pid or data["schema_version"] != 1:
            raise ValueError("工程标识或版本不匹配")
        return cls(directory, data)

    def edit(self, request):
        saved = json.loads((self.directory / "project.json").read_bytes())
        if request["revision"] != self.data["revision"] or saved["revision"] != self.data["revision"]:
            raise ValueError("工程已更新，请重新打开后再编辑")
        candidate = copy.deepcopy(self.data)
        selected = _change(candidate, request)
        candidate["revision"] += 1
        candidate["updated"] = now()
        if request["action"] != "review":
            self._recheck(candidate)
        else:
            candidate["segments"].sort(key=lambda s: (s["start"], s["end"], s["id"]))
        _save(self.directory, candidate)
        self.data = candidate
        return selected

    def view(self):
        return {
            **{k: v for k, v in self.data.items() if k not in ("history", "undo", "cues")},
            "can_undo": bool(self.data["undo"]),
            "directory": str(self.directory),
        }
