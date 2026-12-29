"""Durable projects. All edit coordinates are absolute, half-open sample intervals."""

import copy
import hashlib
import json
import os
import re
import shutil
import tempfile
import uuid
import wave
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import media, review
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
        warnings.append("未导入字幕。可手工标注，或选择静音分段和原语识别（ASR）。")
    if reference_only and cues:
        warnings.append("翻译仅作参考，请填写音频中的原语台词。")
    checks = {
        "level": "done",
        "timeline": "done",
        "fields": "done",
        "vad": "not_run",
        "asr": "not_run",
        "separation": "not_run",
        "dereverb": "not_run",
        "alignment": "not_run",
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
    return [
        {k: v for k, v in seg.items() if k not in ("metrics", "flags", "risk", "intermittent_info")} for seg in segments
    ]


def _bounds(start, end, frames):
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= frames:
        raise ValueError(f"切点必须是整数，且满足 0 ≤ 起点 < 终点 ≤ {frames}")


def _record(data, action, before, after, **extra):
    if action != "undo":
        previous = {s["id"]: s for s in before}
        for row in after:
            original = previous.get(row["id"], {})
            if action in ("split", "merge") or any(row[k] != original.get(k) for k in EDITABLE):
                row.pop("feedback", None)
        data["undo"].append(len(data["history"]))
    data["history"].append(
        {"action": action, "at": now(), "before": _snapshot(before), "after": _snapshot(after), **extra}
    )
    replaced = {s["id"] for s in before}
    data["segments"] = [s for s in data["segments"] if s["id"] not in replaced] + after
    return after[0]["id"] if after else data["segments"][0]["id"]


def _change(data, request):
    """Keep inverse edits as well as revisions, including after undo and reopen."""
    action = request["action"]
    segments = data["segments"]
    frames = data["master"]["frames"]
    before, after = [], []
    timing = {}
    if "active_ms" in request:
        ms = request["active_ms"]
        if action not in ("feedback", "review") or type(ms) is not int or not 0 <= ms <= 86_400_000:
            raise ValueError("复核计时无效")
        timing["active_ms"] = ms
    if action == "undo":
        if not data["undo"]:
            raise ValueError("没有可撤销的操作")
        revision = data["history"][data["undo"].pop()]
        before = revision["after"]
        after = copy.deepcopy(revision["before"])
        for key, value in revision.get("previous", {}).items():
            data[key] = copy.deepcopy(value)
    elif action == "add":
        start, end = request["start"], request["end"]
        _bounds(start, end, frames)
        ref = segments[0]
        after = [_new_segment(ref["speaker"], ref["language"], start, end)]
        after[0]["boundary_locked"] = True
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
            # Continuous review can explicitly submit a separate label in the
            # same revision. An absent label leaves any previous vote unchanged.
            if "label" in request:
                review.annotate(row, request["label"])
        elif action == "feedback":
            review.annotate(row, request["label"])
        elif action == "music_review":
            status = request["status"]
            if status not in ("present", "absent", "not_run"):
                raise ValueError("无效的音乐听审状态")
            if status == "not_run":
                row.pop("music_info", None)
            else:
                _bounds(row["start"], row["end"], frames)
                row["music_info"] = {"start": row["start"], "end": row["end"], "status": status, "source": "manual"}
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
                row["boundary_locked"] = True
            if row["text"] != before[0]["text"]:
                row["text_edited"] = True
                if "ocr_confidence" in row:
                    row["ocr_replaced"] = True
            if row != before[0]:
                row["review"] = "pending"
        elif action == "restore":
            if row["source"] != "subtitle" or row.get("split_from") or not row.get("original_samples"):
                raise ValueError("仅可还原完整字幕句的导入切点")
            raw = row["original_samples"]
            a, b = (max(0, min(x, frames)) for x in raw)
            _bounds(a, b, frames)
            row.update(start=a, end=b, clamped=raw != [a, b], boundary_locked=False, review="pending")
            row.pop("alignment", None)
        elif action == "adopt":
            if not row.get("asr") or row.get("asr_info", {}).get("status") != "done":
                raise ValueError("本句没有可采用的识别候选")
            if row["language"] != row["asr_info"].get("language", "ZH") or [row["start"], row["end"]] != [
                row["asr_info"][k] for k in ("start", "end")
            ]:
                raise ValueError("切点或语种已改变，请按当前区间重新识别")
            row.update(text=row["asr"], text_edited=True, review="pending")
            if "ocr_confidence" in row:
                row["ocr_replaced"] = True
        elif action == "split":
            at = request["at"]
            if type(at) is not int or not row["start"] < at < row["end"]:
                raise ValueError("请在本句内部选择拆分点")
            pos = request.get("position", len(row["text"]))
            if type(pos) is not int or not 0 <= pos <= len(row["text"]):
                raise ValueError("台词拆分位置无效")
            row.update(boundary_locked=True, split_from=row["id"], text_edited=True, asr=None)
            row.pop("asr_info", None)
            row.pop("alignment", None)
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
            if "ocr_confidence" in other and not other.get("ocr_replaced"):
                row.pop("ocr_replaced", None)
            row.update(boundary_locked=True, text_edited=True, asr=None)
            row.pop("asr_info", None)
            row.pop("alignment", None)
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
    if action in ("split", "merge"):
        for part in after:
            for key in ("forced_info", "speaker_info", "overlap_info", "music_info"):
                part.pop(key, None)
    return _record(data, action, before, after, **timing)


def _status_summary(statuses):
    if statuses & {"failed", "empty"}:
        return "failed"
    if statuses in ({"done"}, {"ok"}):
        return "done"
    return "partial" if statuses & {"done", "ok"} else "not_run"


class Project:
    def __init__(self, directory, data):
        self.directory = directory
        self.samples = _samples(directory, data["master"])
        self._broadband = {}
        self.data = data
        self._recheck(data)

    def _recheck(self, data):
        # Older T1 revisions predate the explicit manual-boundary marker.
        # Also handle rows resurrected by undoing a T1 operation in T2.
        asr_statuses = set()
        for row in data["segments"]:
            scores = [
                data["cues"][cid]["confidence"]
                for cid in row["source_ids"]
                if "confidence" in data["cues"].get(cid, {})
            ]
            if scores:
                row["ocr_confidence"] = min(scores)
            if (
                "boundary_locked" not in row
                and row["source"] in ("manual", "merge")
                and (
                    row["source"] == "merge"
                    or row.get("split_from")
                    or (row["start"], row["end"]) != (0, len(self.samples))
                    or any(
                        h["action"] == "add" and any(s["id"] == row["id"] for s in h["after"]) for h in data["history"]
                    )
                )
            ):
                row["boundary_locked"] = True
            info = row.get("asr_info", {})
            valid = (row["start"], row["end"], row["language"]) == (
                info.get("start"),
                info.get("end"),
                info.get("language", "ZH"),
            )
            asr_statuses.add(info["status"] if valid else "not_run")
            raw = row.get("original_samples")
            if (
                row["source"] == "subtitle"
                and raw
                and not row.get("alignment")
                and not row.get("forced_info")
                and "boundary_locked" not in row
            ):
                expected = [min(len(self.samples), max(0, t)) for t in raw]
                if [row["start"], row["end"]] != expected:
                    row["boundary_locked"] = True
                    if any(
                        h["action"] == "split" and any(s["id"] == row["id"] for s in h["after"])
                        for h in data["history"]
                    ):
                        row["split_from"] = row["id"]
            for key in ("forced_info", "speaker_info", "overlap_info", "music_info"):
                result = row.get(key)
                if result and (
                    any(row[k] != result[k] for k in ("start", "end"))
                    or (key == "forced_info" and any(row[k] != result[k] for k in ("text", "language")))
                ):
                    row.pop(key)
        data["checks"]["asr"] = _status_summary(asr_statuses)
        data["checks"]["ocr"] = "done" if data["source"].get("ocr") else "not_run"
        data["checks"]["denoise"] = data["source"].get("cleaning", {}).get("denoise", {}).get("status", "not_run")
        data["checks"]["music_review"] = _status_summary(
            {"done" if s.get("music_info") else "not_run" for s in data["segments"]}
        )
        for check in ("forced", "speaker", "overlap"):
            statuses = {s.get(check + "_info", {}).get("status", "not_run") for s in data["segments"]}
            data["checks"][check] = _status_summary(statuses)
        data["segments"].sort(key=lambda s: (s["start"], s["end"], s["id"]))
        # The master is immutable. Reuse the FFT result only for identical sample bounds.
        analyze(data, self.samples, broadband_cache=self._broadband)
        data["checks"]["intermittent"] = _status_summary({s["intermittent_info"]["status"] for s in data["segments"]})
        self._broadband = {
            (s["start"], s["end"]): self._broadband[(s["start"], s["end"])]
            for s in data["segments"]
            if (s["start"], s["end"]) in self._broadband
        }

    @classmethod
    def create(
        cls, root: Path, source: Path, *, speaker="spk01", language="ZH", reference_only=False, prepared=None, **options
    ):
        if not isinstance(speaker, str) or not speaker.strip() or language not in LANGUAGES:
            raise ValueError("请设置角色和音频语种")
        pid = identifier()
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root, prefix=".import-") as tmp:
            stage = Path(tmp)
            (stage / "audio").mkdir()
            if prepared is None:
                info = media.prepare(source, stage / MASTER, **options)
            else:
                # A validated server-side preview is the exact audio the user approved.
                audio, info = prepared
                shutil.copyfile(audio, stage / MASTER)
            data = _initialize(info, pid, stage, speaker.strip(), language, reference_only)
            if prepared is not None:
                for key in ("separation", "dereverb"):
                    data["checks"][key] = info["source"]["cleaning"][key]["status"]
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

    def _candidate(self, revision):
        saved = json.loads((self.directory / "project.json").read_bytes())
        if revision != self.data["revision"] or saved["revision"] != self.data["revision"]:
            raise ValueError("工程已更新，请重新打开后再编辑")
        return copy.deepcopy(self.data)

    def edit(self, request):
        candidate = self._candidate(request["revision"])
        selected = _change(candidate, request)
        self._commit(candidate, request["action"])
        return selected

    def apply(self, revision, proposal):
        """Accept only a server-generated proposal, with a single reversible history entry."""
        candidate = self._candidate(revision)
        original = {s["id"]: s for s in candidate["segments"]}
        before = [original[sid] for sid in proposal["replace"]]
        previous = {k: candidate[k] for k in ("checks", "warnings")}
        candidate["checks"] = {**candidate["checks"], **proposal["checks"]}
        if proposal["action"] == "draft":
            candidate["warnings"] = [
                w for w in candidate["warnings"] if not w.startswith(("无可用字幕，未运行 ASR", "未导入字幕。"))
            ]
        selected = _record(
            candidate,
            proposal["action"],
            before,
            copy.deepcopy(proposal["rows"]),
            previous=previous,
            parameters=proposal["parameters"],
        )
        self._commit(candidate, proposal["action"])
        return selected

    def _commit(self, candidate, action):
        candidate["revision"] += 1
        candidate["updated"] = now()
        if action not in ("review", "feedback"):
            self._recheck(candidate)
            current = {r["id"]: r for r in candidate["segments"]}
            entry = candidate["history"][-1]
            entry["after"] = _snapshot([current[s["id"]] for s in entry["after"]])
        else:
            candidate["segments"].sort(key=lambda s: (s["start"], s["end"], s["id"]))
        _save(self.directory, candidate)
        self.data = candidate

    def view(self):
        return {
            **{k: v for k, v in self.data.items() if k not in ("history", "undo", "cues")},
            "can_undo": bool(self.data["undo"]),
            "review_stats": review.summary(self.data),
            "has_cues": bool(self.data["cues"]),
            "can_draft": self.can_draft(),
            "directory": str(self.directory),
        }

    def can_draft(self):
        rows = self.data["segments"]
        if self.data["cues"] or len(rows) != 1:
            return False
        row = rows[0]
        return (
            row["source"] == "manual"
            and not row["text"]
            and not row.get("text_edited")
            and not row.get("boundary_locked")
            and not row.get("asr_info")
            and not row.get("feedback")
            and row["review"] == "pending"
            and row["start"] == 0
            and row["end"] == len(self.samples)
        )
