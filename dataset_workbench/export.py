"""Sample-exact GSV batches. Nothing appears at the final path until all checks pass."""

import csv
import hashlib
import json
import os
import re
import tempfile
import wave
from pathlib import Path

from . import review

RATE = 32_000
LANGUAGES = {"ZH", "JA", "EN", "KO", "YUE"}
_UNSAFE = re.compile(r"[|\x00-\x1f\x7f-\x9f\u2028\u2029]")
_FORMAT = (1, 2, RATE)


def field_errors(segment: dict) -> dict[str, str]:
    """Validate the same fields for interactive review and final publication."""
    errors = {}
    for key, label in (("speaker", "角色"), ("language", "语种"), ("text", "文本")):
        value = segment.get(key)
        if not isinstance(value, str) or not value.strip():
            errors[key] = f"{label}不能为空"
        elif _UNSAFE.search(value):
            errors[key] = f"{label}含竖线、换行或控制字符"
        elif key == "language" and value.strip().upper() not in LANGUAGES:
            errors[key] = "语种须为 ZH、JA、EN、KO 或 YUE"
    return errors


def _master_path(master: dict, project_dir: Path) -> Path:
    relative = Path(master["path"])
    if relative.anchor or ".." in relative.parts or _UNSAFE.search(str(relative)):
        raise ValueError("母带应使用工程内的相对路径")
    path = (project_dir / relative).resolve()
    if not path.is_relative_to(project_dir.resolve()) or not path.is_file():
        raise ValueError("工程内找不到母带文件")
    return path


def _check_audio(audio: wave.Wave_read, frames: int) -> None:
    if audio.getparams()[:3] != _FORMAT or audio.getnframes() != frames or frames <= 0:
        raise ValueError("WAV 须为单声道 32 kHz PCM16 且帧数与清单一致")
    audio.setpos(frames - 1)
    if len(audio.readframes(1)) != 2:
        raise ValueError("WAV 数据不足，文件可能已截断")


def _filename(project: dict, segment: dict) -> str:
    # Neither subtitle roles nor segment IDs may introduce path components.
    master = project["master"]
    speaker = segment["speaker"].strip()
    identity = [project.get("id"), master["id"], master.get("sha256"), speaker, segment["id"]]
    tag = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:20]
    role = re.sub(r"[^\w-]+", "_", speaker)[:18]
    identifier = re.sub(r"[^\w-]+", "_", segment["id"])[:18]
    return f"clip_{role}_{identifier}_{tag}.wav"


def preview(project: dict, project_dir: Path, batch_dir: Path) -> dict:
    """Produce a read-only plan. Row errors skip a row; conflicts block the batch."""
    master = project["master"]
    files, skipped, conflicts = [], [], []
    speakers = {}
    if os.path.lexists(batch_dir):
        conflicts.append(f"批次已存在，不能覆盖 {batch_dir}")
    if _UNSAFE.search(str(batch_dir)) or batch_dir.name in {"", ".", ".."}:
        conflicts.append("无效的批次路径")
    try:
        path = _master_path(master, project_dir)
        if master["sample_rate"] != RATE:
            raise ValueError("母带采样率应为 32000 Hz")
        with wave.open(str(path), "rb") as audio:
            _check_audio(audio, master["frames"])
    except (OSError, EOFError, ValueError, wave.Error) as exc:
        conflicts.append(f"无法校验母带，{exc or '文件损坏'}")

    ids, names = set(), set()
    for segment in project["segments"]:
        sid = segment["id"]
        if not isinstance(sid, str) or not sid.strip() or sid in ids:
            conflicts.append(f"句子 ID 无效或重复，无法关联审核记录 {sid}")
            continue
        ids.add(sid)
        start, end = segment["start"], segment["end"]
        errors = []
        if segment["review"] != "keep":
            errors.append("已排除" if segment["review"] == "exclude" else "待复核")
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= master["frames"]:
            errors.append("采样区间为空、越界或不是整数")
        errors.extend(field_errors(segment).values())
        if errors:
            skipped.append({"id": sid, "reason": "，".join(errors)})
            continue

        name = _filename(project, segment)
        if name.casefold() in names:
            conflicts.append(f"导出文件重名 {name}")
        names.add(name.casefold())
        speaker = segment["speaker"].strip()
        stats = speakers.setdefault(speaker, {"count": 0, "frames": 0})
        stats["count"] += 1
        stats["frames"] += end - start
        files.append(
            {
                "id": sid,
                "file": name,
                "start": start,
                "end": end,
                "frames": end - start,
                "speaker": speaker,
                "language": segment["language"].strip().upper(),
                "text": segment["text"],
                "source_ids": segment.get("source_ids", []),
            }
        )
    return {
        "count": len(files),
        "frames": sum(item["frames"] for item in files),
        "path": str(batch_dir),
        "conflicts": conflicts,
        "skipped": skipped,
        "files": files,
        "speakers": speakers,
    }


def _pcm(audio: wave.Wave_read, frames: int):
    while frames:
        size = min(frames, 65_536)
        data = audio.readframes(size)
        if len(data) != 2 * size:
            raise ValueError("WAV 实际数据不足，已取消导出")
        yield data
        frames -= size


def _cut(master: wave.Wave_read, item: dict, target: Path) -> None:
    frames = item["frames"]
    master.setpos(item["start"])
    expected = hashlib.sha256()
    with wave.open(str(target), "wb") as clip:
        clip.setparams((*_FORMAT, frames, "NONE", "not compressed"))
        for data in _pcm(master, frames):
            clip.writeframesraw(data)
            expected.update(data)

    # Check the actual PCM payload, not just the duration declared in the header.
    actual = hashlib.sha256()
    with wave.open(str(target), "rb") as clip:
        _check_audio(clip, frames)
        clip.rewind()
        for data in _pcm(clip, frames):
            actual.update(data)
    if actual.digest() != expected.digest():
        raise ValueError(f"切片内容与母带不一致 {target.name}")


def _csv_cell(value):
    # The report may be opened directly in a spreadsheet. Keep formulas inert.
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def _write_reports(project: dict, plan: dict, stage: Path) -> None:
    files = {item["id"]: item["file"] for item in plan["files"]}
    reasons = {item["id"]: item["reason"] for item in plan["skipped"]}
    with (stage / "train.list").open("x", encoding="utf-8", newline="\n") as output:
        for item in plan["files"]:
            output.write("{file}|{speaker}|{language}|{text}\n".format_map(item))

    fields = ("id", "start", "end", "speaker", "language", "text", "review")
    checks = project.get("checks", {})
    with (stage / "review.csv").open("x", encoding="utf-8-sig", newline="") as output:
        rows = csv.writer(output)
        rows.writerow(
            [
                *fields,
                "file",
                "reason",
                "flags",
                "checks",
                "subtitle",
                "asr",
                "asr_status",
                "asr_reason",
                "asr_inferred",
                "original_samples",
                "alignment",
                "forced_info",
                "speaker_info",
                "overlap_info",
                "music_info",
                "ocr_confidence",
                "risk_score",
                "risk_factors",
                "feedback",
                "intermittent_info",
            ]
        )
        for row in project["segments"]:
            sid = row["id"]
            recognition = row.get("asr_info", {})
            rows.writerow(
                [
                    *(_csv_cell(row.get(key)) for key in fields),
                    files.get(sid, ""),
                    reasons.get(sid, ""),
                    json.dumps(row.get("flags", []), ensure_ascii=False),
                    json.dumps(checks, ensure_ascii=False),
                    _csv_cell(row.get("subtitle", "")),
                    _csv_cell(row.get("asr", "")),
                    recognition.get("status", "not_run"),
                    _csv_cell(recognition.get("reason", "")),
                    recognition.get("inferred", False),
                    json.dumps(row.get("original_samples")),
                    json.dumps(row.get("alignment"), ensure_ascii=False),
                    *(
                        json.dumps(row.get(key, {"status": "not_run"}), ensure_ascii=False)
                        for key in ("forced_info", "speaker_info", "overlap_info", "music_info")
                    ),
                    row.get("ocr_confidence"),
                    row.get("risk", {}).get("score"),
                    json.dumps(row.get("risk", {}).get("factors", []), ensure_ascii=False),
                    json.dumps(row.get("feedback"), ensure_ascii=False),
                    json.dumps(row.get("intermittent_info", {"status": "not_run"}), ensure_ascii=False),
                ]
            )

    manifest = {
        "schema_version": 1,
        "export_version": 1,
        "project_id": project.get("id"),
        "project_revision": project.get("revision"),
        "master": project["master"],
        "source": project.get("source"),
        "checks": checks,
        "review_stats": review.summary(project),
        "ocr_events": {k: v for k, v in project.get("cues", {}).items() if "confidence" in v},
        "thresholds": project.get("thresholds", {}),
        "warnings": project.get("warnings", []),
        "annotations": [
            {
                k: row.get(k)
                for k in (
                    "id",
                    "source",
                    "source_ids",
                    "original_ms",
                    "original_samples",
                    "alignment",
                    "asr_info",
                    "forced_info",
                    "speaker_info",
                    "overlap_info",
                    "music_info",
                    "intermittent_info",
                    "ocr_confidence",
                    "risk",
                    "feedback",
                    "reference_only",
                )
            }
            for row in project["segments"]
        ],
        **{key: plan[key] for key in ("count", "frames", "files", "skipped", "speakers")},
    }
    (stage / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def export_batch(project: dict, project_dir: Path, batch_dir: Path) -> dict:
    """Write a new batch. Set GSV's audio directory to the returned path."""
    plan = preview(project, project_dir, batch_dir)
    if os.path.lexists(batch_dir):
        raise FileExistsError(f"批次已存在，不能覆盖 {batch_dir}")
    if plan["conflicts"]:
        raise ValueError("，".join(plan["conflicts"]))
    if not plan["count"]:
        raise ValueError("没有已确认保留且字段有效的句子")

    master = project["master"]
    path = _master_path(master, project_dir)
    batch_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=batch_dir.parent, prefix=".partial-") as tmp:
        stage = Path(tmp)
        with path.open("rb") as handle:
            if master.get("sha256"):
                digest = hashlib.sha256()
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
                if digest.hexdigest() != master["sha256"]:
                    raise ValueError("母带内容已变化，请重新核对工程")
                handle.seek(0)
            with wave.open(handle, "rb") as audio:
                for item in plan["files"]:
                    _cut(audio, item, stage / item["file"])
        _write_reports(project, plan, stage)
        if os.path.lexists(batch_dir):
            raise FileExistsError(f"批次已存在，不能覆盖 {batch_dir}")
        stage.rename(batch_dir)
    return plan
