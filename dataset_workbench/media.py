"""Local media import. All times become half-open, 32 kHz sample positions here."""

from __future__ import annotations

import html
import io
import json
import math
import os
import re
import subprocess
import sys
import sysconfig
import wave
from fractions import Fraction
from pathlib import Path
from typing import BinaryIO

import pysubs2

RATE = 32_000
_TEXT_CODECS = {"subrip", "srt", "ass", "ssa", "webvtt", "mov_text", "text"}
# In particular, no playlist, concat, network or image sequence demuxers.
_INPUT = [
    "-protocol_whitelist",
    "file",
    "-format_whitelist",
    (
        "wav,w64,flac,ogg,mp3,aac,matroska,webm,mov,mp4,m4a,3gp,3g2,mj2,avi,asf,flv,mpeg,mpegts,"
        "ac3,eac3,wv,aiff,caf,ape,amr,tta"
    ),
]


def _tool(name: str) -> str:
    exe = name + (".exe" if os.name == "nt" else "")
    bundled = Path(sysconfig.get_path("purelib")) / "ffmpeg_binaries" / "binaries" / "bin"
    # Do not invoke pip's ffmpeg shim (which may try to download binaries).
    folders = [bundled]
    folders += [Path(d) for d in os.get_exec_path()]
    for folder in folders:
        if not folder.is_absolute() or re.search(r"20250604|WindowsApps|^\\\\", str(folder), re.IGNORECASE):
            continue
        if folder == Path(sys.prefix) / "Scripts" and bundled.parent.parent.is_dir():
            continue
        path = (folder / exe).resolve()
        if not re.search(r"20250604|WindowsApps", str(path), re.IGNORECASE) and path.is_file():
            return str(path)
    raise ValueError(f"未找到 {name}，请安装工作台的媒体依赖，或使用 32 kHz 单声道 PCM16 WAV。")


def _local(path: Path) -> Path:
    if str(path).startswith(("\\\\", "//")) or "20250604" in str(path.parent):
        raise ValueError("请选择本地素材，避开旧部署目录。")
    path = path.resolve(strict=True)
    if not path.is_file() or str(path).startswith(("\\\\", "//")) or "20250604" in str(path.parent):
        raise ValueError("素材必须是独立的本地文件。")
    return path


def _run(tool: str, source: Path, *args: str) -> bytes:
    cmd = [_tool(tool), "-v", "error", *_INPUT]
    if tool == "ffmpeg":
        cmd.extend(["-nostdin", "-copyts", "-xerror"])
    try:
        result = subprocess.run(
            [*cmd, "-i", str(source), *args],
            capture_output=True,
            check=False,
            stdin=subprocess.DEVNULL,
            timeout=120,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"{tool} 读取超时，请检查文件或所选轨道。") from exc
    if result.returncode:
        cause = result.stderr.decode(errors="replace").replace(str(source), source.name).strip()
        raise ValueError(f"{tool} 无法读取所选媒体或轨道。{cause[:300]}")
    return result.stdout


def probe(source: Path) -> dict:
    """Get stream indices in container order, not relative to the type of stream."""
    source = _local(source)
    if source.suffix.lower() == ".wav":
        try:
            with wave.open(str(source), "rb") as wav:
                rate = wav.getframerate()
                if not rate:
                    raise ValueError("WAV 采样率必须大于 0。")
                width = wav.getsampwidth()
                track = {
                    "index": 0,
                    "codec": "pcm_u8" if width == 1 else f"pcm_s{8 * width}le",
                    "language": "",
                    "title": "",
                    "default": True,
                    "start_pts": 0,
                    "time_base": f"1/{rate}",
                    "start_time": "0",
                    "sample_rate": rate,
                    "channels": wav.getnchannels(),
                    "duration": str(wav.getnframes() / rate),
                }
                return {"audio": [track], "subtitles": [], "video": [], "start_time": "0", "pcm": True}
        except (wave.Error, EOFError):
            pass  # Let FFmpeg handle non-PCM or extensible headers.
    fields = (
        "stream=index,codec_type,codec_name,start_pts,time_base,start_time,duration,duration_ts,channels,sample_rate,width,height:"
        "stream_tags=title,language:stream_disposition=default,attached_pic:format=start_time,format_name"
    )
    data = json.loads(_run("ffprobe", source, "-show_entries", fields, "-of", "json"))
    info = {"audio": [], "subtitles": [], "video": [], "start_time": data.get("format", {}).get("start_time")}
    for stream in data.get("streams", []):
        kind = stream["codec_type"]
        if kind not in ("audio", "subtitle", "video"):
            continue
        tags = stream.get("tags", {})
        track = {key: stream.get(key) for key in ("index", "start_pts", "time_base", "start_time", "duration")}
        track.update(
            codec=stream.get("codec_name", "unknown"),
            title=tags.get("title", ""),
            language=tags.get("language", ""),
            default=bool(stream.get("disposition", {}).get("default")),
        )
        if kind == "video":
            if not stream.get("disposition", {}).get("attached_pic"):
                track.update(width=stream.get("width"), height=stream.get("height"))
                info["video"].append(track)
        elif kind == "audio":
            track.update(channels=stream.get("channels"), sample_rate=int(stream.get("sample_rate", 0)))
            # The decoder removes leading AAC priming. The last decoded block
            # can still contain padding beyond the MP4 track's playable span.
            if (
                track["codec"] == "aac"
                and "mov" in data["format"]["format_name"].split(",")
                and stream.get("duration_ts")
                and track["time_base"]
                and track["sample_rate"]
            ):
                samples = stream["duration_ts"] * Fraction(track["time_base"]) * track["sample_rate"]
                if samples > 0 and samples.denominator == 1:
                    track["aac_playable_samples"] = int(samples)
            info["audio"].append(track)
        else:
            track["supported"] = track["codec"] in _TEXT_CODECS
            track["bitmap"] = track["codec"] == "hdmv_pgs_subtitle"
            info["subtitles"].append(track)
    if not info["audio"]:
        raise ValueError("文件中没有可用音轨。")
    return info


def _select(tracks: list[dict], index: int | None) -> dict:
    if index is None and tracks:
        return next((t for t in tracks if t["default"]), tracks[0])
    for t in tracks:
        if t["index"] == index:
            return t
    raise ValueError(f"找不到所选轨道 #{index}，请重新读取素材。")


def _decode(source: Path, audio: dict, native: bool, target: BinaryIO, limit: int | None = None, *, cancel=None) -> int:
    """Stream to disk without buffering a long recording. No gain, pad or fade."""
    with wave.open(target, "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        if native and audio["codec"] == "pcm_s16le" and audio["channels"] == 1 and audio["sample_rate"] == RATE:
            with wave.open(str(source), "rb") as inp:
                frames = min(inp.getnframes(), limit * RATE) if limit else inp.getnframes()
                while out.tell() < frames:
                    if cancel is not None and cancel.is_set():
                        raise InterruptedError("已取消读取原始音轨")
                    chunk = inp.readframes(min(frames - out.tell(), 65536))
                    if not chunk or len(chunk) % 2:
                        raise ValueError("WAV 数据不足，文件可能已截断。")
                    out.writeframesraw(chunk)
        else:
            filters = ["asetpts=PTS-STARTPTS"]
            if "aac_playable_samples" in audio:
                filters.append(f"atrim=end_sample={audio['aac_playable_samples']}")
            cmd = [
                _tool("ffmpeg"),
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                *_INPUT,
                "-i",
                str(source),
                "-map",
                f"0:{audio['index']}",
                "-vn",
                "-sn",
                "-dn",
                "-af",
                ",".join(filters),
                *(["-t", str(limit)] if limit else []),
                "-ac",
                "1",
                "-ar",
                str(RATE),
                "-f",
                "s16le",
                "pipe:1",
            ]
            with subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ) as proc:
                while chunk := proc.stdout.read(131072):
                    if cancel is not None and cancel.is_set():
                        proc.terminate()
                        raise InterruptedError("已取消读取原始音轨")
                    out.writeframesraw(chunk)
                if proc.wait():
                    raise ValueError("音轨解码失败，请确认文件完整并重新选择音轨。")
        if out.tell() == 0:
            raise ValueError("所选音轨为空。")
        return out.tell()


def preview(source: Path, audio_index: int) -> bytes:
    """Return a self-contained WAV with up to the first ten seconds of this track."""
    source = _local(source)
    info = probe(source)
    target = io.BytesIO()
    _decode(source, _select(info["audio"], audio_index), info.get("pcm", False), target, 10)
    return target.getvalue()


def _parse_subtitles(content: bytes, fmt: str) -> list[dict]:
    try:
        raw = content.decode("utf-16" if content.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")
    except UnicodeError as exc:
        raise ValueError("请将字幕另存为 UTF-8 后重试。") from exc
    if fmt not in {"ass", "ssa", "srt", "vtt"}:
        raise ValueError("外挂字幕支持 SRT、ASS、SSA 和 WebVTT。")
    if fmt == "ass":
        # FFmpeg can put an SSA-style Marked= field under an ASS Layer heading.
        raw = re.sub(r"(?m)^Dialogue:\s*Marked=(\d+),", r"Dialogue: \1,", raw)
    if fmt == "vtt":
        # Cue identifiers, NOTE and STYLE blocks must never spill into the preceding sentence.
        cues = []
        for block in re.split(r"\n[ \t]*\n", raw.replace("\r\n", "\n")):
            lines = block.strip().splitlines()
            if lines and not lines[0].startswith(("NOTE", "STYLE", "REGION")):
                for i, line in enumerate(lines[:2]):
                    if "-->" in line:
                        cues.append("\n".join(lines[i:]))
                        break
        raw = "\n\n".join(cues)
    try:
        subtitles = pysubs2.SSAFile.from_string(raw, format_=fmt, keep_html_tags=True)
    except (ValueError, TypeError, IndexError, KeyError) as exc:
        raise ValueError("字幕格式错误，请检查时间戳和台词字段。") from exc

    if fmt in {"srt", "vtt"}:
        # The library silently drops minus signs and can fold a malformed
        # timestamp into the preceding dialogue. Preserve or reject explicitly.
        timestamps = [line.split("-->", 1) for line in raw.splitlines() if "-->" in line]
        if len(timestamps) != len(subtitles):
            raise ValueError("字幕时间戳解析不完整，请检查格式。")
        for cue, (start, end) in zip(subtitles, timestamps):
            if start.lstrip().startswith("-"):
                cue.start = -abs(cue.start)
            if end.lstrip().startswith("-"):
                cue.end = -abs(cue.end)

    events = []
    for cue in subtitles:
        if cue.is_comment or cue.is_drawing:
            continue
        text, speaker = cue.plaintext, cue.name.strip()
        if fmt in {"srt", "vtt"}:
            voice = re.search(r"<v(?:\.[^ >]+)*\s+([^>]+)>", text, re.IGNORECASE)
            if voice:
                speaker = html.unescape(voice[1]).strip()
            text = html.unescape(re.sub(r"</?[A-Za-z][^>]*>|<[\d:.]+>", "", text))
        events.append(
            {
                "original_ms": [cue.start, cue.end],
                "text": " ".join(text.splitlines()).strip(),
                "speaker": speaker,
                "raw_text": cue.text,
            }
        )
    if not events:
        raise ValueError("没有可解析的文本字幕事件。请检查格式或选择手工标注。")
    return events


def _packet_times(source: Path, track: dict, events: list[dict]) -> bool:
    """Recover sub-ms times lost when remuxing to SRT or centisecond ASS."""
    raw = _run(
        "ffprobe",
        source,
        "-select_streams",
        str(track["index"]),
        "-show_entries",
        "packet=pts,duration,size",
        "-of",
        "json",
    )
    packets = json.loads(raw).get("packets", [])
    if track["codec"] == "mov_text":
        packets = [p for p in packets if int(p["size"]) > 2]  # skip empty end markers
    if len(events) != len(packets) or not track["time_base"]:
        return False
    scale = Fraction(track["time_base"])
    for event, packet in zip(events, packets):
        if "pts" not in packet or "duration" not in packet:
            return False
        if abs(packet["pts"] * scale * 1000 - event["original_ms"][0]) > 10:
            return False
    for event, packet in zip(events, packets):
        event["original_pts"] = [packet["pts"], packet["pts"] + packet["duration"]]
    return True


def prepare(
    source: Path,
    dest: Path,
    *,
    audio_index: int | None = None,
    subtitle: Path | None = None,
    subtitle_index: int | None = None,
    offset_ms: int = 0,
    cancel=None,
    ocr_options=None,
    progress=None,
) -> dict:
    """Create a new master; leave the original and all existing outputs untouched."""
    source = _local(source)
    info = probe(source)
    audio = _select(info["audio"], audio_index)
    warnings = []
    if audio["start_pts"] is not None and audio["time_base"]:
        audio_start = audio["start_pts"] * Fraction(audio["time_base"])
    else:
        audio_start = Fraction(audio["start_time"] or 0)
        if audio["start_time"] is None:
            warnings.append("无法确定音轨起点，按零计算，字幕时间待校准。")
    if sum(option is not None for option in (subtitle, subtitle_index, ocr_options)) > 1:
        raise ValueError("请在外挂、内封文本与 OCR 中选择一种字幕来源。")
    if type(offset_ms) is not int:
        raise ValueError("字幕偏移应为整数毫秒。")

    # External timestamps are playback-relative. Embedded timestamps with -copyts
    # already share the container timeline, so never add the subtitle start PTS.
    sub = None
    events = []
    shift = Fraction(offset_ms, 1000) - audio_start
    ocr_details = {}
    if ocr_options is not None:
        from . import subtitle_import

        events, sub, details = subtitle_import.read(
            source, info, ocr_options, cancel, progress, audio_index=audio["index"]
        )
        ocr_details = {"ocr": details}
        warnings.append("OCR 由画面识别，可能漏字或误读。请核对原语、置信度和时间轴。")
    elif subtitle is not None:
        subtitle = _local(subtitle)
        fmt = subtitle.suffix[1:].lower()
        sub = {"name": subtitle.name, "kind": "external", "codec": fmt}
        shift += Fraction(info["start_time"] or 0)
        events = _parse_subtitles(subtitle.read_bytes(), fmt)
    elif subtitle_index is not None:
        track = _select(info["subtitles"], subtitle_index)
        if not track["supported"]:
            raise ValueError("图形或未知字幕轨无法直接读取，OCR 未运行。请选择外挂文本字幕或手工标注。")
        sub = {"name": source.name, "kind": "embedded", **track}
        fmt = {"ass": "ass", "ssa": "ass", "webvtt": "vtt"}.get(track["codec"], "srt")
        codec = "copy" if track["codec"] in {"ass", "ssa", "webvtt", "subrip"} else "srt"
        content = _run(
            "ffmpeg",
            source,
            "-map",
            f"0:{track['index']}",
            "-c:s",
            codec,
            "-avoid_negative_ts",
            "disabled",
            "-f",
            "webvtt" if fmt == "vtt" else fmt,
            "pipe:1",
        )
        events = _parse_subtitles(content, fmt)
        if not _packet_times(source, track, events):
            warnings.append("内封字幕原始时间戳不完整，已采用解封文本时间，待校准。")

    for event in events:
        if "original_pts" in event:
            positions = event["original_pts"]
            scale = Fraction(sub["time_base"])
        else:
            positions = event["original_ms"]
            scale = Fraction(1, 1000)
        for key, value in zip(("start", "end"), positions):
            event[key] = math.floor((value * scale + shift) * RATE + Fraction(1, 2))

    target = dest.open("xb")
    try:
        with target:
            frames = _decode(source, audio, info.get("pcm", False), target, cancel=cancel)
    except (wave.Error, EOFError) as exc:
        dest.unlink(missing_ok=True)
        raise ValueError("WAV 数据无效。") from exc
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    if audio["duration"] and abs(Fraction(audio["duration"]) * RATE - frames) > 1:
        warnings.append("音轨标称时长与解码长度不一致，时间轴待校准。")
    return {
        "frames": frames,
        "events": events,
        "warnings": warnings,
        "source": {
            "name": source.name,
            "audio": audio,
            "subtitle": sub,
            "offset_ms": offset_ms,
            "container_start": info["start_time"],
            "subtitle_shift_seconds": str(shift) if sub else None,
            **ocr_details,
        },
    }
