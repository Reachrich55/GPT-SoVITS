"""Synthetic media only: no model, external data, network or old deployment."""

import io
import json
import struct
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path

from dataset_workbench import media
from dataset_workbench.project import Project

SANDBOX = Path(__file__).resolve().parents[2] / ".workbench-data" / "tests"
ASS = r"""[Script Info]
ScriptType: v4.00+

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Comment: 0,0:00:00.00,0:00:00.25,Default,,0,0,0,,注释
Dialogue: 0,0:00:00.86,0:00:02.80,Default,小悠,0,0,0,,{\i1}こんにちは\N世界
"""
SRT = "1\n00:00:00,860 --> 00:00:02,800\n你好，世界！\n"


def make_wave(path, level=1200, seconds=5, rate=32000, channels=1):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((channels, 2, rate, 0, "NONE", ""))
        wav.writeframes(struct.pack("<h", level) * seconds * rate * channels)


def mux(*args):
    subprocess.run(
        [media._tool("ffmpeg"), "-nostdin", "-v", "error", "-n", *map(str, args)],
        check=True,
        timeout=30,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


class MediaTests(unittest.TestCase):
    def setUp(self):
        SANDBOX.mkdir(parents=True, exist_ok=True)
        folder = tempfile.TemporaryDirectory(dir=SANDBOX)
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.wav = self.folder / "示例 声音.wav"
        self.master = self.folder / "母带.wav"
        make_wave(self.wav)
        self.ass = self.folder / "角色.ass"
        self.ass.write_text(ASS, encoding="utf-8")
        self.srt = self.folder / "外挂字幕.srt"
        self.srt.write_text(SRT, encoding="utf-8-sig")

    def test_pcm_exact_utf8_bom_and_no_overwrite(self):
        original = self.wav.read_bytes()
        self.srt.write_text(SRT.replace("02,800", "04,800"), encoding="utf-8-sig")
        result = media.prepare(self.wav, self.master, subtitle=self.srt)
        self.assertEqual(self.master.read_bytes(), original)
        self.assertEqual(result["frames"], 160000)
        (event,) = result["events"]
        self.assertEqual((event["start"], event["end"]), (27520, 153600))
        self.assertEqual(event["original_ms"], [860, 4800])
        self.assertEqual(event["text"], "你好，世界！")
        self.assertNotIn(str(self.folder), json.dumps(result, ensure_ascii=False))
        for existing in (self.master, self.wav):
            with self.assertRaises(FileExistsError):
                media.prepare(self.wav, existing)
            self.assertEqual(existing.read_bytes(), original)

    def test_ass_role_original_and_negative_start(self):
        result = media.prepare(self.wav, self.master, subtitle=self.ass, offset_ms=-900)
        (event,) = result["events"]
        self.assertEqual(event["speaker"], "小悠")
        self.assertEqual(event["text"], "こんにちは 世界")
        self.assertEqual(event["original_ms"], [860, 2800])
        self.assertEqual((event["start"], event["end"]), (-1280, 60800))
        self.assertEqual(result["source"]["offset_ms"], -900)

    def test_negative_start_empty_text_and_malformed_timestamp(self):
        self.srt.write_text("1\n-00:00:00,050 --> 00:00:01,000\n\n", encoding="utf-8")
        (event,) = media.prepare(self.wav, self.master, subtitle=self.srt)["events"]
        self.assertEqual(event["start"], -1600)
        self.assertEqual(event["text"], "")
        self.srt.write_text(SRT + "\n2\nWRONG --> WRONG\n下一句\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "时间戳"):
            media.prepare(self.wav, self.folder / "broken.wav", subtitle=self.srt)

    def test_vtt_voice_cue_id_and_entities(self):
        vtt = self.folder / "对白.vtt"
        vtt.write_text(
            "WEBVTT\n\nid-one\n00:00.250 --> 00:01.000 line:0\n<v 张三>A &amp; B</v>\n\n"
            "NOTE 提示\n\nid-two\n00:01.000 --> 00:02.000\n<v 李四><b>收到</b></v>\n",
            encoding="utf-8",
        )
        events = media.prepare(self.wav, self.master, subtitle=vtt)["events"]
        self.assertEqual([(s["speaker"], s["text"]) for s in events], [("张三", "A & B"), ("李四", "收到")])
        self.assertEqual(events[0]["start"], 8000)
        self.assertEqual(events[0]["end"], events[1]["start"])

    def test_no_subtitle_or_invalid_inputs(self):
        result = media.prepare(self.wav, self.master)
        self.assertEqual(result["events"], [])
        self.assertIsNone(result["source"]["subtitle"])
        self.assertEqual(media.preview(self.wav, 0), self.master.read_bytes())
        with self.assertRaises(ValueError):
            media.preview(self.wav, 7)
        self.srt.write_text("无时间轴", encoding="utf-8")
        with self.assertRaises(ValueError):
            media.prepare(self.wav, self.folder / "broken.wav", subtitle=self.srt)
        with self.assertRaises(ValueError):
            media.prepare(self.wav, self.master, subtitle=self.ass, subtitle_index=1)
        self.assertFalse((self.folder / "broken.wav").exists())

    def test_stereo_resampling_and_short_preview(self):
        make_wave(self.wav, channels=2, rate=44100, seconds=11)
        result = media.prepare(self.wav, self.master)
        self.assertEqual(result["frames"], 352000)
        with wave.open(io.BytesIO(media.preview(self.wav, 0))) as wav:
            self.assertEqual((wav.getsampwidth(), wav.getframerate(), wav.getnchannels()), (2, 32000, 1))
            self.assertEqual(wav.getnframes(), 320000)

    def test_video_track_selection_and_single_offset(self):
        video = self.folder / "双音轨 视频.mkv"
        second = self.folder / "二.wav"
        make_wave(second, level=-2000, seconds=3)
        mux(
            "-f",
            "lavfi",
            "-i",
            "color=size=32x32:rate=10:duration=5",
            "-i",
            self.wav,
            "-itsoffset",
            "0.375",
            "-i",
            second,
            "-i",
            self.ass,
            "-i",
            self.srt,
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-map",
            "2:a",
            "-map",
            "3:s",
            "-map",
            "4:s",
            "-c:v",
            "ffv1",
            "-c:a",
            "copy",
            "-c:s",
            "copy",
            "-disposition:a:0",
            "0",
            "-disposition:a:1",
            "default",
            "-metadata:s:a:1",
            "language=jpn",
            "-metadata:s:a:1",
            "title=原声",
            video,
        )
        tracks = media.probe(video)
        self.assertEqual([t["index"] for t in tracks["audio"]], [1, 2])
        self.assertEqual([t["index"] for t in tracks["subtitles"]], [3, 4])
        self.assertTrue(all(t["supported"] for t in tracks["subtitles"]))
        self.assertEqual(tracks["audio"][1]["language"], "jpn")
        self.assertEqual(tracks["audio"][1]["title"], "原声")
        self.assertTrue(tracks["audio"][1]["default"])
        with wave.open(io.BytesIO(media.preview(video, 1))) as preview:
            self.assertEqual(preview.readframes(1), struct.pack("<h", 1200))

        result = media.prepare(video, self.master, audio_index=2, subtitle=self.srt, offset_ms=50)
        self.assertEqual(result["source"]["audio"]["index"], 2)
        self.assertEqual(result["source"]["subtitle"]["kind"], "external")
        self.assertEqual(result["frames"], 96000)
        with wave.open(str(self.master), "rb") as wav:
            self.assertEqual(wav.readframes(1), struct.pack("<h", -2000))
        (event,) = result["events"]
        self.assertEqual(event["original_ms"], [860, 2800])
        self.assertEqual((event["start"], event["end"]), (17120, 79200))
        app = Project.create(
            self.folder / "工程",
            video,
            audio_index=2,
            subtitle=self.srt,
            offset_ms=50,
            reference_only=True,
            language="JA",
        )
        (row,) = app.data["segments"]
        self.assertEqual(row["text"], "")
        self.assertEqual(row["subtitle"], "你好，世界！")
        self.assertEqual((row["start"], row["end"]), (17120, 79200))
        self.assertEqual(row["review"], "pending")
        for index in (3, 4):
            embedded = media.prepare(video, self.folder / f"{index}.wav", subtitle_index=index)
            self.assertEqual(embedded["source"]["audio"]["index"], 2)
            self.assertEqual(embedded["source"]["subtitle"]["kind"], "embedded")
            (event,) = embedded["events"]
            self.assertEqual(event["original_ms"], [860, 2800])
            self.assertEqual((event["start"], event["end"]), (15520, 77600))
            self.assertEqual(event["speaker"], "小悠" if index == 3 else "")
            self.assertEqual(event["original_pts"], [860, 2800])

    def test_mp4_aac_padding_and_embedded_mov_text(self):
        video = self.folder / "尾部填充.mp4"
        mux(
            "-f",
            "lavfi",
            "-i",
            "color=size=32x32:rate=1:duration=5",
            "-i",
            self.wav,
            "-i",
            self.srt,
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-map",
            "2:s",
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
            "-c:s",
            "mov_text",
            video,
        )
        result = media.prepare(video, self.master, subtitle_index=2)
        self.assertEqual(result["source"]["audio"]["aac_playable_samples"], 160000)
        self.assertEqual(result["frames"], 160000)
        (event,) = result["events"]
        self.assertEqual(event["original_pts"], [860000, 2800000])
        self.assertEqual((event["start"], event["end"]), (27520, 89600))
        self.assertEqual(event["text"], "你好，世界！")
        self.assertEqual(result["warnings"], [])

    def test_truncated_pcm_leaves_no_master(self):
        self.wav.write_bytes(self.wav.read_bytes()[:-2])
        with self.assertRaisesRegex(ValueError, "截断"):
            media.prepare(self.wav, self.master)
        self.assertFalse(self.master.exists())

    def test_no_audio_and_local_playlist_rejected(self):
        video = self.folder / "无音轨.mkv"
        mux("-f", "lavfi", "-i", "color=size=32x32:rate=1:duration=1", "-c:v", "ffv1", video)
        with self.assertRaisesRegex(ValueError, "没有可用音轨"):
            media.probe(video)
        playlist = self.folder / "list.txt"
        playlist.write_text("ffconcat version 1.0\nfile '示例 声音.wav'\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            media.probe(playlist)
