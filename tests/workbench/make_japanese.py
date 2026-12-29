"""Optional offline Japanese synthetic fixture. Run from the feature worktree."""

import wave
from pathlib import Path

import numpy as np
import pyopenjtalk
from scipy.signal import resample_poly

phrases = ["今日はいい天気ですね。", "明日は学校に行きます。", "ありがとうございます。"]
translations = ["今天天气真好啊。", "明天去学校。", "谢谢。"]
root = Path(__file__).resolve().parents[2] / ".workbench-data" / "tests"
root.mkdir(exist_ok=True, parents=True)
targets = [root / f"t3-ja{ext}" for ext in (".wav", "-ja.srt", "-zh.srt")]
if all(path.exists() for path in targets):
    print("Existing Japanese test fixtures preserved.")
    raise SystemExit(0)
if any(path.exists() for path in targets):
    raise FileExistsError("Incomplete fixture set. No existing files were overwritten.")
parts = [np.zeros(16000, dtype="<i2")]
subtitles = [[], []]


def stamp(frame):
    ms = round(frame / 32)
    return f"00:00:{ms // 1000:02d},{ms % 1000:03d}"


for i, phrase in enumerate(phrases):
    data, rate = pyopenjtalk.tts(phrase)
    audio = resample_poly(data, 32000, rate)
    active = np.flatnonzero(np.abs(audio) > 150)
    clip = np.clip(audio[active[0] : active[-1] + 1], -32768, 32767).astype("<i2")
    start = sum(map(len, parts))
    end = start + len(clip)
    print(phrase, start, end)
    for lines, text in zip(subtitles, [phrase, translations[i]]):
        lines.append(f"{i + 1}\n{stamp(start - 11200)} --> {stamp(end + 11200)}\n{text}\n\n")
    parts.extend([clip, np.zeros(32000, dtype="<i2")])
with (root / "t3-ja.wav").open("xb") as f, wave.open(f, "wb") as w:
    w.setparams((1, 2, 32000, 0, "NONE", ""))
    w.writeframes(np.concatenate(parts).tobytes())
for lang, lines in zip(["ja", "zh"], subtitles):
    with (root / f"t3-ja-{lang}.srt").open("x", encoding="utf8") as f:
        f.writelines(lines)
