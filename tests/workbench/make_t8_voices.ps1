# Run from PowerShell 7 in the feature worktree after make_t3_voices.ps1.
# Use a fresh directory on every run. The T3 enrollment and test files are read-only.
param([switch]$Confirmation, [ValidateCount(6, 6)][string[]]$T9Sentences)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "../..")).Path
if ((Get-Location).Path -ne $root) { throw "Run from the workbench root." }
$data = (Resolve-Path -LiteralPath (Join-Path $root ".workbench-data/tests")).Path
$python = Join-Path $root ".venv/Scripts/python.exe"
$prefix = if ($T9Sentences) { "t9-voices-" } else { "t8-voices-" }
$name = $prefix + [Guid]::NewGuid().ToString("N")
$folder = (New-Item -ItemType Directory -Path (Join-Path $data $name)).FullName
$rawDir = (New-Item -ItemType Directory -Path (Join-Path $folder "raw")).FullName
# The second set is reserved for a separate confirmation pass.
if ($Confirmation) {
    $split = "confirmation"
    $sentences = @(
        "那是谁的手套？",
        "请把闹钟调早一点。",
        "冰箱里还剩半瓶苹果汁。",
        "你听，山谷里好像有回声。",
        "海边那家修理自行车的小店已经开了很多年。",
        "快到日落的时候，屋顶上的鸽子忽然成群飞向了西边。"
    )
} else {
    $split = "blind"
    $sentences = @(
        "今天谁来值班？",
        "麻烦把盐递给我。",
        "橘子树下藏着一只小刺猬。",
        "别着急，慢慢说清楚就好。",
        "这辆有轨电车每天傍晚都会穿过热闹的老街。",
        "刚推开院子里的那扇木门，我们就闻到了桂花的香味。"
    )
}
# Reuse the same voices, rates, trimming and manifest for the independent T9 text.
if ($T9Sentences) { $sentences = $T9Sentences }
$voice = New-Object -ComObject SAPI.SpVoice
$available = $voice.GetVoices("Language=804","")
$selected = $null
for ($i=0; $i -lt $available.Count; $i++) {
    if ($available.Item($i).Id -match 'HUIHUI_11\.0$') { $selected = $available.Item($i); break }
}
if (!$selected) { throw "Microsoft Huihui Desktop is required." }
$voice.Voice = $selected
$voice.Rate = 0
for ($i=0; $i -lt $sentences.Count; $i++) {
    $raw = Join-Path $rawDir "raw-zh-$i.wav"
    if (Test-Path -LiteralPath $raw) { throw "Output already exists" }
    $stream = New-Object -ComObject SAPI.SpFileStream
    $stream.Open($raw,3,$false)
    try {
        $voice.AudioOutputStream = $stream
        [void]$voice.Speak($sentences[$i],0)
    } finally { $stream.Close() }
}

# Windows PowerShell provides the WinRT bindings for these two OneCore voices.
$winrt = {
    param($directory, $text)
    $ErrorActionPreference = "Stop"
    $ProgressPreference = "SilentlyContinue"
    Add-Type -AssemblyName System.Runtime.WindowsRuntime
    $synth = [Windows.Media.SpeechSynthesis.SpeechSynthesizer,Windows.Media.SpeechSynthesis,ContentType=WindowsRuntime]::new()
    $type = [Windows.Media.SpeechSynthesis.SpeechSynthesisStream,Windows.Media.SpeechSynthesis,ContentType=WindowsRuntime]
    $asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() |
        Where-Object { $_.Name -eq "AsTask" -and $_.IsGenericMethodDefinition -and $_.GetGenericArguments().Count -eq 1 -and $_.GetParameters().Count -eq 1 } |
        Select-Object -First 1
    $phrases = $text.Split("|")
    try {
        foreach ($v in $synth.GetType()::AllVoices) {
            if ($v.DisplayName -notmatch 'Microsoft (Kangkang|Yaoyao)$') {continue}
            $label = $Matches[1].ToLowerInvariant()
            $synth.Voice = $v
            for ($i=0; $i -lt $phrases.Count; $i++) {
                $path = Join-Path $directory "raw-$label-$i.wav"
                $task = $asTask.MakeGenericMethod($type).Invoke($null,@($synth.SynthesizeTextToStreamAsync($phrases[$i])))
                $stream = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($task.GetAwaiter().GetResult())
                try {
                    $file = [IO.File]::Open($path, [IO.FileMode]::CreateNew)
                    try { $stream.CopyTo($file) } finally { $file.Dispose() }
                } finally { $stream.Dispose() }
            }
        }
    } finally { $synth.Dispose() }
}
& "$env:windir\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -Command $winrt -Args $rawDir,($sentences -join '|')
if ($LASTEXITCODE -ne 0) { throw "OneCore speech synthesis failed." }
@'
import hashlib, json, subprocess, sys, wave
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from dataset_workbench.media import _tool

folder = Path(sys.argv[1])
sentences = sys.argv[2].split("|")
recordings = []
for label in ("zh", "yaoyao", "kangkang"):
    for i, text in enumerate(sentences):
        raw = folder / "raw" / f"raw-{label}-{i}.wav"
        if label == "zh":
            data = subprocess.check_output([
                _tool("ffmpeg"), "-nostdin", "-v", "error", "-i", str(raw),
                "-ac", "1", "-ar", "32000", "-f", "s16le", "pipe:1"
            ])
            pcm = np.frombuffer(data, dtype="<i2")
        else:
            with wave.open(str(raw)) as src:
                if src.getparams()[:2] != (1, 2):
                    raise ValueError("Expected mono PCM16")
                signal = np.frombuffer(src.readframes(src.getnframes()), "<i2")
                pcm = resample_poly(signal.astype(float), 32000, src.getframerate())
        # Match the T3 fixture preprocessing, retaining up to 50 ms at each end.
        active = np.flatnonzero(np.abs(pcm.astype(int)) > 150)
        clip = pcm[max(0,active[0]-1600):active[-1]+1601].clip(-32768,32767).astype("<i2")
        if len(clip) < 32000:
            raise ValueError("Incomplete synthetic sentence")
        output = folder / f"{label}-{i}.wav"
        with output.open("xb") as f, wave.open(f, "wb") as out:
            out.setparams((1,2,32000,0,"NONE",""))
            out.writeframes(clip.tobytes())
        recordings.append({
            "file": output.name, "voice": label, "text": text, "frames": len(clip),
            "sha256": hashlib.sha256(output.read_bytes()).hexdigest()
        })
with (folder / "voices.json").open("x", encoding="utf8") as f:
    json.dump({
        "split": sys.argv[3], "rate": 32000, "channels": 1, "format": "PCM16", "recordings": recordings
    }, f, ensure_ascii=False, indent=2)
'@ | & $python -E -s -B -X utf8 - $folder ($sentences -join '|') $split
if ($LASTEXITCODE -ne 0) { throw "Audio conversion failed." }
Write-Output $name
