# Optional Windows-only speech fixture. Run from the feature worktree with its venv.
$ErrorActionPreference = "Stop"
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "../..")).Path
$data = Join-Path $root ".workbench-data/tests"
$python = Join-Path $root ".venv/Scripts/python.exe"
$target = Join-Path $data "t2-voice.wav"
if (Test-Path -LiteralPath $target) { Write-Output "Existing test fixture preserved: $target"; return }
[void][IO.Directory]::CreateDirectory($data)
$voice = New-Object -ComObject SAPI.SpVoice
$voices = $voice.GetVoices('Language=804','')
$huihui = $null
for ($i=0; $i -lt $voices.Count; $i++) {
    if ($voices.Item($i).Id -match 'HUIHUI_11\.0$') { $huihui = $voices.Item($i); break }
}
if (!$huihui) { throw "Microsoft Huihui Desktop is required for this fixture." }
$voice.Voice = $huihui
$voice.Rate = 0
$phrases = @('你好，欢迎使用语音工作台。','今天天气很好。','我们一起去公园散步。')
$prefix = [Guid]::NewGuid().ToString("N")
$clips = @()
Push-Location -LiteralPath $root
try {
    for ($i=0; $i -lt $phrases.Count; $i++) {
        $stream = New-Object -ComObject SAPI.SpFileStream
        $clip = Join-Path $data "$prefix-$i.wav"
        $stream.Open($clip,3,$false)
        $clips += $clip
        try {
            $voice.AudioOutputStream = $stream
            [void]$voice.Speak($phrases[$i],0)
        } finally { $stream.Close() }
    }
    @'
import sys, wave, subprocess
from pathlib import Path
import numpy as np
from dataset_workbench.media import _tool
parts = [bytes(32000)]
bounds = []
for clip in sys.argv[2:]:
    raw = subprocess.check_output([_tool('ffmpeg'),'-v','error','-i',clip,'-ac','1','-ar','32000','-f','s16le','pipe:1'])
    samples = np.frombuffer(raw, dtype='<i2')
    active = np.flatnonzero(np.abs(samples.astype(int)) > 150)
    data = samples[active[0]:active[-1]+1].tobytes()
    start = sum(map(len, parts)) // 2
    bounds.append((start, start + len(data)//2))
    parts.extend([data, bytes(51200)])
if bounds != [(16000,107342),(132942,179945),(205545,264805)]:
    raise ValueError(f"Different voice timing from reference, target untouched: {bounds}")
with Path(sys.argv[1]).open("xb") as f, wave.open(f, "wb") as wav:
    wav.setparams((1,2,32000,0,"NONE",""))
    wav.writeframes(b"".join(parts))
    print("Synthetic speech samples:", wav.getnframes())
'@ | & $python -E -s -B -X utf8 - $target @clips
    if ($LASTEXITCODE -ne 0) { throw "Speech fixture could not be generated." }
} finally {
    foreach ($clip in $clips) { Remove-Item -LiteralPath $clip -Force }
    Pop-Location
}
