# Generate independent local fixtures for enrollment, evaluation and overlap testing.
$ErrorActionPreference = "Stop"
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "../..")).Path
$data = Join-Path $root ".workbench-data/tests"
$python = Join-Path $root ".venv/Scripts/python.exe"
[void][IO.Directory]::CreateDirectory($data)
$voice = New-Object -ComObject SAPI.SpVoice
$sets = @{
    "zh" = @("804", "HUIHUI", "这是一段用来测试说话人识别的声音。", "春天的早晨，公园里有很多小鸟在唱歌。", "周末我们打算乘火车到海边去旅行。", "谢谢大家，今天的节目到这里就结束了。", "请在听到提示音以后开始录音。", "机场大巴还有十五分钟到达下一站。")
    "en" = @("409", "ZIRA", "Today is a wonderful day for a walk in the park.", "Welcome to our English conversation class.", "Please open the window and turn off the light.", "We have a meeting at nine in the morning.", "The train will arrive at the next station in ten minutes.", "Thank you for listening to the weather report.")
}
Push-Location -LiteralPath $root
try {
    foreach ($lang in $sets.Keys) {
        $set = $sets[$lang]
        $available = $voice.GetVoices("Language=" + $set[0],"")
        $selected = $null
        for ($i=0; $i -lt $available.Count; $i++) {
            if ($available.Item($i).Id -match $set[1]) { $selected = $available.Item($i); break }
        }
        if (!$selected) { throw "Missing voice $($set[1])" }
        $voice.Voice = $selected
        $voice.Rate = 0
        for ($i=0; $i -lt $set.Count-2; $i++) {
            $target = Join-Path $data "t3-$lang-$i.wav"
            if (Test-Path -LiteralPath $target) { continue }
            $clip = Join-Path $data "$([Guid]::NewGuid()).wav"
            $stream = New-Object -ComObject SAPI.SpFileStream
            $stream.Open($clip,3,$false)
            try {
                try {
                    $voice.AudioOutputStream = $stream
                    [void]$voice.Speak($set[$i+2],0)
                } finally { $stream.Close() }
                @'
import sys, subprocess, wave
from dataset_workbench.media import _tool
import numpy as np
raw = subprocess.check_output([_tool("ffmpeg"), "-v", "error", "-i", sys.argv[1], "-ac", "1", "-ar", "32000", "-f", "s16le", "pipe:1"])
samples = np.frombuffer(raw, dtype="<i2")
active = np.flatnonzero(np.abs(samples.astype(int)) > 150)
data = samples[max(0,active[0]-1600):active[-1]+1601].tobytes()
with open(sys.argv[2], "xb") as f, wave.open(f, "wb") as w:
    w.setparams((1,2,32000,0,"NONE",""))
    w.writeframes(data)
    print(sys.argv[2], w.getnframes())
'@ | & $python -E -s -B -X utf8 - $clip $target
                if ($LASTEXITCODE) { throw "Conversion failed" }
            } finally { Remove-Item -LiteralPath $clip -Force }
        }
    }
} finally { Pop-Location }

# WinRT is available in Windows PowerShell. Each voice reads the same held-out sentences.
$script = {
    $ProgressPreference = 'SilentlyContinue'
    $ErrorActionPreference = 'Stop'
    Add-Type -AssemblyName System.Runtime.WindowsRuntime
    $synth = [Windows.Media.SpeechSynthesis.SpeechSynthesizer,Windows.Media.SpeechSynthesis,ContentType=WindowsRuntime]::new()
    $streamType = [Windows.Media.SpeechSynthesis.SpeechSynthesisStream,Windows.Media.SpeechSynthesis,ContentType=WindowsRuntime]
    $asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() |
        Where-Object { $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetParameters().Count -eq 1 -and $_.GetGenericArguments().Count -eq 1 } |
        Select-Object -First 1
    $texts = $env:WB_TEST_PHRASES.Split('|')
    foreach ($v in $synth.GetType()::AllVoices) {
        if ($v.DisplayName -notmatch 'Microsoft (Kangkang|Yaoyao)$') {continue}
        $synth.Voice = $v
        $name = $Matches[1].ToLowerInvariant()
        for($i=0; $i -lt $texts.Count; $i++) {
            $target = Join-Path $env:WB_TEST_DATA "t3-win-$name-$i.wav"
            if (Test-Path -LiteralPath $target) {continue}
            $task = $asTask.MakeGenericMethod($streamType).Invoke($null,@($synth.SynthesizeTextToStreamAsync($texts[$i])))
            $result = $task.GetAwaiter().GetResult()
            $sourceStream = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($result)
            $file = [IO.File]::Open($target, [IO.FileMode]::CreateNew)
            try {$sourceStream.CopyTo($file)} finally {$file.Dispose();$sourceStream.Dispose();$result.Dispose()}
        }
    }
    $synth.Dispose()
}
$env:WB_TEST_PHRASES = $sets.zh[2..7] -join '|'
$env:WB_TEST_DATA = $data
try {
    & "$env:windir\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -Command $script
    if ($LASTEXITCODE) { throw "WinRT fixture generation failed" }
    @'
import sys, wave
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
for path in Path(sys.argv[1]).glob("t3-win-*.wav"):
    target = path.with_name(path.name.replace("t3-win-", "t3-"))
    if target.exists():
        continue
    with wave.open(str(path)) as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2
        audio = resample_poly(np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(float), 32000, w.getframerate())
    active = np.flatnonzero(np.abs(audio) > 150)
    with target.open("xb") as f, wave.open(f, "wb") as w:
        w.setparams((1,2,32000,0,"NONE",""))
        w.writeframes(np.clip(audio[max(0,active[0]-1600):active[-1]+1601], -32768, 32767).astype("<i2").tobytes())
        print(target.name, w.getnframes())
'@ | & $python -E -s -B -X utf8 - $data
    if ($LASTEXITCODE) { throw "WinRT fixture conversion failed" }
} finally {
    Remove-Item Env:WB_TEST_DATA, Env:WB_TEST_PHRASES
}
