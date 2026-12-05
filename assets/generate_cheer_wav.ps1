<#
.SYNOPSIS
  一键生成 2026 室外 5G 无人车赛本地大音量标准语音文件 assets/cheer.wav
.DESCRIPTION
  比赛规则严格要求播报文本一字不差：
  “我是×××（学校）×××（队名）的智能车，请为我加油！”
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\assets\generate_cheer_wav.ps1 -School "XX大学" -Team "极速先锋队"
#>
param(
    [string]$School = "参赛学校",
    [string]$Team = "智能车队",
    [int]$Rate = 0,
    [int]$Volume = 100
)

Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer

# 优先选择中文语音（如 Microsoft Huihui Desktop）
$zhVoice = $synth.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -like "zh-*" } | Select-Object -First 1
if ($null -ne $zhVoice) {
    $synth.SelectVoice($zhVoice.VoiceInfo.Name)
} else {
    Write-Warning "未检测到系统中文 TTS 语音，将使用默认语音，请实车前人工核听！"
}

$synth.Rate = $Rate
$synth.Volume = $Volume

$text = "我是${School}${Team}的智能车，请为我加油！"
$outPath = Join-Path $PSScriptRoot "cheer.wav"

$synth.SetOutputToWaveFile($outPath)
$synth.Speak($text)
$synth.SetOutputToNull()
$synth.Dispose()

$sizeKB = [Math]::Round((Get-Item $outPath).Length / 1KB, 1)
Write-Host "[完成] 已生成标准语音文件: $outPath ($sizeKB KB)"
Write-Host "[文本] $text"
Write-Host "[提醒] 赛前请务必将 School 与 Team 替换为真实学校全称与正式队名，并在实车 3 米外试听验收！"
