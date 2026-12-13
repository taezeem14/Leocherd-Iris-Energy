<#
.SYNOPSIS
    Runs automated Unreal Engine 5 commandlet round-trip verification for a Leocherd Iris FBX asset.
    Blocks cleanly until UnrealEditor-Cmd exits, verifies the process exit code, parses the JSON report,
    and fails unless report.status == "PASSED".
.EXAMPLE
    .\engines\unreal\run_ue5_roundtrip.ps1 -ProjectPath "C:\UEProjects\IrisVerify\IrisVerify.uproject"
#>
param(
    [string]$UnrealEditorCmd = "",
    [Parameter(Mandatory = $true)]
    [string]$ProjectPath,
    [string]$FbxPath = "outputs\milestone2_studio_rig\studio_athletic_runner\studio_athletic_runner.fbx",
    [string]$ReportPath = "outputs\milestone3_engine_roundtrips\ue5_roundtrip_report.json",
    [int]$MinBones = 12,
    [int]$TimeoutSeconds = 900
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path "$PSScriptRoot\..\..").Path
$AbsFbx = (Resolve-Path (Join-Path $RepoRoot $FbxPath)).Path
$AbsReport = [System.IO.Path]::GetFullPath((Join-Path $RepoRoot $ReportPath))
$ScriptPath = (Resolve-Path (Join-Path $PSScriptRoot "verify_ue5_roundtrip.py")).Path
$ReportDir = Split-Path -Parent $AbsReport
New-Item -ItemType Directory -Force -Path $ReportDir | Out-Null

if (-not $UnrealEditorCmd) {
    $candidates = Get-ChildItem "C:\Program Files\Epic Games\UE_5.*\Engine\Binaries\Win64\UnrealEditor-Cmd.exe" -ErrorAction SilentlyContinue | Sort-Object FullName -Descending
    if ($candidates) {
        $UnrealEditorCmd = $candidates[0].FullName
    }
}

if (-not $UnrealEditorCmd -or -not (Test-Path $UnrealEditorCmd)) {
    Write-Error "UnrealEditor-Cmd.exe not found. Pass -UnrealEditorCmd 'C:\Program Files\Epic Games\UE_5.4\Engine\Binaries\Win64\UnrealEditor-Cmd.exe' on a machine with UE5 installed."
    exit 2
}

if (Test-Path $AbsReport) {
    Remove-Item -Force $AbsReport
}

# Pass paths via environment variables so Windows spaces/quotes are never mangled by UE5's CLI tokenizer
$env:IRIS_UE5_FBX_PATH = $AbsFbx
$env:IRIS_UE5_REPORT_PATH = $AbsReport
$env:IRIS_UE5_MIN_BONES = "$MinBones"

Write-Host "[*] Running Unreal Engine 5 headless FBX round-trip verification..."
Write-Host "    UE5   : $UnrealEditorCmd"
Write-Host "    FBX   : $AbsFbx"
Write-Host "    Report: $AbsReport"

$ArgList = @(
    "`"$ProjectPath`"",
    "-ExecutePythonScript=`"$ScriptPath`"",
    "-unattended",
    "-nop4",
    "-nosplash",
    "-NullRHI"
)

$proc = Start-Process -FilePath $UnrealEditorCmd -ArgumentList $ArgList -NoNewWindow -PassThru
$exited = $proc.WaitForExit($TimeoutSeconds * 1000)
if (-not $exited) {
    try { $proc.Kill() } catch {}
    Write-Error "UnrealEditor-Cmd timed out after $TimeoutSeconds seconds."
    exit 3
}
$proc.WaitForExit()
$rc = $proc.ExitCode
if ($null -eq $rc) {
    Write-Error "UnrealEditor-Cmd terminated without a valid ExitCode."
    exit 4
}

$waitMs = 0
while (-not (Test-Path $AbsReport) -and $waitMs -lt 5000) {
    Start-Sleep -Milliseconds 250
    $waitMs += 250
}

Write-Host "[*] UE5 exited with code $rc."
if (-not (Test-Path $AbsReport)) {
    Write-Error "UE5 exited with code $rc, but report file was NOT created at $AbsReport."
    exit 5
}

$rawJson = Get-Content $AbsReport -Raw
Write-Host $rawJson
$reportObj = $rawJson | ConvertFrom-Json

if ($rc -ne 0 -or $reportObj.status -ne "PASSED") {
    Write-Error "UE5 round-trip verification FAILED (exitCode=$rc, reportStatus=$($reportObj.status))."
    if ($rc -ne 0) { exit $rc } else { exit 1 }
}

Write-Host "[OK] UE5 round-trip verification PASSED ($($reportObj.skeletal_mesh.bone_count) bones, $($reportObj.anim_sequence.play_length_sec)s)."
exit 0
