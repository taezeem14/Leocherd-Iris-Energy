<#
.SYNOPSIS
    Runs automated Unity Editor batchmode round-trip verification for a Leocherd Iris FBX asset.
    Blocks cleanly until Unity exits, verifies the process exit code, waits for and parses the
    emitted JSON report, and fails unless report.status == "PASSED".
.EXAMPLE
    .\engines\unity\verify_unity_roundtrip.ps1 -FbxPath outputs\milestone2_studio_rig\studio_athletic_runner\studio_athletic_runner.fbx
#>
param(
    [string]$UnityExe = "",
    [string]$FbxPath = "outputs\milestone2_studio_rig\studio_athletic_runner\studio_athletic_runner.fbx",
    [string]$ReportPath = "outputs\milestone3_engine_roundtrips\unity_roundtrip_report.json",
    [ValidateSet("Generic", "Humanoid")]
    [string]$RigMode = "Generic",
    [int]$MinBones = 12,
    [int]$TimeoutSeconds = 600
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path "$PSScriptRoot\..\..").Path
$AbsFbx = (Resolve-Path (Join-Path $RepoRoot $FbxPath)).Path
$AbsReport = [System.IO.Path]::GetFullPath((Join-Path $RepoRoot $ReportPath))
$ReportDir = Split-Path -Parent $AbsReport
New-Item -ItemType Directory -Force -Path $ReportDir | Out-Null

if (-not $UnityExe) {
    $candidates = Get-ChildItem "C:\Program Files\Unity\Hub\Editor\*\Editor\Unity.exe" -ErrorAction SilentlyContinue | Sort-Object FullName -Descending
    if ($candidates) {
        $UnityExe = $candidates[0].FullName
    }
}

if (-not $UnityExe -or -not (Test-Path $UnityExe)) {
    Write-Error "Unity Editor (Unity.exe) was not found. Pass -UnityExe 'C:\Program Files\Unity\Hub\Editor\<ver>\Editor\Unity.exe' on a machine with Unity installed."
    exit 2
}

# Remove any prior report so we never inspect a stale artifact from a previous run
if (Test-Path $AbsReport) {
    Remove-Item -Force $AbsReport
}

$TempProj = Join-Path $env:TEMP ("IrisUnityVerify_" + [guid]::NewGuid().ToString("N").Substring(0, 8))
$EditorDir = Join-Path $TempProj "Assets\Editor"
New-Item -ItemType Directory -Force -Path $EditorDir | Out-Null
Copy-Item (Join-Path $PSScriptRoot "Editor\IrisRoundTripVerifier.cs") $EditorDir

$LogPath = Join-Path $TempProj "unity_batch.log"
Write-Host "[*] Running Unity batchmode round-trip verification..."
Write-Host "    Unity : $UnityExe"
Write-Host "    FBX   : $AbsFbx"
Write-Host "    Report: $AbsReport"

# Quote every argument explicitly and run via Start-Process -Wait -PassThru because
# Unity.exe is a Windows GUI subsystem executable (direct `&` invocation returns before exit!).
$ArgList = @(
    "-batchmode",
    "-nographics",
    "-quit",
    "-projectPath", "`"$TempProj`"",
    "-executeMethod", "IrisRoundTripVerifier.RunFromCli",
    "-irisFbxPath", "`"$AbsFbx`"",
    "-irisReportPath", "`"$AbsReport`"",
    "-irisRigMode", $RigMode,
    "-irisMinBones", "$MinBones",
    "-logFile", "`"$LogPath`""
)

$proc = Start-Process -FilePath $UnityExe -ArgumentList $ArgList -NoNewWindow -PassThru
$exited = $proc.WaitForExit($TimeoutSeconds * 1000)
if (-not $exited) {
    try { $proc.Kill() } catch {}
    Write-Error "Unity batchmode timed out after $TimeoutSeconds seconds. Log: $LogPath"
    exit 3
}
# Ensure stdout/exit-code handles are fully flushed before reading $proc.ExitCode
$proc.WaitForExit()
$rc = $proc.ExitCode
if ($null -eq $rc) {
    Write-Error "Unity process terminated without a valid numeric ExitCode. Log: $LogPath"
    exit 4
}

# Wait briefly (up to 5s) in case antivirus/OS file lock delays report visibility after exit
$waitMs = 0
while (-not (Test-Path $AbsReport) -and $waitMs -lt 5000) {
    Start-Sleep -Milliseconds 250
    $waitMs += 250
}

Write-Host "[*] Unity exited with code $rc. Log: $LogPath"
if (-not (Test-Path $AbsReport)) {
    Write-Error "Unity finished (exit code $rc) cleanly wait-synced, but report file was NOT created at $AbsReport. Check log: $LogPath"
    if (Test-Path $LogPath) {
        Get-Content $LogPath -Tail 40
    }
    exit 5
}

$rawJson = Get-Content $AbsReport -Raw
Write-Host $rawJson
$reportObj = $rawJson | ConvertFrom-Json

if ($rc -ne 0 -or $reportObj.status -ne "PASSED") {
    Write-Error "Unity round-trip verification FAILED (exitCode=$rc, reportStatus=$($reportObj.status))."
    if ($rc -ne 0) { exit $rc } else { exit 1 }
}

Write-Host "[OK] Unity round-trip verification PASSED ($($reportObj.boneCount) bones, $($reportObj.clipLengthSec)s @ $($reportObj.clipFrameRate) FPS)."
exit 0
