<#
.SYNOPSIS
    Runs automated Unity Editor batchmode round-trip verification for a Leocherd Iris FBX asset.
.EXAMPLE
    .\engines\unity\verify_unity_roundtrip.ps1 -FbxPath outputs\milestone2_studio_rig\studio_athletic_runner\studio_athletic_runner.fbx
#>
param(
    [string]$UnityExe = "",
    [string]$FbxPath = "outputs\milestone2_studio_rig\studio_athletic_runner\studio_athletic_runner.fbx",
    [string]$ReportPath = "outputs\milestone3_engine_roundtrips\unity_roundtrip_report.json",
    [ValidateSet("Generic", "Humanoid")]
    [string]$RigMode = "Generic"
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path "$PSScriptRoot\..\..").Path
$AbsFbx = (Resolve-Path (Join-Path $RepoRoot $FbxPath)).Path
$AbsReport = Join-Path $RepoRoot $ReportPath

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

$TempProj = Join-Path $env:TEMP ("IrisUnityVerify_" + [guid]::NewGuid().ToString("N").Substring(0, 8))
$EditorDir = Join-Path $TempProj "Assets\Editor"
New-Item -ItemType Directory -Force -Path $EditorDir | Out-Null
Copy-Item (Join-Path $PSScriptRoot "Editor\IrisRoundTripVerifier.cs") $EditorDir

$LogPath = Join-Path $TempProj "unity_batch.log"
Write-Host "[*] Running Unity batchmode round-trip verification..."
Write-Host "    Unity : $UnityExe"
Write-Host "    FBX   : $AbsFbx"
Write-Host "    Report: $AbsReport"

& $UnityExe -batchmode -nographics -quit `
    -projectPath $TempProj `
    -executeMethod IrisRoundTripVerifier.RunFromCli `
    -irisFbxPath $AbsFbx `
    -irisReportPath $AbsReport `
    -irisRigMode $RigMode `
    -logFile $LogPath

$rc = $LASTEXITCODE
Write-Host "[*] Unity exited with code $rc. Log: $LogPath"
if (Test-Path $AbsReport) {
    Get-Content $AbsReport
}
exit $rc
