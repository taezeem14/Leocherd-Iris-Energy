<#
.SYNOPSIS
    Runs automated Unreal Engine 5 commandlet round-trip verification for a Leocherd Iris FBX asset.
.EXAMPLE
    .\engines\unreal\run_ue5_roundtrip.ps1 -ProjectPath "C:\UEProjects\IrisVerify\IrisVerify.uproject"
#>
param(
    [string]$UnrealEditorCmd = "",
    [Parameter(Mandatory = $true)]
    [string]$ProjectPath,
    [string]$FbxPath = "outputs\milestone2_studio_rig\studio_athletic_runner\studio_athletic_runner.fbx",
    [string]$ReportPath = "outputs\milestone3_engine_roundtrips\ue5_roundtrip_report.json"
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path "$PSScriptRoot\..\..").Path
$AbsFbx = (Resolve-Path (Join-Path $RepoRoot $FbxPath)).Path
$AbsReport = Join-Path $RepoRoot $ReportPath
$ScriptPath = (Resolve-Path (Join-Path $PSScriptRoot "verify_ue5_roundtrip.py")).Path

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

# Pass paths via environment variables so Windows spaces/quotes are never mangled by UE5's CLI tokenizer
$env:IRIS_UE5_FBX_PATH = $AbsFbx
$env:IRIS_UE5_REPORT_PATH = $AbsReport

Write-Host "[*] Running Unreal Engine 5 headless FBX round-trip verification..."
Write-Host "    UE5   : $UnrealEditorCmd"
Write-Host "    FBX   : $AbsFbx"
Write-Host "    Report: $AbsReport"
& $UnrealEditorCmd $ProjectPath -ExecutePythonScript="$ScriptPath" -unattended -nop4 -nosplash -NullRHI
$rc = $LASTEXITCODE
Write-Host "[*] UE5 exited with code $rc."
if (Test-Path $AbsReport) {
    Get-Content $AbsReport
}
exit $rc
