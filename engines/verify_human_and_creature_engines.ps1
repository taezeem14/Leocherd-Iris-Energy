<#
.SYNOPSIS
    Runs Unity 6 and/or Unreal Engine 5 round-trip import verification on BOTH
    representative Human (19-bone studio rig) and Quadruped Cow (24-bone learned ONNX rig) FBX assets.
.EXAMPLE
    .\engines\verify_human_and_creature_engines.ps1 -RunUnity -RunUnreal -UE5ProjectPath "C:\UEProjects\IrisVerify\IrisVerify.uproject"
#>
param(
    [switch]$RunUnity,
    [switch]$RunUnreal,
    [string]$UnityExe = "",
    [string]$UnrealEditorCmd = "",
    [string]$UE5ProjectPath = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path "$PSScriptRoot\..").Path

$Assets = @(
    @{ Name = "human_athletic_runner"; Fbx = "outputs\milestone2_studio_rig\studio_athletic_runner\studio_athletic_runner.fbx"; MinBones = 19; UnityReport = "outputs\milestone3_engine_roundtrips\unity_roundtrip_report.json"; UE5Report = "outputs\milestone3_engine_roundtrips\ue5_roundtrip_report.json" },
    @{ Name = "human_armored_sentinel"; Fbx = "outputs\milestone2_studio_rig\studio_armored_sentinel\studio_armored_sentinel.fbx"; MinBones = 19; UnityReport = "outputs\milestone3_engine_roundtrips\unity_armored_sentinel_report.json"; UE5Report = "outputs\milestone3_engine_roundtrips\ue5_armored_sentinel_report.json" },
    @{ Name = "quadruped_cow_integrated_onnx"; Fbx = "outputs\integrated_cow_demo\integrated_cow.fbx"; MinBones = 24; UnityReport = "outputs\milestone3_engine_roundtrips\unity_quadruped_cow_report.json"; UE5Report = "outputs\milestone3_engine_roundtrips\ue5_quadruped_cow_report.json" },
    @{ Name = "quadruped_custom_obj_highland_bull_swap"; Fbx = "outputs\v1_multi_studio_swap\highland_bull\studio_studio_highland_bull.fbx"; MinBones = 24; UnityReport = "outputs\milestone3_engine_roundtrips\unity_custom_obj_highland_bull_report.json"; UE5Report = "outputs\milestone3_engine_roundtrips\ue5_custom_obj_highland_bull_report.json" },
    @{ Name = "quadruped_custom_obj_broad_bison_swap"; Fbx = "outputs\v1_multi_studio_swap\broad_bison\studio_studio_broad_bison.fbx"; MinBones = 24; UnityReport = "outputs\milestone3_engine_roundtrips\unity_custom_obj_broad_bison_report.json"; UE5Report = "outputs\milestone3_engine_roundtrips\ue5_custom_obj_broad_bison_report.json" },
    @{ Name = "quadruped_custom_obj_slender_calf_swap"; Fbx = "outputs\v1_multi_studio_swap\slender_calf\studio_studio_slender_calf.fbx"; MinBones = 24; UnityReport = "outputs\milestone3_engine_roundtrips\unity_custom_obj_slender_calf_report.json"; UE5Report = "outputs\milestone3_engine_roundtrips\ue5_custom_obj_slender_calf_report.json" },
    @{ Name = "quadruped_studio_armored_ox_swap"; Fbx = "outputs\product_workflow_validation\02_quadruped_cow_onnx\studio_swapped\studio_armored_ox.fbx"; MinBones = 24; UnityReport = "outputs\milestone3_engine_roundtrips\unity_armored_ox_swap_report.json"; UE5Report = "outputs\milestone3_engine_roundtrips\ue5_armored_ox_swap_report.json" },
    @{ Name = "unfamiliar_crab_discovered"; Fbx = "outputs\product_workflow_validation\07_unfamiliar_crab_discovered\07_unfamiliar_crab_discovered.fbx"; MinBones = 10; UnityReport = "outputs\milestone3_engine_roundtrips\unity_discovered_crab_report.json"; UE5Report = "outputs\milestone3_engine_roundtrips\ue5_discovered_crab_report.json" }
)

if (-not $RunUnity -and -not $RunUnreal) {
    Write-Host "Specify -RunUnity and/or -RunUnreal. Example:"
    Write-Host "  .\engines\verify_human_and_creature_engines.ps1 -RunUnity"
    Write-Host "  .\engines\verify_human_and_creature_engines.ps1 -RunUnreal -UE5ProjectPath 'C:\UEProjects\IrisVerify\IrisVerify.uproject'"
    exit 0
}

foreach ($a in $Assets) {
    $absFbx = Join-Path $RepoRoot $a.Fbx
    if (-not (Test-Path $absFbx)) {
        Write-Warning "Skipping $($a.Name): FBX not found at $absFbx"
        continue
    }
    if ($RunUnity) {
        Write-Host "`n>>> [Unity] Verifying $($a.Name) ($($a.Fbx))..."
        & "$PSScriptRoot\unity\verify_unity_roundtrip.ps1" -UnityExe $UnityExe -FbxPath $a.Fbx -ReportPath $a.UnityReport -MinBones $a.MinBones
    }
    if ($RunUnreal) {
        if (-not $UE5ProjectPath) {
            Write-Error "-UE5ProjectPath is required when -RunUnreal is passed."
            exit 1
        }
        Write-Host "`n>>> [UE5] Verifying $($a.Name) ($($a.Fbx))..."
        & "$PSScriptRoot\unreal\run_ue5_roundtrip.ps1" -UnrealEditorCmd $UnrealEditorCmd -ProjectPath $UE5ProjectPath -FbxPath $a.Fbx -ReportPath $a.UE5Report -MinBones $a.MinBones
    }
}
Write-Host "`n[OK] Requested engine round-trip checks completed."
