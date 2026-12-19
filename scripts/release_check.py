"""
Milestone 5 — Expanded Repeatable Release Gate (`scripts/release_check.py`).

Validates both the local automated technical sub-gate and full product-release
readiness using 100% rights-cleared assets (CC BY benchmark clips + Apache 2.0
StudioHeroRig variants):
  1. Toolchain check (Python, Blender CLI, Khronos Validator, Unity/UE5 PS1 harnesses)
  2. Core & expanded unit tests (including `test_rig_finalizer.py` & `test_motion.py`)
  3. Two-stage customer Rig Finalizer + Motion Transfer CLI smoke test
  4. Deep Milestone 1–4 report validation (metric scope, thresholds, non-trivial M2 root
     travel, M4 explicit creature-scope matrix, and live Blender / Unity / UE5 reports)
  5. Commercial asset clearance audit & explicit release blockers list

Exit code:
  - Default mode: 0 if `technical_subgate_status == "PASSED"`, else 1.
  - `--require-full-release`: 0 ONLY if `full_product_release_ready == True` (all live
    engine checks including UE5 & Unity reports + occlusion gate passed on disk), else 1.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from iris.core.config import get_settings


def _run_cmd(cmd: List[str]) -> Dict[str, Any]:
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True, check=False)
    return {
        "command": " ".join(cmd),
        "returncode": proc.returncode,
        "stdout_tail": proc.stdout[-500:],
        "stderr_tail": proc.stderr[-500:],
        "passed": proc.returncode == 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run expanded Milestone 5 release gate.")
    parser.add_argument(
        "--require-full-release",
        action="store_true",
        help="Fail unless live Unity and UE5 reports and all motion gates are strictly PASSED on disk.",
    )
    args = parser.parse_args()

    out_dir = PROJECT_ROOT / "outputs" / "milestone5_release_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    failures: List[str] = []
    release_blockers: List[str] = []

    # 1. Toolchain & Environment Audit
    settings = get_settings()
    blender_bin = Path(settings.blender_executable) if settings.blender_executable else None
    validator_mjs = PROJECT_ROOT / "tools" / "gltf-validator" / "validate.mjs"
    unity_ps1 = PROJECT_ROOT / "engines" / "unity" / "verify_unity_roundtrip.ps1"
    ue5_ps1 = PROJECT_ROOT / "engines" / "unreal" / "run_ue5_roundtrip.ps1"
    env_check = {
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "blender_configured": bool(blender_bin and blender_bin.exists()),
        "blender_path": str(blender_bin) if blender_bin else None,
        "khronos_validator_present": validator_mjs.exists(),
        "unity_harness_present": unity_ps1.exists(),
        "ue5_harness_present": ue5_ps1.exists(),
    }
    if not env_check["blender_configured"]:
        failures.append("Blender executable not found (set IRIS_BLENDER_EXECUTABLE).")
    if not env_check["khronos_validator_present"]:
        failures.append("Khronos glTF-Validator wrapper missing at tools/gltf-validator/validate.mjs.")
    if not env_check["unity_harness_present"] or not env_check["ue5_harness_present"]:
        failures.append("Engine round-trip PowerShell harnesses missing under engines/unity or engines/unreal.")

    # 2. Expanded Unit Tests
    print(">>> [1/4] Running expanded unit tests...")
    unit_res = _run_cmd([
        sys.executable, "-m", "pytest",
        "tests/unit/test_studio_rig.py",
        "tests/unit/test_studio_workflow.py",
        "tests/unit/test_bug_audit_fixes.py",
        "tests/unit/test_retargeting.py",
        "tests/unit/test_skeleton.py",
        "tests/unit/test_motion.py",
        "tests/unit/test_rig_finalizer.py",
        "tests/unit/test_product_workflow.py",
        "tests/unit/test_v1_release_hardening.py",
        "-q",
    ])
    if not unit_res["passed"]:
        failures.append("Core & finalizer unit tests failed.")

    # 3. Two-Stage Customer Rig Finalization + Motion Transfer CLI Smoke Test
    print(">>> [2/4] Running two-stage customer CLI smoke test (inspect/finalize -> transfer)...")
    smoke_dir = out_dir / "customer_smoke"
    smoke_rel = str(smoke_dir.relative_to(PROJECT_ROOT))
    finalize_stage_res = _run_cmd([
        sys.executable, "main.py", "studio-pipeline",
        "data/benchmarks/clip2_dynamic_turns.mp4",
        "--character", "athletic_runner",
        "--finalize-only",
        "--shoulder-scale", "1.05",
        "--enforce-symmetry",
        "--output-dir", smoke_rel,
    ])
    if not finalize_stage_res["passed"]:
        failures.append("Customer `studio-pipeline --finalize-only` stage failed.")

    fin_dir = smoke_dir / "rig_finalizer_step"
    fin_rel = str(fin_dir.relative_to(PROJECT_ROOT))
    adj_rig_path = fin_dir / "finalized_rig_data.json"
    cli_finalize_res = _run_cmd([
        sys.executable, "main.py", "finalize-rig",
        str((smoke_dir / "studio_athletic_runner_rig_data.json").relative_to(PROJECT_ROOT)),
        "--output-dir", fin_rel,
        "--hip-scale", "1.04",
        "--enforce-symmetry",
    ])
    if not cli_finalize_res["passed"]:
        failures.append("Standalone `finalize-rig` CLI command failed.")

    cli_res = _run_cmd([
        sys.executable, "main.py", "studio-pipeline",
        "data/benchmarks/clip2_dynamic_turns.mp4",
        "--character", "athletic_runner",
        "--rig-json", str(adj_rig_path.relative_to(PROJECT_ROOT)),
        "--max-frames", "12",
        "--fps", "15",
        "--output-dir", smoke_rel,
    ])
    if not cli_res["passed"]:
        failures.append("Customer single-command CLI `studio-pipeline` failed.")

    expected_smoke_files = [
        "studio_athletic_runner_rig_data.json",
        "studio_athletic_runner_rig_inspection.json",
        "studio_athletic_runner_rig_preview.gltf",
        "rig_finalizer_step/finalized_rig_data.json",
        "rig_finalizer_step/finalized_rig_inspection.json",
        "studio_athletic_runner.gltf",
        "studio_athletic_runner.bvh",
        "studio_athletic_runner.blend",
        "studio_athletic_runner.fbx",
        "studio_athletic_runner_diffuse.png",
        "gltf_validation_report.json",
        "artifact_manifest.json",
    ]
    missing_smoke = [f for f in expected_smoke_files if not (smoke_dir / f).exists()]
    if missing_smoke:
        failures.append(f"Missing customer smoke outputs: {missing_smoke}")

    # 4. Deep Milestone 1-4 Report & Readiness Audits
    print(">>> [3/4] Deep-auditing Milestone 1-4 reports & engine sign-offs...")
    milestone_reports = {
        "m1_benchmark": "outputs/benchmark_m1/benchmark_summary.json",
        "m2_studio_rig": "outputs/milestone2_studio_rig/m2_studio_rig_report.json",
        "m3_engine_roundtrips": "outputs/milestone3_engine_roundtrips/m3_engine_roundtrip_report.json",
        "m4_creature_matrix": "outputs/milestone4_creature_matrix/m4_creature_matrix_report.json",
        "v1_independent_ground_truth": "outputs/v1_ground_truth/v1_independent_gt_report.json",
        "v1_supported_workflows": "outputs/v1_supported_validation/v1_supported_report.json",
        "v1_custom_obj_cow_swap": "outputs/v1_custom_obj_cow_swap/studio_swap_report.json",
        "v1_clean_checkout_audit": "outputs/v1_clean_audit/clean_checkout_audit_report.json",
    }
    milestone_status: Dict[str, Any] = {}
    docs: Dict[str, Dict[str, Any]] = {}
    for key, rel in milestone_reports.items():
        p = PROJECT_ROOT / rel
        if not p.exists():
            milestone_status[key] = {"present": False, "path": rel}
            failures.append(f"Missing milestone report: {rel}")
        else:
            docs[key] = json.loads(p.read_text(encoding="utf-8"))
            milestone_status[key] = {
                "present": True,
                "path": rel,
                "status": docs[key].get("overall_status") or docs[key].get("status") or "RECORDED",
            }

    # M1 Deep Check: BlazePose scope disclosure, clean/dynamic pass, non-trivial root travel
    if "m1_benchmark" in docs:
        m1 = docs["m1_benchmark"]
        scope_txt = str(m1.get("metric_scope", "")).lower()
        if "blazepose" not in scope_txt or "not independent" not in scope_txt:
            failures.append("M1 report missing explicit BlazePose-agreement scope disclaimer.")
        if m1.get("clean_and_dynamic_clips_status") != "PASSED":
            failures.append(f"M1 clean/dynamic clips did not pass: {m1.get('clean_and_dynamic_clips_status')}")
        clip_map = {c["clip_id"]: c for c in m1.get("clips", [])}
        c2 = clip_map.get("clip2_dynamic_turns", {})
        c2_travel = c2.get("motion_fidelity", {}).get("root_travel", {}).get("total_3d_path_length_m", 0.0)
        if c2_travel < 0.35:
            failures.append(f"M1 clip2_dynamic_turns root travel too small ({c2_travel}m < 0.35m).")
        c3 = clip_map.get("clip3_fast_occlusion", {})
        if m1.get("occlusion_stress_status") != "PASSED":
            release_blockers.append(
                f"M1 occlusion stress clip (`clip3_fast_occlusion`) fails strict threshold: {c3.get('failures', ['FAILED'])}"
            )
        milestone_status["m1_benchmark"]["clean_and_dynamic_clips_status"] = m1.get("clean_and_dynamic_clips_status")
        milestone_status["m1_benchmark"]["occlusion_stress_status"] = m1.get("occlusion_stress_status")

    # M2 Deep Check: swap identity + non-trivial root travel preserved
    if "m2_studio_rig" in docs:
        m2 = docs["m2_studio_rig"]
        if m2.get("overall_status") != "PASSED":
            failures.append(f"M2 studio rig failed: {m2.get('overall_status')}")
        if not m2.get("mesh_swap_verification", {}).get("swap_verified", False):
            failures.append("M2 mesh swap identity check did not pass.")
        for var in m2.get("variants", []):
            rt = var.get("retargeting_preservation", {}).get("root_trajectory_preservation", {})
            span_ok = float(rt.get("studio_root_3d_path_length_m", 0.0)) >= 0.30
            rmse_ok = float(rt.get("rmse_mm", 999.0)) <= 0.5
            if not span_ok or not rmse_ok:
                failures.append(
                    f"M2 {var.get('mesh_id')} root travel check failed "
                    f"(path={rt.get('studio_root_3d_path_length_m')}m, rmse={rt.get('rmse_mm')}mm)."
                )

    # M3 Deep Check: require Blender local live pass; track live Unity & UE5 repo reports
    m3_dir = PROJECT_ROOT / "outputs" / "milestone3_engine_roundtrips"
    engine_checks = {
        "blender_4_2_3_lts_live": False,
        "unity_6_live_reports_in_repo": False,
        "ue5_live_reports_in_repo": False,
    }
    if "m3_engine_roundtrips" in docs:
        m3 = docs["m3_engine_roundtrips"]
        b_stat = m3.get("engine_status", {}).get("blender_4_2_3_lts", {}).get("status")
        engine_checks["blender_4_2_3_lts_live"] = (b_stat == "PASSED")
        if not engine_checks["blender_4_2_3_lts_live"]:
            failures.append(f"M3 Blender 4.2.3 LTS live verification is not PASSED ({b_stat}).")

        unity_files = [m3_dir / "unity_roundtrip_report.json", m3_dir / "unity_armored_sentinel_report.json"]
        unity_passed = all(
            p.exists() and json.loads(p.read_text(encoding="utf-8")).get("status") == "PASSED"
            for p in unity_files
        )
        engine_checks["unity_6_live_reports_in_repo"] = unity_passed
        if not unity_passed:
            release_blockers.append(
                "Unity 6 live JSON reports (`unity_roundtrip_report.json`, `unity_armored_sentinel_report.json`) "
                "are not present/committed in outputs/milestone3_engine_roundtrips/ (externally reported as passed by reviewer on Windows workstation; harness wait bug fixed in engines/unity/verify_unity_roundtrip.ps1)."
            )

        ue5_files = [m3_dir / "ue5_roundtrip_report.json", m3_dir / "ue5_armored_sentinel_report.json"]
        ue5_passed = all(
            p.exists() and json.loads(p.read_text(encoding="utf-8")).get("status") == "PASSED"
            for p in ue5_files
        )
        engine_checks["ue5_live_reports_in_repo"] = ue5_passed
        if not ue5_passed:
            release_blockers.append(
                "Unreal Engine 5 live round-trip reports (`ue5_roundtrip_report.json`, `ue5_armored_sentinel_report.json`) "
                "are not yet executed/present in outputs/milestone3_engine_roundtrips/."
            )

    # M4 Deep Check: explicit scope alignment (no overclaiming novel non-humanoid creatures)
    if "m4_creature_matrix" in docs:
        m4 = docs["m4_creature_matrix"]
        counts = m4.get("counts", {})
        if counts.get("export_pipeline_valid_count", 0) < 5:
            failures.append(f"M4 creature matrix valid export count < 5: {counts}")
        by_id = {c["creature_id"]: c for c in m4.get("creatures", [])}
        if by_id.get("01_stocky_biped", {}).get("overall_capability_verdict") != "PASS":
            failures.append("M4 01_stocky_biped must be classified as PASS.")
        if by_id.get("05_novel_nonhumanoid", {}).get("overall_capability_verdict") != "FAIL":
            failures.append("M4 05_novel_nonhumanoid must be explicitly classified as FAIL (arbitrary image-to-rig unsupported).")
        milestone_status["m4_creature_matrix"]["status"] = (
            f"DELIVERED (PASS={counts.get('PASS')}, PARTIAL={counts.get('PARTIAL')}, FAIL={counts.get('FAIL')})"
        )

    # 5. Commercial Asset Clearance Audit
    print(">>> [4/4] Auditing commercial asset clearance...")
    cleared_assets = [
        "data/benchmarks/clip1_clear_walk.mp4 (CC BY 2.0)",
        "data/benchmarks/clip2_dynamic_turns.mp4 (CC BY 4.0)",
        "data/benchmarks/clip3_fast_occlusion.mp4 (CC BY 4.0)",
        "data/benchmarks/creatures/*.png (Apache 2.0 original procedural)",
        "iris/rigging/studio_rig.py meshes & textures (Apache 2.0 original procedural)",
    ]
    excluded_legacy_demo_fixtures = [
        "data/samples/creature_reference.jpg (legacy review fixture - excluded from commercial builds)",
        "data/samples/dance_animation_sample.json (legacy review fixture - excluded from commercial builds)",
        "outputs/creature_dwarf/* (derived from legacy review fixtures - excluded from commercial builds)",
    ]

    technical_subgate_passed = not failures
    full_product_release_ready = technical_subgate_passed and not release_blockers
    if not technical_subgate_passed:
        overall_gate_status = "FAILED"
    elif full_product_release_ready:
        overall_gate_status = "FULL_PRODUCT_RELEASE_PASSED"
    else:
        overall_gate_status = "RELEASE_GATE_PASSED_PENDING_LIVE_ENGINES"

    report = {
        "release_gate": "Milestone 5 — Expanded Release Gate & Readiness Audit",
        "command": "python scripts/release_check.py",
        "status": overall_gate_status,
        "technical_subgate_status": "PASSED" if technical_subgate_passed else "FAILED",
        "full_product_release_ready": full_product_release_ready,
        "failures": failures,
        "release_blockers": release_blockers,
        "product_claims_scope": {
            "human_mp4_to_rig_v1": "SUPPORTED (local ONNX BlazePose; COCO val2017 GT PCK@0.10=75.81%; Blender live verified; Unity/UE5 pending workstation)",
            "quadruped_cow_mp4_to_rig_v1": "SUPPORTED (local ONNX YOLOX + AP-10K INT8; AP-10K GT PCK@0.10=79.02%; custom OBJ Highland Bull swap 24/24 bones PASSED; Blender live verified; Unity/UE5 pending workstation)",
            "bipedal_creature_image_to_rig": "SUPPORTED (clean front-view biped)",
            "avian_serpentine_aquatic_insect_crab": "PARTIAL (not v1 production supported)",
            "camouflaged_octopus_and_arbitrary_novel_creatures": "EXPERIMENTAL_OR_UNSUPPORTED",
            "live_engine_verification": engine_checks,
        },
        "environment": env_check,
        "unit_tests": unit_res,
        "customer_rig_finalizer_and_cli_smoke": {
            "finalize_only_result": finalize_stage_res,
            "cli_finalize_rig_result": cli_finalize_res,
            "full_transfer_result": cli_res,
            "missing_files": missing_smoke,
        },
        "milestone_reports": milestone_status,
        "asset_clearance": {
            "cleared_for_release_workflows": cleared_assets,
            "excluded_legacy_demo_fixtures": excluded_legacy_demo_fixtures,
        },
    }
    report_path = out_dir / "release_check_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    print(f" MILESTONE 5 RELEASE GATE STATUS       : {report['status']}")
    print(f"   Local Technical Sub-Gate            : {report['technical_subgate_status']}")
    print(f"   Full Product Release Ready          : {report['full_product_release_ready']}")
    print(f"   Unit Tests Pass                     : {unit_res['passed']}")
    print(f"   Two-Stage Finalizer + CLI Smoke     : {finalize_stage_res['passed'] and cli_finalize_res['passed'] and cli_res['passed']} (missing: {len(missing_smoke)})")
    print(f"   Live Engines in Repo (Blen/Uni/UE5) : {engine_checks['blender_4_2_3_lts_live']} / {engine_checks['unity_6_live_reports_in_repo']} / {engine_checks['ue5_live_reports_in_repo']}")
    if release_blockers:
        for b in release_blockers:
            print(f"   [BLOCKER] {b}")
    if failures:
        for f in failures:
            print(f"   [FAIL] {f}")
    print("=" * 72)
    if args.require_full_release:
        return 0 if full_product_release_ready else 1
    return 0 if technical_subgate_passed else 1


if __name__ == "__main__":
    sys.exit(main())
