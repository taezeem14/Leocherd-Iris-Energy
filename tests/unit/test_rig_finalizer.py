"""
Unit tests for customer Rig Finalizer workflow, metric root travel recovery,
velocity outlier clamp, REST endpoint `/api/v1/rigs/finalize`, and PowerShell
engine harness blocking/wait validation.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from iris.api.main import app
from iris.motion.reconstruction import MotionProcessingStage
from iris.motion.representation import JointTrajectory
from iris.pose.base import Joint3D, PoseFrame
from iris.rigging.finalizer import RigAdjustmentSpec, RigFinalizer
from iris.rigging.studio_rig import StudioHumanoidRig

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def test_rig_finalizer_inspect_and_adjustments(tmp_path: Path):
    skel = StudioHumanoidRig.build_skeleton()
    # Introduce small asymmetry on LeftForeArm before finalizing
    skel.joints["LeftForeArm"].rest_world_pos[1] += 0.04

    before_report = RigFinalizer.inspect(skel)
    assert before_report["joint_count"] == 19
    assert before_report["bone_count"] == 18
    assert before_report["max_bilateral_asymmetry_m"] >= 0.039

    spec = RigAdjustmentSpec(
        target_height_m=1.95,
        ground_snap=True,
        ground_y=0.0,
        enforce_symmetry=True,
        shoulder_width_scale=1.12,
        hip_width_scale=1.08,
        arm_length_scale=1.05,
        leg_length_scale=1.04,
        joint_offsets={"Head": [0.0, 0.01, 0.0]},
        propagate_children=True,
    )
    final_skel, diff = RigFinalizer.finalize(skel, spec)

    assert diff["after"]["joint_count"] == 19
    assert diff["after"]["bone_count"] == 18
    assert abs(diff["after"]["ground_min_y_m"]) < 1e-4
    assert diff["after"]["max_bilateral_asymmetry_m"] < 1e-5
    assert abs(diff["after"]["joint_height_span_m"] - 1.95) < 0.03
    assert diff["after"]["shoulder_span_m"] > before_report["shoulder_span_m"]
    assert all(b.rest_length > 1e-3 for b in final_skel.bones.values())

    rig_file = tmp_path / "custom_rig.json"
    RigFinalizer.save_rig(final_skel, rig_file)
    reloaded = RigFinalizer.load_rig(rig_file)
    assert len(reloaded.joints) == 19
    assert np.allclose(
        reloaded.joints["LeftShoulder"].rest_world_pos,
        final_skel.joints["LeftShoulder"].rest_world_pos,
        atol=1e-5,
    )


def test_cli_finalize_rig_command(tmp_path: Path):
    skel = StudioHumanoidRig.build_skeleton()
    src_json = tmp_path / "studio_rig.json"
    fin_dir = tmp_path / "fin_out"
    RigFinalizer.save_rig(skel, src_json)

    proc = subprocess.run(
        [
            sys.executable, "main.py", "finalize-rig",
            str(src_json),
            "--output-dir", str(fin_dir),
            "--shoulder-scale", "1.15",
            "--enforce-symmetry",
            "--target-height", "1.88",
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    out_json = fin_dir / "finalized_rig_data.json"
    rep_json = fin_dir / "finalized_rig_inspection.json"
    assert out_json.exists() and rep_json.exists()
    rep = json.loads(rep_json.read_text(encoding="utf-8"))
    assert rep["after"]["shoulder_span_m"] > rep["before"]["shoulder_span_m"]


def test_api_finalize_rig_endpoint():
    client = TestClient(app)
    resp = client.post(
        "/api/v1/rigs/finalize",
        json={
            "rig_id": "studio_hero",
            "adjustments": {
                "shoulder_width_scale": 1.1,
                "enforce_symmetry": True,
                "target_height_m": 1.9,
            },
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["after"]["joint_count"] == 19
    assert len(body["finalized_rig_data"]["joints"]) == 19


def test_metric_root_travel_recovery_and_spike_clamp():
    T = 20
    timestamps = np.arange(T, dtype=np.float32) / 15.0
    xs = np.linspace(0.30, 0.60, T)

    poses = [
        PoseFrame(
            frame_index=t,
            timestamp_sec=float(timestamps[t]),
            joints={
                "Hips": Joint3D(
                    name="Hips", x=0.0, y=0.0, z=0.0, confidence=0.95,
                    screen_x=float(xs[t]), screen_y=0.55,
                ),
                "Chest": Joint3D(
                    name="Chest", x=0.0, y=0.50, z=0.0, confidence=0.95,
                    screen_x=float(xs[t]), screen_y=0.35,
                ),
            },
        )
        for t in range(T)
    ]
    hips_pos = np.zeros((T, 3), dtype=np.float32)
    chest_pos = np.tile(np.array([0.0, 0.50, 0.0], dtype=np.float32), (T, 1))
    confs = np.ones(T, dtype=np.float32)
    trajectories = {
        "Hips": JointTrajectory(name="Hips", timestamps=timestamps, positions=hips_pos.copy(), confidences=confs.copy()),
        "Chest": JointTrajectory(name="Chest", timestamps=timestamps, positions=chest_pos.copy(), confidences=confs.copy()),
    }

    MotionProcessingStage._recover_metric_root_travel(poses, trajectories, timestamps, aspect_ratio=1.0)
    span_x = float(np.ptp(trajectories["Hips"].positions[:, 0]))
    # 0.30 screen width * (0.50m / 0.20 screen height = 2.5) ~= 0.75m (with slight Savgol/OneEuro smoothing)
    assert 0.50 < span_x < 0.90

    # Velocity outlier test flags isolated low/mid-conf teleport spike while keeping normal frames valid
    pts = np.column_stack([np.linspace(0, 1, T), np.zeros(T), np.zeros(T)]).astype(np.float32)
    pts[10] += np.array([1.5, -1.2, 0.8], dtype=np.float32)
    raw_confs = np.full(T, 0.60, dtype=np.float32)
    cleaned_conf = MotionProcessingStage._reject_velocity_outliers(pts, raw_confs, timestamps)
    assert cleaned_conf[10] == 0.0
    assert cleaned_conf[5] == raw_confs[5]


def test_powershell_harnesses_block_wait_and_parse_cleanly():
    unity_ps1 = PROJECT_ROOT / "engines" / "unity" / "verify_unity_roundtrip.ps1"
    ue5_ps1 = PROJECT_ROOT / "engines" / "unreal" / "run_ue5_roundtrip.ps1"

    for script_path in (unity_ps1, ue5_ps1):
        text = script_path.read_text(encoding="utf-8")
        assert "Start-Process" in text
        assert "WaitForExit" in text or "-Wait" in text
        assert 'status -ne "PASSED"' in text

        # Verify PowerShell parser checks both scripts with zero syntax errors when PowerShell is available
        import shutil
        if shutil.which("powershell") is None:
            continue
        ps_cmd = (
            f"$errors = $null; "
            f"[void][System.Management.Automation.Language.Parser]::ParseFile('{script_path}', [ref]$null, [ref]$errors); "
            f"if ($errors.Count -gt 0) {{ $errors | ForEach-Object {{ Write-Error $_ }}; exit 1 }}"
        )
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"PS syntax error in {script_path}: {proc.stderr}"
