"""Regression unit tests verifying fixes for Bugs #13 through #22."""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import pytest
from fastapi.testclient import TestClient

from iris.api.main import app
from iris.compute.base import JobSpecification
from iris.compute.local_cpu import LocalCPUProvider
from iris.export.bvh import BVHExporter
from iris.export.gltf import GltfExporter
from iris.retargeting.animation import SkeletalAnimation
from iris.rigging.orientation import QuaternionMath
from iris.rigging.studio_rig import StudioHumanoidRig
from scripts.validate_gltf_strict import validate_gltf_strict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _dummy_anim(skel, frames: int = 5) -> SkeletalAnimation:
    return SkeletalAnimation(
        name="BugAuditAnim",
        fps=15.0,
        timestamps=np.arange(frames, dtype=np.float32) / 15.0,
        root_joint_name=skel.root_name,
        root_translations=np.tile(skel.joints[skel.root_name].rest_world_pos, (frames, 1)).astype(np.float32),
        rotations={j: np.tile(QuaternionMath.identity(), (frames, 1)).astype(np.float32) for j in skel.joints},
    )


def test_gltf_exporter_bindpose_invariance_when_skeleton_left_posed(tmp_path: Path):
    """Bug #17: GltfExporter must emit valid G_j * IBM_j == I_4x4 even if skeleton was left posed."""
    skel = StudioHumanoidRig.build_skeleton()
    anim = _dummy_anim(skel)

    # Deliberately dirty local_rotation and world_rotation on parent & child joints without reset_to_rest()
    q_rot = np.array([math.cos(0.4), math.sin(0.4), 0.0, 0.0], dtype=np.float32)
    for jn in ("Hips", "Spine", "Chest", "LeftArm", "LeftForeArm"):
        skel.joints[jn].local_rotation = q_rot.copy()
        skel.joints[jn].world_rotation = q_rot.copy()

    gltf_out = tmp_path / "posed_skeleton_test.gltf"
    GltfExporter().export(skel, anim, gltf_out)

    res = validate_gltf_strict(gltf_out, check_ibms=True)
    assert res.is_valid, f"Bindpose cancellation failed on posed skeleton: {res.errors}"
    assert len(res.warnings) == 0


def test_bvh_exporter_leaf_end_sites_follow_parent_bone_direction(tmp_path: Path):
    """Bug #18: Leaf End Sites must extend along parent->leaf direction rather than hardcoded +Y."""
    skel = StudioHumanoidRig.build_skeleton()
    anim = _dummy_anim(skel)
    bvh_out = tmp_path / "leaf_dirs.bvh"
    BVHExporter().export(skel, anim, bvh_out)

    lines = [ln.strip() for ln in bvh_out.read_text(encoding="utf-8").splitlines()]
    end_offsets = {}
    current_joint = None
    for idx, ln in enumerate(lines):
        if ln.startswith("JOINT ") or ln.startswith("ROOT "):
            current_joint = ln.split()[1]
        elif ln == "End Site" and current_joint:
            # Next line is '{', then 'OFFSET x y z'
            off_parts = lines[idx + 2].split()
            end_offsets[current_joint] = [float(off_parts[1]), float(off_parts[2]), float(off_parts[3])]

    # LeftHand points -X, RightHand points +X, LeftFoot/RightFoot point -Y
    assert end_offsets["LeftHand"][0] < -0.05
    assert end_offsets["RightHand"][0] > 0.05
    assert end_offsets["LeftFoot"][1] < -0.05
    assert end_offsets["RightFoot"][1] < -0.05


def test_fastapi_assets_blocks_path_traversal_and_supports_nested_downloads():
    """Bug #14: FastAPI asset endpoints must reject '..' traversal & wildcards and resolve nested studio folders."""
    client = TestClient(app)

    # Path traversal & wildcard extension attacks must return 400
    assert client.get("/api/v1/assets/download/*").status_code == 400
    assert client.get("/api/v1/assets/download/exe").status_code == 400
    assert client.get("/api/v1/assets/download/gltf?job=../../iris").status_code == 400
    assert client.get("/api/v1/rigs/..%5C..%5Ciris").status_code in (400, 404)

    # Nested M2 studio rig download must succeed cleanly
    m2_gltf = PROJECT_ROOT / "outputs" / "milestone2_studio_rig" / "studio_athletic_runner" / "studio_athletic_runner.gltf"
    if m2_gltf.exists():
        resp = client.get("/api/v1/assets/download/gltf?job=milestone2_studio_rig/studio_athletic_runner")
        assert resp.status_code == 200
        assert len(resp.content) > 1000


def test_fastapi_cors_wildcard_compliance_and_empty_filename_upload():
    """Bugs #20 & #21: Wildcard CORS must not emit allow-credentials: true; empty upload filename returns 400."""
    client = TestClient(app)
    resp = client.options(
        "/api/v1/health",
        headers={"Origin": "http://example.com", "Access-Control-Request-Method": "GET"},
    )
    assert resp.headers.get("access-control-allow-credentials") != "true"

    up_resp = client.post("/api/v1/uploads", files={"file": ("   ", b"dummy", "video/mp4")})
    assert up_resp.status_code == 400


def test_local_cpu_provider_exports_requested_assets(tmp_path: Path):
    """Bug #13: LocalCPUProvider job worker must execute AssetExportStage and populate output_assets."""
    sample_vid = PROJECT_ROOT / "data" / "samples" / "sample_walk.mp4"
    if not sample_vid.exists():
        pytest.skip("sample_walk.mp4 fixture not present")

    provider = LocalCPUProvider()
    spec = JobSpecification(
        job_id="bug13_test",
        video_path=str(sample_vid),
        output_dir=str(tmp_path),
        morphology="human",
        target_fps=10,
        export_formats=["gltf", "bvh"],
        config_overrides={"max_frames": 4},
    )
    provider._jobs[spec.job_id] = provider.get_job_status(spec.job_id)
    provider._run_job_worker(spec)

    result = provider.retrieve_result(spec.job_id)
    assert result.success, f"LocalCPUProvider failed: {result.error_message}"
    assert "gltf" in result.output_assets
    assert "bvh" in result.output_assets
    assert Path(result.output_assets["gltf"]).exists()
    assert Path(result.output_assets["bvh"]).exists()


def test_unity_and_ue5_verifiers_and_viewer_html_regressions():
    """Bugs #15, #16, & #19: Check Unity C#, UE5 Python, and WebGL viewer regression invariants."""
    unity_cs = (PROJECT_ROOT / "engines" / "unity" / "Editor" / "IrisRoundTripVerifier.cs").read_text(encoding="utf-8")
    assert "Path.Combine(Application.dataPath, \"IrisRoundTrip\")" in unity_cs
    assert "AssetDatabase.WriteImportSettingsIfDirty(assetPath)" in unity_cs

    ue5_py = (PROJECT_ROOT / "engines" / "unreal" / "verify_ue5_roundtrip.py").read_text(encoding="utf-8")
    assert 'b.get_editor_property("name")' not in ue5_py
    assert "comp.get_num_bones()" in ue5_py
    assert "comp.get_bone_name(" in ue5_py

    viewer_html = (PROJECT_ROOT / "viewer" / "index.html").read_text(encoding="utf-8")
    assert "loader.parse(buffer, basePath," in viewer_html
    assert "mixer.update(0);" in viewer_html
    assert "studio_athletic_runner.gltf" in viewer_html
