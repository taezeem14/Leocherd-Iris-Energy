"""
Unit & end-to-end pipeline tests for the Universal Creature Video-to-Rig system
covering all 7 body plans (`human`, `quadruped`, `avian`, `serpentine`, `insect`,
`aquatic`, dynamic multi-limbed `tentacular`), `--morphology auto` body-plan
adaptation, watertight creature meshes, and unsupported blank-video rejection.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from iris.core.exceptions import IrisError, PoseEstimationError
from iris.core.pipeline import ExecutionContext, Pipeline
from iris.export import AssetExportStage
from iris.export.unity import UnityRigProfile
from iris.morphology import MorphologyRegistry
from iris.morphology.aquatic import AquaticMorphology
from iris.morphology.biped import BipedMorphology
from iris.morphology.insect import InsectMorphology
from iris.morphology.quadruped import QuadrupedMorphology
from iris.morphology.serpentine import SerpentineMorphology
from iris.morphology.tentacular import TentacularMorphology
from iris.motion.reconstruction import MotionProcessingStage
from iris.pose.estimator import PoseEstimationStage
from iris.retargeting.animation import AnimationGenerationStage
from iris.rigging.creature_meshes import CreatureMeshDispatcher
from iris.rigging.skeleton import Skeleton
from iris.rigging.topology import SkeletonReconstructionStage
from iris.video.ingestion import VideoIngestionStage
from scripts.benchmark_motion_fidelity import evaluate_gltf_fk
from scripts.validate_gltf_strict import validate_gltf_strict
from scripts.verify_all_creatures import _generate_synthetic_creature_video
from tests.fixtures.synthetic_meshes import is_mesh_watertight


def test_all_creature_morphologies_build_watertight_sculpted_meshes():
    morphs = [
        QuadrupedMorphology(),
        BipedMorphology(with_tail=True),
        SerpentineMorphology(segment_count=12),
        InsectMorphology(),
        AquaticMorphology(),
        TentacularMorphology(tentacle_count=5, segments_per_tentacle=4),
    ]
    for morph in morphs:
        skel = Skeleton.from_morphology(morph)
        assert CreatureMeshDispatcher.is_sculpted_creature(skel), morph.name
        built = CreatureMeshDispatcher.build_creature_mesh(skel)
        assert built is not None
        verts, norms, uvs, faces, ji, jw = built
        assert len(verts) > 100 and len(faces) > 150
        assert uvs.shape == (len(verts), 2)
        assert norms.shape == (len(verts), 3)
        assert np.all(np.isfinite(verts))
        assert np.allclose(np.sum(jw, axis=1), 1.0, atol=1e-5)
        assert is_mesh_watertight(faces), f"{morph.name} sculpted mesh has open boundary edges"


@pytest.mark.parametrize(
    "morph_name,expected_min_rot_joints",
    [
        ("avian", 5),
        ("serpentine", 4),
        ("insect", 6),
        ("aquatic", 5),
        ("tentacular", 4),  # Measured radial peak motion only (synthetic tentacle sine curl removed)
    ],
)
def test_auto_morphology_adapts_skeleton_mesh_and_motion(tmp_path: Path, morph_name: str, expected_min_rot_joints: int):
    vid = tmp_path / f"{morph_name}.mp4"
    _generate_synthetic_creature_video(morph_name, vid, frames=16, fps=15.0)
    out_dir = tmp_path / f"out_{morph_name}"

    ctx = ExecutionContext(
        input_path=str(vid),
        output_dir=str(out_dir),
        morphology_name="auto",
        target_fps=15,
    )
    pipe = Pipeline(f"AutoTest_{morph_name}")
    pipe.add_stage(VideoIngestionStage())
    pipe.add_stage(PoseEstimationStage())
    pipe.add_stage(MotionProcessingStage())
    pipe.add_stage(SkeletonReconstructionStage())
    pipe.add_stage(AnimationGenerationStage())
    pipe.add_stage(AssetExportStage(formats=["gltf", "bvh"]))
    res = pipe.execute(ctx)

    assert res.morphology_name == morph_name
    gltf_path = Path(res.exported_assets["gltf"])
    assert gltf_path.exists()
    assert (out_dir / "creature_tracking_report.json").exists()

    # Check adaptive limb count on 5-arm tentacular synthetic input
    if morph_name == "tentacular":
        t_arms = {k.split("_")[1] for k in res.skeleton.joints if k.startswith("Tentacle_")}
        assert len(t_arms) == 5

    strict = validate_gltf_strict(gltf_path, check_ibms=True)
    assert strict.is_valid, strict.errors
    u_prof = UnityRigProfile.validate(gltf_path)
    assert u_prof.is_valid, u_prof.errors

    fk = evaluate_gltf_fk(gltf_path)
    rot_joints = []
    for jn, q_arr in fk["fk_rotations_xyzw"].items():
        dots = np.clip(np.abs(np.sum(q_arr * q_arr[:1], axis=1)), -1.0, 1.0)
        if float(np.max(np.degrees(2.0 * np.arccos(dots)))) > 1.0:
            rot_joints.append(jn)
    assert len(rot_joints) >= expected_min_rot_joints


def test_blank_uniform_video_reports_explicit_unsupported_error(tmp_path: Path):
    vid = tmp_path / "blank.mp4"
    vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (240, 180))
    for _ in range(10):
        vw.write(np.full((180, 240, 3), (80, 140, 80), dtype=np.uint8))
    vw.release()

    ctx = ExecutionContext(input_path=str(vid), output_dir=str(tmp_path / "out_blank"), morphology_name="auto", target_fps=15)
    pipe = Pipeline("BlankTest")
    pipe.add_stage(VideoIngestionStage())
    pipe.add_stage(PoseEstimationStage())
    with pytest.raises(IrisError, match="Unsupported or blank") as exc_info:
        pipe.execute(ctx)
    assert isinstance(exc_info.value.__cause__, PoseEstimationError)
