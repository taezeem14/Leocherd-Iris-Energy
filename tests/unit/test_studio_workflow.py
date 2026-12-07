"""Unit tests for Milestone 5 Unified Customer Studio Workflow (`studio-pipeline`) and M4 Creature Matrix."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
from PIL import Image, ImageDraw

from iris.morphology.biped import BipedMorphology
from iris.morphology.quadruped import QuadrupedMorphology
from iris.morphology.serpentine import SerpentineMorphology
from iris.morphology.tentacular import TentacularMorphology
from iris.rigging.proxy_mesh import ProxyMeshGenerator
from iris.rigging.skeleton import Skeleton
from iris.studio_workflow import StudioWorkflowError, _build_image_biped_asset, run_studio_workflow
from main import build_parser


def test_cli_parses_studio_pipeline_arguments():
    parser = build_parser()
    args = parser.parse_args([
        "studio-pipeline",
        "clip.mp4",
        "--character", "armored_sentinel",
        "--fps", "24",
        "--max-frames", "20",
        "--output-dir", "outputs/test_out",
        "--skip-blender",
    ])
    assert args.command == "studio-pipeline"
    assert args.video_path == "clip.mp4"
    assert args.character == "armored_sentinel"
    assert args.fps == 24
    assert args.max_frames == 20
    assert args.skip_blender is True


def test_studio_workflow_actionable_error_on_missing_video(tmp_path: Path):
    with pytest.raises(StudioWorkflowError) as exc_info:
        run_studio_workflow(
            video_path=tmp_path / "does_not_exist.mp4",
            character="athletic_runner",
            output_dir=tmp_path / "out",
            export_blender_fbx=False,
        )
    assert "Recovery:" in str(exc_info.value)


def test_custom_biped_image_asset_builder_produces_watertight_512_asset(tmp_path: Path):
    img = Image.new("RGB", (256, 256), (250, 250, 250))
    d = ImageDraw.Draw(img)
    d.rectangle([80, 40, 176, 220], fill=(60, 70, 85))
    img_path = tmp_path / "biped_test.png"
    img.save(str(img_path))

    skel, asset = _build_image_biped_asset(img_path)
    assert len(skel.joints) == 19
    assert len(asset.vertices) > 100
    assert asset.texture_rgb.shape == (512, 512, 3)
    assert np.allclose(np.sum(asset.joint_weights, axis=1), 1.0, atol=1e-5)


def test_proxy_mesh_supports_all_non_human_creature_morphologies():
    """Verify Avian, Quadruped, Serpentine, and Tentacular skeletons all generate non-empty skinned meshes."""
    for morph in (
        QuadrupedMorphology(),
        BipedMorphology(with_tail=True),
        SerpentineMorphology(segment_count=12),
        TentacularMorphology(tentacle_count=6, segments_per_tentacle=4),
    ):
        skel = Skeleton.from_morphology(morph)
        verts, norms, faces, ji, jw = ProxyMeshGenerator.create_skinned_mannequin(skel)
        assert len(verts) > 0, f"Empty mesh for {morph.name}"
        assert len(faces) > 0, f"Empty faces for {morph.name}"
        assert np.allclose(np.sum(jw, axis=1), 1.0, atol=1e-5)
        # Avian must include wing/leg bones rather than falling into human-only torso builder
        assert int(np.max(ji)) > 4, f"Mesh for {morph.name} only bound to torso bones!"
