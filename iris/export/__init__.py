"""
Multi-format 3D and skeletal asset export subsystem.
"""

from pathlib import Path
from typing import Dict, List, Optional

from iris.core.config import get_settings
from iris.core.events import EventBus, EventType, PipelineEvent
from iris.core.exceptions import ExportError
from iris.core.logging import get_logger
from iris.core.pipeline import ExecutionContext, PipelineStage
from iris.export.base import BaseAssetExporter
from iris.export.blender import BlenderExporter
from iris.export.bvh import BVHExporter
from iris.export.gltf import GlbExporter, GltfExporter

logger = get_logger("iris.export")


class AssetExportStage(PipelineStage):
    """Pipeline stage exporting reconstructed skeletons and animation curves to 3D asset formats."""

    def __init__(
        self,
        name: str = "AssetExportStage",
        formats: Optional[List[str]] = None,
    ) -> None:
        super().__init__(name)
        self.formats = [f.lower() for f in (formats or ["gltf", "bvh", "blender"])]
        self.exporters: Dict[str, BaseAssetExporter] = {
            "gltf": GltfExporter(),
            "glb": GlbExporter(),
            "bvh": BVHExporter(),
            "blender": BlenderExporter(),
        }

    def run(self, context: ExecutionContext, event_bus: Optional[EventBus] = None) -> ExecutionContext:
        if not context.skeleton:
            raise ExportError("No skeleton available in ExecutionContext.")
        if not context.animation:
            raise ExportError("No animation available in ExecutionContext.")

        settings = get_settings()
        out_dir = Path(context.output_dir or (settings.outputs_dir / context.job_id))
        out_dir.mkdir(parents=True, exist_ok=True)
        base_name = f"reconstruction_{context.job_id}"

        logger.info(f"Exporting assets ({', '.join(self.formats)}) to {out_dir}...")

        exported: Dict[str, str] = {}

        # Optional sculpted studio texture for any sculpted creature morphology
        extra_gltf_kwargs: Dict[str, object] = {}
        from iris.rigging.creature_meshes import CreatureMeshDispatcher
        from iris.rigging.quadruped_mesh import generate_cow_studio_texture

        if CreatureMeshDispatcher.is_sculpted_creature(context.skeleton):
            from PIL import Image
            from iris.rigging.avian_mesh import generate_avian_chicken_texture
            from iris.rigging.creature_meshes import AvianMeshBuilder

            tex_path = out_dir / f"{base_name}_diffuse.png"
            if AvianMeshBuilder.matches(context.skeleton):
                tex_arr = generate_avian_chicken_texture(512)
                mat_name = f"AvianPlumageMaterial_{context.skeleton.name}"
                rough = 0.68
            else:
                tex_arr = generate_cow_studio_texture(512)
                mat_name = f"CreatureStudioMaterial_{context.skeleton.name}"
                rough = 0.72
            Image.fromarray(tex_arr).save(str(tex_path))
            extra_gltf_kwargs["texture_path"] = str(tex_path)
            extra_gltf_kwargs["material"] = {
                "name": mat_name,
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0] if AvianMeshBuilder.matches(context.skeleton) else [0.78, 0.80, 0.84, 1.0],
                    "metallicFactor": 0.05,
                    "roughnessFactor": rough,
                },
                "doubleSided": True,
            }

        creature_diag = (context.config_overrides or {}).get("creature_tracking_diagnostics") or (
            context.config_overrides or {}
        ).get("quadruped_tracking_diagnostics")
        if creature_diag:
            import json
            diag_path = out_dir / "creature_tracking_report.json"
            diag_path.write_text(json.dumps(creature_diag, indent=2), encoding="utf-8")
            exported["tracking_report"] = str(diag_path)

        for fmt in self.formats:
            exporter = self.exporters.get(fmt)
            if not exporter:
                logger.warning(f"Unrecognized export format '{fmt}', skipping.")
                continue

            target_path = out_dir / f"{base_name}{exporter.extension}"
            try:
                fmt_kwargs = dict(extra_gltf_kwargs) if fmt in ("gltf", "glb") else {}
                res_path = exporter.export(
                    skeleton=context.skeleton,
                    animation=context.animation,
                    output_path=target_path,
                    **fmt_kwargs,
                )
                exported[fmt] = str(res_path)
                logger.info(f"Exported {fmt.upper()} to: {res_path}")

                # Maintain canonical copy for live viewer and validation
                canonical_path = out_dir / f"reconstruction_skinned_walking{exporter.extension}"
                try:
                    import shutil
                    shutil.copyfile(res_path, canonical_path)
                except Exception:
                    pass

                if event_bus:
                    event_bus.emit(
                        PipelineEvent(
                            event_type=EventType.ASSET_EXPORTED,
                            stage_name=self.name,
                            message=f"Exported {fmt.upper()} asset.",
                            payload={"format": fmt, "path": str(res_path)},
                        )
                    )
            except Exception as e:
                logger.error(f"Failed to export format '{fmt}': {e}")
                raise ExportError(f"Export of {fmt} failed: {e}") from e

        context.exported_assets = exported
        return context


__all__ = [
    "BaseAssetExporter",
    "GltfExporter",
    "GlbExporter",
    "BVHExporter",
    "BlenderExporter",
    "AssetExportStage",
]
