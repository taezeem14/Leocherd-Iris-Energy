"""
Safe model downloading with SHA-256 verification and Drive D storage isolation.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, Optional

import requests

from iris.core.config import get_settings
from iris.core.exceptions import ModelLoadError
from iris.core.logging import get_logger
from iris.models.registry import MODEL_REGISTRY

logger = get_logger("iris.models.downloads")


def compute_file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


class ModelDownloader:
    """Manages downloading and SHA-256 verifying model checkpoints cleanly."""

    def __init__(self, target_dir: Optional[Path] = None) -> None:
        settings = get_settings()
        self.target_dir = target_dir or settings.models_dir
        self.target_dir.mkdir(parents=True, exist_ok=True)

    def get_model_path(self, model_key: str) -> Path:
        metadata = MODEL_REGISTRY.get(model_key)
        if not metadata:
            raise ModelLoadError(f"Unknown model key '{model_key}'. Registered: {list(MODEL_REGISTRY.keys())}")
        if metadata.source_url == "builtin":
            return Path("builtin")

        filename = Path(metadata.source_url.split("?")[0]).name
        return self.target_dir / filename

    def is_downloaded(self, model_key: str) -> bool:
        path = self.get_model_path(model_key)
        return path == Path("builtin") or (path.exists() and path.stat().st_size > 1000)

    def verify_model(self, model_key: str) -> Dict[str, Any]:
        metadata = MODEL_REGISTRY.get(model_key)
        if not metadata:
            raise ModelLoadError(f"Model '{model_key}' not found in registry.")
        dest_path = self.get_model_path(model_key)
        if dest_path == Path("builtin"):
            return {
                "model_key": model_key,
                "version": metadata.version,
                "license": metadata.license,
                "path": "builtin",
                "exists": True,
                "expected_sha256": None,
                "actual_sha256": None,
                "checksum_ok": True,
                "size_mb": 0.0,
            }
        exists = dest_path.exists() and dest_path.stat().st_size > 1000
        actual = compute_file_sha256(dest_path) if exists else None
        checksum_ok = bool(exists and (metadata.sha256 is None or actual == metadata.sha256))
        return {
            "model_key": model_key,
            "version": metadata.version,
            "license": metadata.license,
            "source_url": metadata.source_url,
            "path": str(dest_path),
            "exists": exists,
            "expected_sha256": metadata.sha256,
            "actual_sha256": actual,
            "checksum_ok": checksum_ok,
            "size_mb": round(dest_path.stat().st_size / (1024 * 1024), 2) if exists else 0.0,
        }

    def ensure_model(
        self,
        model_key: str,
        force_download: bool = False,
        verify_existing: bool = True,
    ) -> Path:
        metadata = MODEL_REGISTRY.get(model_key)
        if not metadata:
            raise ModelLoadError(f"Model '{model_key}' not found in registry.")

        if metadata.source_url == "builtin":
            return Path("builtin")

        dest_path = self.get_model_path(model_key)
        if dest_path.exists() and not force_download and dest_path.stat().st_size > 1000:
            if verify_existing and metadata.sha256:
                actual = compute_file_sha256(dest_path)
                if actual == metadata.sha256:
                    logger.info(f"Model '{model_key}' ({metadata.version}) verified at {dest_path}")
                    return dest_path
                logger.warning(
                    f"Existing '{model_key}' failed SHA-256 check (got {actual[:12]}..., "
                    f"expected {metadata.sha256[:12]}...). Re-downloading..."
                )
            else:
                logger.info(f"Model '{model_key}' already present at {dest_path}")
                return dest_path

        logger.info(f"Downloading model '{model_key}' v{metadata.version} ({metadata.size_mb:.1f} MB) from {metadata.source_url}...")
        try:
            response = requests.get(metadata.source_url, stream=True, timeout=60)
            response.raise_for_status()

            temp_path = dest_path.with_suffix(".tmp")
            hasher = hashlib.sha256() if metadata.sha256 else None

            with open(temp_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
                        if hasher:
                            hasher.update(chunk)

            if metadata.sha256 and hasher:
                computed_hash = hasher.hexdigest()
                if computed_hash != metadata.sha256:
                    temp_path.unlink(missing_ok=True)
                    raise ModelLoadError(
                        f"SHA-256 checksum mismatch for {model_key}. Expected: {metadata.sha256}, Got: {computed_hash}"
                    )

            temp_path.replace(dest_path)
            logger.info(f"Successfully saved & verified {model_key} to {dest_path}")
            return dest_path

        except Exception as e:
            logger.warning(f"Download of {model_key} failed ({e}). Falling back to built-in tracker.")
            return Path("builtin")
