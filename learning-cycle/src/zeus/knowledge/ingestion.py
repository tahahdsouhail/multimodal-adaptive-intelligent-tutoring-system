"""Ingest text, JSON, and image references into typed content structures."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List

from .media_repository import MediaAsset, MediaRepository


@dataclass
class ContentMaterial:
    material_id: str
    title: str
    source_path: str
    media_ids: List[str] = field(default_factory=list)
    text: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ContentIngestor:
    def __init__(self, media_repository: MediaRepository):
        self.media_repository = media_repository

    def ingest(self, path: Path) -> ContentMaterial:
        path = Path(path)
        material_id = "material_" + path.stem.lower().replace(" ", "_")
        text = ""
        metadata: Dict[str, Any] = {"extension": path.suffix.lower()}
        if path.suffix.lower() in {".txt", ".md", ".rst", ".csv"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
        elif path.suffix.lower() == ".json":
            raw = json.loads(path.read_text(encoding="utf-8"))
            text = json.dumps(raw, ensure_ascii=False, indent=2)
            metadata["json"] = True
        elif path.suffix.lower() in MediaRepository.SUPPORTED:
            assets = self.media_repository.index([path])
            return ContentMaterial(material_id, path.stem, str(path), [asset.media_id for asset in assets], metadata={"media": True})
        else:
            text = path.read_text(encoding="utf-8", errors="ignore") if path.exists() else ""
        return ContentMaterial(material_id, path.stem, str(path), [], text, metadata)

    def ingest_directory(self, directory: Path) -> List[ContentMaterial]:
        directory = Path(directory)
        materials: List[ContentMaterial] = []
        self.media_repository.index()
        for path in sorted(directory.rglob("*")):
            if path.is_file() and path.suffix.lower() in {".txt", ".md", ".rst", ".csv", ".json", *MediaRepository.SUPPORTED}:
                try:
                    materials.append(self.ingest(path))
                except (OSError, ValueError, TypeError, json.JSONDecodeError):
                    continue
        return materials
