"""Media asset indexing without requiring a vision dependency."""

from __future__ import annotations

import hashlib
import mimetypes
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List


@dataclass
class MediaAsset:
    media_id: str
    path: str
    media_type: str
    sha256: str
    size_bytes: int
    alt_text: str = ""
    concept_ids: List[str] = field(default_factory=list)
    metadata: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


class MediaRepository:
    SUPPORTED = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg"}

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.assets: Dict[str, MediaAsset] = {}

    def index(self, paths: Iterable[Path] | None = None) -> List[MediaAsset]:
        candidates = list(paths) if paths is not None else [path for path in self.root.rglob("*") if path.is_file()]
        for path in candidates:
            path = Path(path)
            if path.suffix.lower() not in self.SUPPORTED:
                continue
            try:
                data = path.read_bytes()
            except OSError:
                continue
            digest = hashlib.sha256(data).hexdigest()
            media_id = f"media_{digest[:16]}"
            self.assets[media_id] = MediaAsset(
                media_id=media_id,
                path=str(path),
                media_type=mimetypes.guess_type(path.name)[0] or "application/octet-stream",
                sha256=digest,
                size_bytes=len(data),
                alt_text=path.stem.replace("_", " "),
            )
        return list(self.assets.values())

    def get(self, media_id: str) -> MediaAsset | None:
        return self.assets.get(media_id)

    def attach(self, media_id: str, concept_id: str) -> None:
        asset = self.assets[media_id]
        if concept_id not in asset.concept_ids:
            asset.concept_ids.append(concept_id)
