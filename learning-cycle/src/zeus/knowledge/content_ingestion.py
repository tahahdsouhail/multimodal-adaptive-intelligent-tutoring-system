"""Public content-ingestion facade matching the new architecture vocabulary."""

from __future__ import annotations

from pathlib import Path
from typing import List

from .ingestion import ContentIngestor, ContentMaterial
from .media_repository import MediaRepository


class ContentIngestionService:
    def __init__(self, root: Path):
        self.media = MediaRepository(root)
        self.ingestor = ContentIngestor(self.media)

    def ingest_path(self, path: Path) -> ContentMaterial:
        return self.ingestor.ingest(path)

    def ingest_directory(self, path: Path) -> List[ContentMaterial]:
        return self.ingestor.ingest_directory(path)
