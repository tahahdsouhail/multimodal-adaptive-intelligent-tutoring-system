"""Small file-backed model registry for optional future advisors."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


class ModelRegistry:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _read(self) -> List[Dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
            return list(value if isinstance(value, list) else [])
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return []

    def register(self, name: str, version: str, metrics: Dict[str, float], artifact: str = "") -> Dict[str, Any]:
        row = {
            "name": str(name),
            "version": str(version),
            "metrics": {key: float(value) for key, value in metrics.items()},
            "artifact": str(artifact),
            "registered_at": datetime.now(timezone.utc).isoformat(),
        }
        rows = [item for item in self._read() if not (item.get("name") == row["name"] and item.get("version") == row["version"])]
        rows.append(row)
        self.path.write_text(json.dumps(rows, indent=2, sort_keys=True), encoding="utf-8")
        return row

    def latest(self, name: str) -> Dict[str, Any] | None:
        rows = [row for row in self._read() if row.get("name") == name]
        return rows[-1] if rows else None
