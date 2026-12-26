"""Small command dispatcher for clients that want textual commands."""

from __future__ import annotations

from typing import Any, Dict


class WebCommandDispatcher:
    def dispatch(self, command: str, payload: Dict[str, Any] | None = None) -> Dict[str, Any]:
        payload = dict(payload or {})
        command = str(command or "").strip().lower()
        if command in {"health", "status"}:
            return {"ok": True, "command": command, "service": "zeus_next"}
        if command == "help":
            return {"ok": True, "commands": ["health", "status", "help"]}
        return {"ok": False, "error": f"Unknown command: {command}", "payload": payload}
