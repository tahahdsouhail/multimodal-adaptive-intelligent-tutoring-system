"""Dependency-light HTTP API for the new application services."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict

from ..application.learning_cycle import LearningCycle
from ..domain.learning_target import LearningTarget
from ..interfaces.web_commands import WebCommandDispatcher


class _Handler(BaseHTTPRequestHandler):
    cycle: LearningCycle
    dispatcher = WebCommandDispatcher()

    def _json(self, status: int, body: Dict[str, Any]) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        return dict(json.loads(self.rfile.read(length) or b"{}"))

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._json(HTTPStatus.OK, {"ok": True, "service": "zeus_next"})
        elif self.path == "/help":
            self._json(HTTPStatus.OK, self.dispatcher.dispatch("help"))
        else:
            self._json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        try:
            body = self._body()
            if self.path == "/profile":
                profile = self.cycle.profile(str(body.get("learner_id") or "anonymous"), body.get("answers"))
                self._json(HTTPStatus.OK, {"ok": True, "profile": profile.to_dict()})
                return
            if self.path == "/target":
                profile = self.cycle.profile(str(body.get("learner_id") or "anonymous"))
                target = self.cycle.define_target(profile, str(body.get("title") or "Learning target"), str(body.get("domain") or "general"), body.get("objectives"), material_ids=body.get("material_ids", []))
                self._json(HTTPStatus.OK, {"ok": True, "target": target.to_dict()})
                return
            if self.path == "/benchmark":
                profile = self.cycle.profile(str(body.get("learner_id") or "anonymous"))
                target = LearningTarget.from_dict(dict(body["target"]))
                result = self.cycle.run_baseline(profile, target, dict(body.get("answers") or {}))
                self._json(HTTPStatus.OK, {"ok": True, "benchmark": result})
                return
            if self.path == "/intervention/start":
                profile = self.cycle.profile(str(body.get("learner_id") or "anonymous"))
                target = LearningTarget.from_dict(dict(body["target"]))
                result = self.cycle.start_intervention(profile, target, dict(body["benchmark"]))
                self._json(HTTPStatus.OK, {"ok": True, "intervention": result})
                return
            if self.path == "/intervention/complete":
                profile = self.cycle.profile(str(body.get("learner_id") or "anonymous"))
                result = self.cycle.complete_intervention(profile, str(body.get("post_answer") or ""), feedback=body.get("feedback"), duration_seconds=float(body.get("duration_seconds", 0.0)), behavioral_signal_summary=dict(body.get("behavioral_signal_summary") or {}))
                self._json(HTTPStatus.OK, {"ok": True, "completion": result})
                return
            if self.path == "/command":
                self._json(HTTPStatus.OK, self.dispatcher.dispatch(body.get("command", ""), body))
                return
            self._json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not found"})
        except (ValueError, KeyError, RuntimeError, TypeError, json.JSONDecodeError) as exc:
            self._json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})

    def log_message(self, format: str, *args: Any) -> None:
        return


def serve(cycle: LearningCycle, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    handler = type("ZeusNextHandler", (_Handler,), {"cycle": cycle})
    server = ThreadingHTTPServer((host, int(port)), handler)
    print(f"ZEUS Next API listening on http://{host}:{port}")
    server.serve_forever()
    return server
