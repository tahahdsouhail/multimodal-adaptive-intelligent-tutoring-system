"""LLM boundary with deterministic fallback and optional OpenAI-compatible HTTP."""

from __future__ import annotations

import json
import os
from typing import Any, Dict
from urllib import request

from .fallback_renderer import FallbackRenderer


class LLMGateway:
    def __init__(self, mode: str = "fallback", model: str = "", base_url: str = ""):
        self.mode = str(mode or "fallback").lower()
        self.model = model or os.environ.get("THRONGLET_LLM_MODEL", "")
        self.base_url = (base_url or os.environ.get("THRONGLET_LLM_BASE_URL", "")).rstrip("/")
        self.fallback = FallbackRenderer()

    def generate(self, prompt: str, *, fallback_text: str = "") -> str:
        if self.mode not in {"openai_compat", "openai"} or not self.base_url or not self.model:
            return fallback_text
        payload = json.dumps({"model": self.model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.2}).encode()
        req = request.Request(self.base_url + "/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with request.urlopen(req, timeout=30) as response:
                data: Dict[str, Any] = json.loads(response.read().decode("utf-8"))
            return str(data["choices"][0]["message"]["content"]).strip() or fallback_text
        except Exception:
            return fallback_text
