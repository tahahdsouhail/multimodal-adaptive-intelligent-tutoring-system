"""
LLM interfaces and fallbacks for Thronglet 6.1.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Optional
from urllib.parse import urlparse

log = logging.getLogger(__name__)


class LLM:
    def generate(self, prompt: str, **kwargs) -> str:
        raise NotImplementedError

    def healthcheck(self) -> None:
        return None


class NullLLM(LLM):
    def generate(self, prompt: str, **kwargs) -> str:
        return ""

    def healthcheck(self) -> None:
        raise RuntimeError("NullLLM is not a usable backend.")


class DeterministicFallbackLLM(LLM):
    def __init__(self, intent=None, kg=None):
        self.intent = intent
        self.kg = kg

    def _render_grounded_packet(self, packet: dict) -> str:
        concept = str(packet.get("concept_title") or "this concept").strip() or "this concept"
        definition = str(packet.get("canonical_definition") or "").strip()
        key_points = [str(x).strip() for x in list(packet.get("key_points") or []) if str(x).strip()]
        equations = [str(x).strip() for x in list(packet.get("equations") or []) if str(x).strip()]
        examples = [str(x).strip() for x in list(packet.get("examples") or []) if str(x).strip()]
        evidence = [str(x).strip() for x in list(packet.get("evidence_snippets") or []) if str(x).strip()]
        assessment_prompt = str(packet.get("assessment_prompt") or "").strip()

        lines = []
        if definition:
            lines.append(f"{concept}: {definition}")
        elif key_points:
            lines.append(f"{concept}: {key_points[0]}")
        else:
            lines.append(f"Here is the core idea of {concept}.")

        for kp in key_points[:2]:
            if kp not in lines[-1]:
                lines.append(f"- {kp}")

        if equations:
            eq = equations[0]
            lines.append(f"Key equation: {eq}")
            lines.append(f"ASCII: {eq}")

        if examples:
            lines.append(f"Example: {examples[0]}")
        elif evidence:
            lines.append(f"Grounding: {evidence[0][:220]}")

        if not assessment_prompt:
            lines.append(f"Quick check: in one sentence, what is the core idea of {concept}?")
        return "\n".join(lines).strip()

    def generate(self, prompt: str, **kwargs) -> str:
        try:
            m = re.search(
                r"GROUNDED_PACKET_JSON_BEGIN\s*(\{.*?\})\s*GROUNDED_PACKET_JSON_END",
                str(prompt or ""),
                flags=re.S,
            )
            if m:
                packet = json.loads(m.group(1))
                if isinstance(packet, dict):
                    rendered = self._render_grounded_packet(packet)
                    if rendered:
                        return rendered
        except Exception:
            pass
        if self.kg:
            snippets = [s.text for s in (getattr(self.kg, "evidence", []) or []) if getattr(s, "text", "")]  # type: ignore
            if snippets:
                cite = "\n".join([f"- \"{t[:200]}\"" for t in snippets[:2]])
                return "From your KG evidence:\n" + cite
            return "No direct evidence was found in the current KG. Use /web or load a richer KG."
        return "No direct evidence was found in the current KG. Use /web or load a richer KG."


class LocalHFLLM(LLM):
    """
    Stub for local transformers generation.
    """

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or "distilgpt2"
        try:
            import transformers  # type: ignore
        except Exception as exc:
            raise RuntimeError("transformers not installed; use fallback LLM") from exc
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
        self.model = transformers.AutoModelForCausalLM.from_pretrained(self.model_name, local_files_only=True)

    def generate(self, prompt: str, **kwargs) -> str:
        import torch

        inputs = self.tokenizer.encode(prompt, return_tensors="pt")
        try:
            max_new = int(kwargs.get("max_tokens", os.environ.get("THRONGLET_MAX_TOKENS", "1536")))
        except Exception:
            max_new = 1536
        if max_new < 64:
            max_new = 64
        with torch.no_grad():
            out = self.model.generate(inputs, max_new_tokens=max_new, do_sample=False)
        text = self.tokenizer.decode(out[0], skip_special_tokens=True)
        return text[len(prompt):].strip()

    def healthcheck(self) -> None:
        probe = str(self.generate("Reply with exactly OK.", max_tokens=16, temperature=0.0) or "").strip()
        if not probe:
            raise RuntimeError(f"LocalHFLLM model '{self.model_name}' returned an empty response.")


class OpenAICompatibleLLM(LLM):
    """
    Minimal wrapper for OpenAI-compatible HTTP endpoints.
    """

    def __init__(self, base_url: str, model: str, api_key: Optional[str] = None):
        cleaned = base_url.rstrip("/")
        if cleaned.endswith("/v1"):
            cleaned = cleaned[:-3]
        self.base_url = cleaned
        self.model = model
        self.api_key = str(api_key or os.getenv("THRONGLET_LLM_API_KEY", "")).strip()
        self.auth_header = str(os.getenv("THRONGLET_LLM_AUTH_HEADER", "Authorization") or "Authorization").strip()
        self.auth_scheme = str(os.getenv("THRONGLET_LLM_AUTH_SCHEME", "Bearer") or "Bearer").strip()
        chat_path_env = str(os.getenv("THRONGLET_LLM_CHAT_PATH", "") or "").strip()
        if chat_path_env:
            self.chat_path = chat_path_env if chat_path_env.startswith("/") else f"/{chat_path_env}"
        elif "/openai" in self.base_url.lower():
            # Gemini OpenAI-compatible bridge typically exposes /chat/completions under /v1beta/openai.
            self.chat_path = "/chat/completions"
        else:
            self.chat_path = "/v1/chat/completions"
        ollama_path_env = str(os.getenv("THRONGLET_LLM_OLLAMA_CHAT_PATH", "") or "").strip()
        if ollama_path_env:
            self.ollama_chat_path = ollama_path_env if ollama_path_env.startswith("/") else f"/{ollama_path_env}"
        else:
            self.ollama_chat_path = "/api/chat"
        self._last_error_detail = ""

    def _remember_last_error(self, detail: str) -> None:
        self._last_error_detail = str(detail or "").strip()

    def _clear_last_error(self) -> None:
        self._last_error_detail = ""

    def _request_headers(self) -> dict:
        headers = {"Content-Type": "application/json"}
        if not self.api_key:
            return headers
        header_name = self.auth_header or "Authorization"
        if header_name.lower() == "authorization":
            scheme = self.auth_scheme or "Bearer"
            headers[header_name] = f"{scheme} {self.api_key}".strip()
        else:
            headers[header_name] = self.api_key
        # Gemini-compatible gateways frequently accept x-goog-api-key as well.
        if "generativelanguage.googleapis.com" in self.base_url.lower():
            headers.setdefault("x-goog-api-key", self.api_key)
            headers.setdefault("Authorization", f"Bearer {self.api_key}")
        return headers

    def _looks_like_local_ollama(self) -> bool:
        try:
            parsed = urlparse(self.base_url)
        except Exception:
            return False
        host = str(parsed.hostname or "").strip().lower()
        port = parsed.port
        if "ollama" in str(parsed.netloc or "").lower():
            return True
        return host in {"localhost", "127.0.0.1", "::1"} and port == 11434

    @staticmethod
    def _coerce_timeout(raw_value, default_seconds: int) -> Optional[float]:
        try:
            timeout_s = float(raw_value)
        except Exception:
            timeout_s = float(default_seconds)
        if timeout_s <= 0:
            return None
        return max(1.0, timeout_s)

    @staticmethod
    def _extract_content(data) -> str:
        if isinstance(data, dict):
            choices = data.get("choices")
            if isinstance(choices, list) and choices:
                first = choices[0]
                if isinstance(first, dict):
                    msg = first.get("message")
                    if isinstance(msg, dict):
                        content = str(msg.get("content") or "").strip()
                        if content:
                            return content
                    content = str(first.get("text") or "").strip()
                    if content:
                        return content
            alt = str(data.get("response") or data.get("output_text") or "").strip()
            if alt:
                return alt
        return ""

    @staticmethod
    def _extract_ollama_content(data) -> str:
        if not isinstance(data, dict):
            return ""
        message = data.get("message")
        if isinstance(message, dict):
            content = str(message.get("content") or "").strip()
            if content:
                return content
        return str(data.get("response") or "").strip()

    @staticmethod
    def _blank_content_reason(data) -> str:
        if not isinstance(data, dict):
            return "empty response payload"
        err = data.get("error")
        if err:
            return f"backend error: {err}"
        choices = data.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                msg = first.get("message")
                if isinstance(msg, dict):
                    reasoning = str(msg.get("reasoning") or "").strip()
                    if reasoning:
                        return f"reasoning-only output: {reasoning[:140]}"
                finish_reason = str(first.get("finish_reason") or "").strip()
                if finish_reason:
                    return f"finish_reason={finish_reason}"
        done_reason = str(data.get("done_reason") or "").strip()
        if done_reason:
            return f"done_reason={done_reason}"
        return "model returned empty content"

    @staticmethod
    def _extract_error_message(data) -> str:
        if not isinstance(data, dict):
            return str(data or "").strip()
        err = data.get("error")
        if isinstance(err, dict):
            msg = str(err.get("message") or "").strip()
            code = str(err.get("code") or "").strip()
            status = str(err.get("status") or "").strip()
            parts = [x for x in [msg, f"code={code}" if code else "", f"status={status}" if status else ""] if x]
            if parts:
                return "; ".join(parts)
            return str(err).strip()
        if err is not None:
            return str(err).strip()
        if "message" in data:
            return str(data.get("message") or "").strip()
        return ""

    @classmethod
    def _response_error_detail(cls, resp) -> str:
        try:
            data = resp.json()
        except Exception:
            text = str(getattr(resp, "text", "") or "").strip()
            return text[:500]
        detail = cls._extract_error_message(data)
        if detail:
            return detail
        try:
            return json.dumps(data, ensure_ascii=False)[:500]
        except Exception:
            return str(data)[:500]

    def _candidate_chat_paths(self) -> list[str]:
        paths = []
        if self.chat_path:
            paths.append(self.chat_path)
        base_low = self.base_url.lower()
        if "generativelanguage.googleapis.com" in base_low or "/openai" in base_low:
            for p in ("/chat/completions", "/v1/chat/completions"):
                if p not in paths:
                    paths.append(p)
        else:
            for p in ("/v1/chat/completions", "/chat/completions"):
                if p not in paths:
                    paths.append(p)
        return paths

    def _generate_openai_compat(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float,
        timeout_value,
        response_format,
    ):
        import requests

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if response_format is not None:
            payload["response_format"] = response_format
            payload["format"] = "json"
        headers = self._request_headers()
        last_error = ""
        attempted_urls = []
        for chat_path in self._candidate_chat_paths():
            url = f"{self.base_url}{chat_path}"
            attempted_urls.append(url)
            try:
                resp = requests.post(
                    url,
                    json=payload,
                    headers=headers,
                    timeout=timeout_value,
                )
            except Exception as exc:
                last_error = str(exc)
                # Connection/transport failures are unlikely to be path-specific.
                break
            if resp.ok:
                self.chat_path = chat_path
                data = resp.json()
                return self._extract_content(data), data
            detail = self._response_error_detail(resp)
            last_error = f"HTTP {resp.status_code} from {url}: {detail}"
        tried = ", ".join(attempted_urls) if attempted_urls else f"{self.base_url}{self.chat_path}"
        if not last_error:
            last_error = "unknown request failure"
        raise RuntimeError(
            f"OpenAI-compatible chat request failed for model '{self.model}'. "
            f"Tried [{tried}]. {last_error}"
        )

    def _generate_ollama_native(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float,
        timeout_value,
        response_format,
    ):
        import requests

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "think": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        if response_format is not None:
            payload["format"] = "json"
        resp = requests.post(
            f"{self.base_url}{self.ollama_chat_path}",
            json=payload,
            headers=self._request_headers(),
            timeout=timeout_value,
        )
        resp.raise_for_status()
        data = resp.json()
        return self._extract_ollama_content(data), data

    def generate(self, prompt: str, **kwargs) -> str:
        import requests

        self._clear_last_error()
        timeout_value = self._coerce_timeout(os.environ.get("THRONGLET_LLM_TIMEOUT", "0"), 0)
        try:
            retry_count = max(0, int(os.environ.get("THRONGLET_LLM_TIMEOUT_RETRIES", "2")))
        except Exception:
            retry_count = 2
        try:
            retry_backoff_s = max(0.0, float(os.environ.get("THRONGLET_LLM_TIMEOUT_RETRY_BACKOFF_S", "1.5")))
        except Exception:
            retry_backoff_s = 1.5
        try:
            retry_token_scale = float(os.environ.get("THRONGLET_LLM_TIMEOUT_RETRY_TOKEN_SCALE", "0.8"))
        except Exception:
            retry_token_scale = 0.8
        retry_token_scale = min(1.0, max(0.25, retry_token_scale))
        try:
            max_tokens = int(kwargs.get("max_tokens", os.environ.get("THRONGLET_MAX_TOKENS", "1536")))
        except Exception:
            max_tokens = 1536
        if max_tokens < 64:
            max_tokens = 64
        response_format = None
        if kwargs.get("json_mode") or kwargs.get("response_format"):
            response_format = kwargs.get("response_format") or {"type": "json_object"}
        for attempt in range(retry_count + 1):
            attempt_max_tokens = max(64, int(max_tokens * (retry_token_scale ** attempt)))
            try:
                temperature = kwargs.get("temperature", 0.7)
                content, data = self._generate_openai_compat(
                    prompt,
                    max_tokens=attempt_max_tokens,
                    temperature=temperature,
                    timeout_value=timeout_value,
                    response_format=response_format,
                )
                if content:
                    return content
                if self._looks_like_local_ollama():
                    native_content, native_data = self._generate_ollama_native(
                        prompt,
                        max_tokens=attempt_max_tokens,
                        temperature=temperature,
                        timeout_value=timeout_value,
                        response_format=response_format,
                    )
                    if native_content:
                        return native_content
                    reason = self._blank_content_reason(native_data)
                    self._remember_last_error(
                        f"OpenAI-compatible and native Ollama paths returned blank content ({reason})."
                    )
                    log.warning(
                        "OpenAICompatibleLLM blank content for model=%s; native Ollama fallback also empty (%s)",
                        self.model,
                        reason,
                    )
                    return ""
                reason = self._blank_content_reason(data)
                self._remember_last_error(reason)
                log.warning(
                    "OpenAICompatibleLLM blank content for model=%s (%s)",
                    self.model,
                    reason,
                )
                return ""
            except requests.exceptions.Timeout as exc:
                if attempt < retry_count:
                    log.warning(
                        "OpenAICompatibleLLM timeout (attempt=%s/%s timeout_s=%s max_tokens=%s): %s",
                        attempt + 1,
                        retry_count + 1,
                        timeout_value,
                        attempt_max_tokens,
                        exc,
                    )
                    if retry_backoff_s > 0.0:
                        time.sleep(retry_backoff_s * max(1.0, float(attempt + 1)))
                    continue
                self._remember_last_error(f"timeout after {retry_count + 1} attempts: {exc}")
                log.warning(
                    "OpenAICompatibleLLM failed after timeout retries (attempts=%s timeout_s=%s): %s",
                    retry_count + 1,
                    timeout_value,
                    exc,
                )
                return ""
            except Exception as exc:
                self._remember_last_error(str(exc))
                if self._looks_like_local_ollama():
                    try:
                        native_content, native_data = self._generate_ollama_native(
                            prompt,
                            max_tokens=attempt_max_tokens,
                            temperature=kwargs.get("temperature", 0.7),
                            timeout_value=timeout_value,
                            response_format=response_format,
                        )
                        if native_content:
                            return native_content
                        reason = self._blank_content_reason(native_data)
                        self._remember_last_error(
                            f"OpenAI-compatible request failed: {exc}; native Ollama fallback blank ({reason})."
                        )
                        log.warning(
                            "OpenAICompatibleLLM failed (%s); native Ollama fallback empty (%s)",
                            exc,
                            reason,
                        )
                    except Exception as native_exc:
                        self._remember_last_error(
                            f"OpenAI-compatible request failed: {exc}; native Ollama fallback error: {native_exc}"
                        )
                        log.warning(
                            "OpenAICompatibleLLM failed (%s); native Ollama fallback error: %s",
                            exc,
                            native_exc,
                        )
                else:
                    log.warning("OpenAICompatibleLLM failed (timeout_s=%s): %s", timeout_value, exc)
                return ""
        return ""

    def healthcheck(self) -> None:
        self._clear_last_error()
        if self._looks_like_local_ollama():
            timeout_value = self._coerce_timeout(os.environ.get("THRONGLET_LLM_TIMEOUT", "120"), 120)
            try:
                content, _data = self._generate_ollama_native(
                    "Reply with exactly OK.",
                    max_tokens=32,
                    temperature=0.0,
                    timeout_value=timeout_value,
                    response_format=None,
                )
                if str(content or "").strip():
                    return
            except Exception as exc:
                log.warning("Ollama native healthcheck failed: %s", exc)
        probe = str(self.generate("Reply with exactly OK.", max_tokens=32, temperature=0.0) or "").strip()
        if not probe:
            detail = str(self._last_error_detail or "").strip()
            if detail:
                detail = f" Details: {detail}"
            else:
                detail = " The backend responded without usable content."
            raise RuntimeError(
                f"LLM healthcheck failed for model '{self.model}' at '{self.base_url}'. "
                f"{detail}"
            )


def make_llm_from_env(intent=None, kg=None) -> LLM:
    mode = (os.getenv("THRONGLET_LLM_MODE", "") or "").strip().lower() or "auto"
    model = os.getenv("THRONGLET_LLM_MODEL", "distilgpt2")
    base = (os.getenv("THRONGLET_LLM_BASE_URL", "") or "").strip()

    if mode == "null":
        return NullLLM()

    if mode in {"auto", "openai_compat"} and base:
        return OpenAICompatibleLLM(base_url=base, model=model)

    if mode in {"auto", "hf"}:
        try:
            return LocalHFLLM(model_name=model)
        except Exception as exc:
            if mode == "hf":
                log.warning("LocalHFLLM unavailable, using NullLLM: %s", exc)
            else:
                log.info("LocalHFLLM unavailable in auto mode: %s", exc)

    if mode == "fallback":
        return DeterministicFallbackLLM(intent=intent, kg=kg)

    if mode == "openai_compat" and not base:
        log.warning("THRONGLET_LLM_MODE=openai_compat but THRONGLET_LLM_BASE_URL is empty; using NullLLM")
    elif mode not in {"auto", "openai_compat", "hf", "null", "fallback"}:
        log.warning("Unknown THRONGLET_LLM_MODE=%s; using NullLLM", mode)
    return NullLLM()


def verify_llm_backend(llm: LLM) -> None:
    if llm is None:
        raise RuntimeError("No LLM backend object was created.")
    llm.healthcheck()
