"""LLM-клиент с fallback на rule-based."""
import os
import json
from typing import Any

try:
    import openai
    _HAS_OPENAI = True
except ImportError:
    _HAS_OPENAI = False

class LLMClient:
    """Обёртка над OpenAI-совместимым API.
    Если ключа нет — работает в offline-режиме (эхо)."""

    def __init__(self, model: str | None = None, api_key: str | None = None,
                 base_url: str | None = None):
        self.model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL")
        self.online = bool(self.api_key and _HAS_OPENAI)
        if self.online:
            self.client = openai.OpenAI(
                api_key=self.api_key,
                base_url=self.base_url or None,
            )

    def chat(self, system: str, user: str, temperature: float = 0.2) -> str:
        if not self.online:
            return self._offline(system, user)
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=temperature,
            )
            return resp.choices[0].message.content or ""
        except Exception as e:
            return f"[LLM error: {e}] " + self._offline(system, user)

    def _offline(self, system: str, user: str) -> str:
        return f"[offline] system={system[:40]}... user={user[:60]}..."

    def json_chat(self, system: str, user: str) -> dict[str, Any]:
        raw = self.chat(system, user + "\nОтветь строго JSON.")
        try:
            start = raw.find("{")
            end = raw.rfind("}") + 1
            return json.loads(raw[start:end])
        except Exception:
            return {"raw": raw}
