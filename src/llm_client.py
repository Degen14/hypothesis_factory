# -*- coding: utf-8 -*-
"""
Адаптеры LLM. Единый интерфейс: client.complete(system, user) -> str.

Варианты:
  * OpenAICompatClient — vLLM / Ollama / LM Studio на ВМ (локально, конфиденциально).
      vLLM на T4:  vllm serve Qwen/Qwen2.5-14B-Instruct-AWQ --max-model-len 16384
      Ollama:      ollama run qwen2.5:14b
  * AnthropicClient — облачный API (если организаторы не против облака).
  * MockLLM — офлайн-смоук-тест пайплайна без модели.
"""
from __future__ import annotations

import json
import os
import urllib.request


class OpenAICompatClient:
    def __init__(self, base_url: str = "http://localhost:8000/v1",
                 model: str = "Qwen/Qwen2.5-14B-Instruct-AWQ",
                 api_key: str = "EMPTY", temperature: float = 0.4,
                 max_tokens: int = 4000, timeout: int = 300):
        self.base_url = base_url.rstrip("/")
        self.model, self.api_key = model, api_key
        self.temperature, self.max_tokens, self.timeout = temperature, max_tokens, timeout

    def complete(self, system: str, user: str) -> str:
        body = json.dumps({
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
        }).encode()
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=body,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            data = json.loads(r.read())
        return data["choices"][0]["message"]["content"]


class AnthropicClient:
    def __init__(self, model: str = "claude-sonnet-4-6",
                 api_key: str | None = None, max_tokens: int = 4000):
        self.model = model
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.max_tokens = max_tokens

    def complete(self, system: str, user: str) -> str:
        body = json.dumps({
            "model": self.model, "max_tokens": self.max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }).encode()
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages", data=body,
            headers={"Content-Type": "application/json",
                     "x-api-key": self.api_key,
                     "anthropic-version": "2023-06-01"})
        with urllib.request.urlopen(req, timeout=300) as r:
            data = json.loads(r.read())
        return "".join(b.get("text", "") for b in data.get("content", []))


class MockLLM:
    """Возвращает синтетические гипотезы по факт-базе — для теста механики
    пайплайна (парсинг, новизна, ранжирование, экспорт) без модели."""

    def complete(self, system: str, user: str) -> str:
        # вытащить каналы из факт-базы в промпте, слепить по 1 гипотезе на канал
        hyps = []
        for i, line in enumerate(user.splitlines()):
            if line.strip().startswith("КАНАЛ "):
                hyps.append({
                    "hypothesis": f"[MOCK] Мероприятие для канала {i}",
                    "target_channel": line.strip()[:80],
                    "mechanism": "мок-механизм",
                    "justification": "мок-обоснование",
                    "evidence_ids": [],
                    "novelty": 3, "feasibility": 4, "impact": 3, "risk": 2,
                    "expected_effect_t": 100.0,
                    "verification_plan": "лабораторный тест",
                    "success_criteria": "прирост извлечения ≥ 0.5%",
                })
        return json.dumps({"hypotheses": hyps[:6]}, ensure_ascii=False)
