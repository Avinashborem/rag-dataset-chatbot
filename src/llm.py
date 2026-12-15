"""Step 6 - LLM clients. Groq (cloud, open-weight models) and Ollama (fully local)."""
from __future__ import annotations

import json
from typing import Iterator, Protocol

import requests


class LLMError(RuntimeError):
    pass


class LLMClient(Protocol):
    name: str

    def chat(self, messages: list[dict], temperature: float = 0.0) -> str: ...

    def stream(self, messages: list[dict], temperature: float = 0.0) -> Iterator[str]: ...


class GroqClient:
    def __init__(self, api_key: str, model: str):
        if not api_key:
            raise LLMError("GROQ_API_KEY is missing. Add it to your .env file or paste it in the sidebar.")
        from groq import Groq

        self.client = Groq(api_key=api_key)
        self.model = model
        self.name = f"Groq · {model}"

    def _kwargs(self, temperature: float) -> dict:
        kw = {"model": self.model, "temperature": temperature, "max_completion_tokens": 1024}
        # GPT-OSS models are reasoning models; keep reasoning short for snappy answers.
        if "gpt-oss" in self.model:
            kw["reasoning_effort"] = "low"
        return kw

    def chat(self, messages, temperature=0.0) -> str:
        try:
            resp = self.client.chat.completions.create(messages=messages, **self._kwargs(temperature))
        except Exception as e:  # noqa: BLE001
            raise LLMError(f"Groq request failed: {e}") from e
        return (resp.choices[0].message.content or "").strip()

    def stream(self, messages, temperature=0.0) -> Iterator[str]:
        try:
            stream = self.client.chat.completions.create(messages=messages, stream=True, **self._kwargs(temperature))
            for chunk in stream:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    yield delta
        except Exception as e:  # noqa: BLE001
            raise LLMError(f"Groq request failed: {e}") from e


class OllamaClient:
    def __init__(self, host: str, model: str):
        self.host = host.rstrip("/")
        self.model = model
        self.name = f"Ollama · {model}"

    def _payload(self, messages, temperature, stream):
        return {"model": self.model, "messages": messages, "stream": stream, "options": {"temperature": temperature}}

    def chat(self, messages, temperature=0.0) -> str:
        try:
            r = requests.post(f"{self.host}/api/chat", json=self._payload(messages, temperature, False), timeout=180)
            r.raise_for_status()
            return r.json()["message"]["content"].strip()
        except Exception as e:  # noqa: BLE001
            raise LLMError(f"Ollama request failed ({e}). Is `ollama serve` running and the model pulled?") from e

    def stream(self, messages, temperature=0.0) -> Iterator[str]:
        try:
            with requests.post(
                f"{self.host}/api/chat", json=self._payload(messages, temperature, True), stream=True, timeout=180
            ) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if line:
                        part = json.loads(line).get("message", {}).get("content", "")
                        if part:
                            yield part
        except Exception as e:  # noqa: BLE001
            raise LLMError(f"Ollama request failed ({e}). Is `ollama serve` running and the model pulled?") from e


def get_llm(provider: str, model: str, api_key: str = "", ollama_host: str = "http://localhost:11434") -> LLMClient:
    provider = provider.lower()
    if provider == "groq":
        return GroqClient(api_key, model)
    if provider == "ollama":
        return OllamaClient(ollama_host, model)
    raise LLMError(f"Unknown provider: {provider}")
