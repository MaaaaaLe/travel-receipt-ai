"""Receipt extraction with a vision-language model.

Two backends are supported, chosen by the LLM_PROVIDER environment variable:

* ``anthropic`` - the Anthropic Messages API.
* ``openai``    - any OpenAI-compatible chat completions endpoint. This covers the
  OpenAI API, Azure OpenAI, and self-hosted open-weight VLMs served by vLLM,
  Ollama or LiteLLM inside a closed network (set LLM_BASE_URL).

The extractor asks for JSON only, validates it against ``Receipt``, and if the
output does not parse it retries once, showing the model its own error.
"""

from __future__ import annotations

import base64
import json
import os
import re
from dataclasses import dataclass
from typing import Protocol

import httpx
from pydantic import ValidationError

from .schema import Receipt

PROMPT = """This image is a receipt. Extract the fields below and return ONLY a JSON object.
No code fences, no explanation.

{
  "merchant": "brand at the top of the receipt; if a branch is printed use 'Brand - Branch'",
  "amount": total amount paid as a number (no currency symbol, no thousands separator),
  "currency": "ISO 4217 code. Infer from symbol AND address: '$' with an Australian address is AUD, '₩' is KRW",
  "date": "YYYY-MM-DD. Australian and European receipts print DD/MM/YYYY: convert, e.g. 23/03/2026 -> 2026-03-23",
  "category": "meal | transport | lodging | entertainment | supplies | other",
  "has_alcohol": true if any line item is beer, wine, spirits or similar,
  "confidence": "high | medium | low - how sure you are of amount and date",
  "notes": "one short line an expense reviewer would find useful, or empty string"
}

Category rules:
- meal: restaurant or cafe without alcohol
- entertainment: restaurant or bar where alcohol was ordered
- transport: taxi, rideshare, train, flight, fuel, parking, tolls
- lodging: hotel or other accommodation
- supplies: office supplies or stationery
- other: groceries, convenience store, laundry, anything else

Return JSON only."""

RETRY_PROMPT = (
    "Your previous answer could not be used: {error}. "
    "Return ONLY the JSON object described above, nothing else."
)


class ExtractionError(RuntimeError):
    pass


class VisionClient(Protocol):
    def complete(self, image_b64: str, media_type: str, messages: list[dict]) -> str:
        """Send the image plus a list of text turns; return the model's text."""


def parse_json_object(text: str) -> dict:
    """Pull a JSON object out of a model reply, tolerating code fences and chatter."""
    if not text or not text.strip():
        raise ValueError("empty response")
    s = text.strip()
    s = re.sub(r"^```(?:json|javascript|js)?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", text)
        if not match:
            raise ValueError("no JSON object found")
        obj = json.loads(match.group(0))
    if not isinstance(obj, dict):
        raise ValueError("JSON is not an object")
    return obj


def detect_media_type(data: bytes) -> str:
    if data.startswith(b"\x89PNG"):
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:3] == b"GIF":
        return "image/gif"
    return "image/jpeg"


@dataclass
class Extractor:
    client: VisionClient
    max_retries: int = 1

    def extract(self, image: bytes) -> Receipt:
        image_b64 = base64.b64encode(image).decode()
        media_type = detect_media_type(image)
        turns = [{"role": "user", "text": PROMPT}]
        last_error = ""
        for _attempt in range(self.max_retries + 1):
            reply = self.client.complete(image_b64, media_type, turns)
            try:
                return Receipt.model_validate(parse_json_object(reply))
            except (ValueError, ValidationError) as exc:
                last_error = str(exc).splitlines()[0]
                turns = turns + [
                    {"role": "assistant", "text": reply},
                    {"role": "user", "text": RETRY_PROMPT.format(error=last_error)},
                ]
        raise ExtractionError(f"model output was not valid JSON: {last_error}")


# --------------------------------------------------------------------------- clients


def _require(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise ExtractionError(f"environment variable {name} is not set")
    return value


class AnthropicClient:
    def __init__(self, api_key: str, model: str, base_url: str = "https://api.anthropic.com", timeout: float = 60):
        self.model = model
        self.http = httpx.Client(
            base_url=base_url,
            timeout=timeout,
            headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"},
        )

    def complete(self, image_b64: str, media_type: str, messages: list[dict]) -> str:
        payload_messages = []
        for i, turn in enumerate(messages):
            content: list[dict] = [{"type": "text", "text": turn["text"]}]
            if i == 0:
                content.insert(0, {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": image_b64}})
            payload_messages.append({"role": turn["role"], "content": content})
        resp = self.http.post("/v1/messages", json={"model": self.model, "max_tokens": 1024, "messages": payload_messages})
        resp.raise_for_status()
        blocks = resp.json().get("content", [])
        return "".join(b.get("text", "") for b in blocks if b.get("type") == "text")


class OpenAICompatibleClient:
    """Works with OpenAI, Azure OpenAI (via a compatible gateway), vLLM, Ollama and LiteLLM."""

    def __init__(self, api_key: str, model: str, base_url: str = "https://api.openai.com/v1", timeout: float = 60):
        self.model = model
        self.http = httpx.Client(base_url=base_url, timeout=timeout, headers={"Authorization": f"Bearer {api_key}"})

    def complete(self, image_b64: str, media_type: str, messages: list[dict]) -> str:
        payload_messages = []
        for i, turn in enumerate(messages):
            if i == 0:
                content = [
                    {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{image_b64}"}},
                    {"type": "text", "text": turn["text"]},
                ]
            else:
                content = turn["text"]
            payload_messages.append({"role": turn["role"], "content": content})
        resp = self.http.post(
            "/chat/completions",
            json={"model": self.model, "max_tokens": 1024, "temperature": 0, "messages": payload_messages},
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"] or ""


def client_from_env() -> VisionClient:
    provider = os.environ.get("LLM_PROVIDER", "anthropic").lower()
    model = _require("LLM_MODEL")
    if provider == "anthropic":
        return AnthropicClient(
            api_key=_require("LLM_API_KEY"),
            model=model,
            base_url=os.environ.get("LLM_BASE_URL", "https://api.anthropic.com"),
        )
    if provider == "openai":
        return OpenAICompatibleClient(
            # Self-hosted servers usually ignore the key, so a placeholder is fine there.
            api_key=os.environ.get("LLM_API_KEY", "not-needed"),
            model=model,
            base_url=os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1"),
        )
    raise ExtractionError(f"unknown LLM_PROVIDER '{provider}' (use 'anthropic' or 'openai')")
