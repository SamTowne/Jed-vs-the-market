"""Unified LLM client supporting local Ollama and cloud lab models (OpenAI/OpenRouter/Anthropic)."""

from __future__ import annotations

import json
import os
import re
import urllib.request


def call_llm(prompt: str, llm_cfg: dict, timeout: int = 180) -> str:
    """Send a prompt to the configured LLM provider and return the text response."""
    provider = llm_cfg.get("provider", "ollama").lower()
    model = llm_cfg.get("model", "qwen3:8b")
    base_url = llm_cfg.get("base_url", "http://localhost:11434").rstrip("/")
    api_key_env = llm_cfg.get("api_key_env", "")
    api_key = os.environ.get(api_key_env, "") if api_key_env else ""

    if provider == "ollama":
        endpoint = f"{base_url}/api/generate"
        payload = json.dumps({
            "model": model,
            "prompt": f"/no_think\n{prompt}",
            "stream": False,
            "options": {"num_ctx": llm_cfg.get("num_ctx", 16384)},
        }).encode("utf-8")
        req = urllib.request.Request(endpoint, data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8")).get("response", "").strip()

    if provider == "anthropic":
        endpoint = f"{base_url or 'https://api.anthropic.com'}/v1/messages"
        payload = json.dumps({
            "model": model,
            "max_tokens": 1500,
            "messages": [{"role": "user", "content": prompt}],
        }).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return "".join(b.get("text", "") for b in data.get("content", [])).strip()

    endpoint = f"{base_url or 'https://api.openai.com/v1'}/chat/completions"
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
    }).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"].strip()


def extract_json(text: str) -> dict:
    """Extract the first JSON object from an LLM response."""
    cleaned = re.sub(r"```(?:json)?", "", text).replace("```", "").strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"No JSON object found in LLM output: {text[:200]}")
    return json.loads(cleaned[start : end + 1])
