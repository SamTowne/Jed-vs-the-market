import json
from unittest.mock import MagicMock, patch

import pytest

from src.llm import call_llm, extract_json


def test_extract_json_handles_markdown_fences():
    raw = "Here is the result:\n```json\n{\"a\": 1, \"b\": \"ok\"}\n```"
    assert extract_json(raw) == {"a": 1, "b": "ok"}


def test_extract_json_raises_when_missing():
    with pytest.raises(ValueError):
        extract_json("no braces here")


@pytest.mark.parametrize(
    "provider,payload",
    [
        ("ollama", {"response": "ollama ok"}),
        ("anthropic", {"content": [{"text": "claude ok"}]}),
        ("openai", {"choices": [{"message": {"content": "gpt ok"}}]}),
    ],
)
def test_call_llm_providers(provider, payload):
    mock_resp = MagicMock()
    mock_resp.read.return_value = json.dumps(payload).encode("utf-8")
    mock_resp.__enter__.return_value = mock_resp
    with patch("urllib.request.urlopen", return_value=mock_resp) as m:
        out = call_llm("hello", {"provider": provider, "model": "test-model", "base_url": "http://localhost:11434"})
    assert out in {"ollama ok", "claude ok", "gpt ok"}
    assert m.called
