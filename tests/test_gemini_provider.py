import json

import httpx
import pytest

from app.providers.base import ProviderError
from app.providers.gemini_provider import GeminiProvider


def build_provider(handler: httpx.MockTransport) -> GeminiProvider:
    return GeminiProvider(
        api_key="secret-gemini-key",
        model="gemini-test-model",
        timeout_seconds=1,
        max_output_tokens=900,
        transport=handler,
    )


async def test_gemini_provider_requests_structured_json() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/models/gemini-test-model:generateContent")
        assert request.headers["x-goog-api-key"] == "secret-gemini-key"

        payload = json.loads(request.content)
        assert payload["system_instruction"]["parts"][0]["text"] == "system prompt"
        assert payload["contents"][0]["parts"][0]["text"] == "user prompt"
        response_format = payload["generationConfig"]["responseFormat"]["text"]
        assert response_format["mimeType"] == "APPLICATION_JSON"
        assert response_format["schema"]["type"] == "object"

        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": """{
                                        "subscores": {
                                            "meaning": 31,
                                            "grammar": 24,
                                            "naturalness": 15,
                                            "vocabulary": 8,
                                            "mechanics": 5
                                        },
                                        "strengths": [{
                                            "category": "meaning",
                                            "message": "Bạn đã truyền đạt đúng ý chính."
                                        }],
                                        "improvements": [{
                                            "category": "grammar",
                                            "message": "Thêm mạo từ trước danh từ.",
                                            "span": "key",
                                            "replacement": "the key"
                                        }]
                                    }"""
                                }
                            ]
                        }
                    }
                ]
            },
        )

    result = await build_provider(httpx.MockTransport(handler)).evaluate(
        "system prompt",
        "user prompt",
    )

    assert result.subscores.total == 83
    assert result.improvements[0].replacement == "the key"


async def test_gemini_provider_hides_upstream_error() -> None:
    transport = httpx.MockTransport(
        lambda _request: httpx.Response(429, json={"error": {"message": "quota exceeded"}})
    )

    with pytest.raises(ProviderError, match="Gemini returned an invalid evaluation"):
        await build_provider(transport).evaluate("system prompt", "user prompt")
