import base64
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
                "usageMetadata": {
                    "promptTokenCount": 120,
                    "candidatesTokenCount": 45,
                    "thoughtsTokenCount": 8,
                    "cachedContentTokenCount": 20,
                    "totalTokenCount": 173,
                },
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": """{
                                        "subscores": {
                                            "meaning": 27,
                                            "grammar": 21,
                                            "vocabulary": 10,
                                            "naturalness": 12,
                                            "coherence": 8,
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
                                            "replacement": "the key",
                                            "code": "grammar.article"
                                        }]
                                    }"""
                                }
                            ]
                        }
                    }
                ]
            },
        )

    provider = build_provider(httpx.MockTransport(handler))
    result = await provider.evaluate(
        "system prompt",
        "user prompt",
    )

    assert result.subscores.total == 83
    assert result.improvements[0].replacement == "the key"
    assert provider.consume_usage() == {
        "input_tokens": 120,
        "output_tokens": 45,
        "thinking_tokens": 8,
        "cached_tokens": 20,
        "total_tokens": 173,
    }
    assert provider.consume_usage() == {}


async def test_gemini_provider_hides_upstream_error() -> None:
    transport = httpx.MockTransport(
        lambda _request: httpx.Response(429, json={"error": {"message": "quota exceeded"}})
    )

    with pytest.raises(ProviderError, match="Gemini returned an invalid evaluation"):
        await build_provider(transport).evaluate("system prompt", "user prompt")


async def test_gemini_provider_requests_wav_speech() -> None:
    wav_data = base64.b64encode(b"RIFF" + (b"\x00" * 60)).decode()

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["generationConfig"]["responseModalities"] == ["AUDIO"]
        assert payload["generationConfig"]["speechConfig"]["voiceConfig"] == {"voice": "Kore"}
        assert payload["contents"][0]["parts"][0]["text"] == "Hi, I am Anna."
        assert (
            "0.75 times normal conversational speed"
            in (payload["contents"][0]["parts"][0]["speech_metadata"]["style"])
        )
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "inlineData": {
                                        "data": wav_data,
                                        "mimeType": "audio/wav",
                                    }
                                }
                            ]
                        }
                    }
                ]
            },
        )

    provider = build_provider(httpx.MockTransport(handler))
    audio_base64, mime_type = await provider.synthesize_speech(
        "Hi, I am Anna.",
        "en-US",
        0.75,
    )

    assert audio_base64 == wav_data
    assert mime_type == "audio/wav"


async def test_gemini_provider_sends_inline_audio_for_transcription() -> None:
    audio_base64 = base64.b64encode(b"RIFF" + (b"\x00" * 60)).decode()

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        audio_part = payload["contents"][0]["parts"][1]["inlineData"]
        assert audio_part == {"mimeType": "audio/wav", "data": audio_base64}
        assert payload["generationConfig"]["responseFormat"]["text"]["schema"] == {
            "type": "object",
            "properties": {"transcript": {"type": "string"}},
            "required": ["transcript"],
        }
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": '{"transcript":"Hello world."}'}]}}
                ]
            },
        )

    result = await build_provider(httpx.MockTransport(handler)).transcribe_audio(
        audio_base64,
        "audio/wav",
        "transcribe faithfully",
        "transcribe this recording",
    )

    assert result.transcript == "Hello world."
