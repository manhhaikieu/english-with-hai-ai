from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.main import create_app
from app.providers.base import EvaluationProvider
from app.schemas.speaking import ProviderSpeakingEvaluation, ProviderTranscription
from app.schemas.writing import ProviderEvaluation
from app.services.speaking_service import SpeakingService


class SpeakingProvider(EvaluationProvider):
    name = "fake-speaking"
    model = "fake-speaking-v1"

    async def evaluate(self, system_prompt: str, user_prompt: str) -> ProviderEvaluation:
        raise AssertionError("Writing evaluation is not used by these tests.")

    async def transcribe_audio(
        self,
        audio_base64: str,
        mime_type: str,
        system_prompt: str,
        user_prompt: str,
    ) -> ProviderTranscription:
        assert mime_type == "audio/webm"
        assert "faithfully" in system_prompt
        return ProviderTranscription(transcript="I live in Hanoi and I enjoy reading books.")

    async def evaluate_speaking(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> ProviderSpeakingEvaluation:
        assert "phonemes" in system_prompt
        assert "I live in Hanoi" in user_prompt
        return ProviderSpeakingEvaluation.model_validate(
            {
                "scores": {"content": 36, "grammar": 22, "vocabulary": 16},
                "strengths": [
                    {"category": "content", "message": "Bạn trả lời đúng trọng tâm."}
                ],
                "improvements": [
                    {"category": "vocabulary", "message": "Hãy thêm một chi tiết cụ thể."}
                ],
            }
        )


def build_app() -> FastAPI:
    settings = Settings(
        environment="test",
        internal_api_key="test-internal-key",
        gemini_api_key="test-gemini-key",
        gemini_model="test-model",
    )
    return create_app(
        settings=settings,
        speaking_service=SpeakingService(SpeakingProvider()),
    )


async def test_transcription_requires_internal_authentication() -> None:
    async with AsyncClient(
        transport=ASGITransport(app=build_app()), base_url="http://test"
    ) as client:
        response = await client.post(
            "/api/v1/speaking/transcribe",
            json={
                "request_id": "93d4cb7f-f43d-4a54-bec8-c8d8c65f2341",
                "audio_base64": "UklGRmZha2UtYXVkaW8=",
                "mime_type": "audio/webm",
                "duration_seconds": 12,
            },
        )
    assert response.status_code == 401


async def test_transcription_returns_schema_validated_transcript() -> None:
    async with AsyncClient(
        transport=ASGITransport(app=build_app()), base_url="http://test"
    ) as client:
        response = await client.post(
            "/api/v1/speaking/transcribe",
            headers={"Authorization": "Bearer test-internal-key"},
            json={
                "request_id": "93d4cb7f-f43d-4a54-bec8-c8d8c65f2341",
                "audio_base64": "UklGRmZha2UtYXVkaW8=",
                "mime_type": "audio/webm",
                "duration_seconds": 12,
            },
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["data"]["transcript"].startswith("I live in Hanoi")
    assert payload["metadata"]["prompt_version"] == "speaking-transcription-v1"


async def test_transcription_rejects_unsupported_mime_type() -> None:
    async with AsyncClient(
        transport=ASGITransport(app=build_app()), base_url="http://test"
    ) as client:
        response = await client.post(
            "/api/v1/speaking/transcribe",
            headers={"Authorization": "Bearer test-internal-key"},
            json={
                "request_id": "93d4cb7f-f43d-4a54-bec8-c8d8c65f2341",
                "audio_base64": "UklGRmZha2UtYXVkaW8=",
                "mime_type": "application/octet-stream",
                "duration_seconds": 12,
            },
        )
    assert response.status_code == 422


async def test_evaluation_combines_ai_rubric_with_deterministic_fluency_proxy() -> None:
    async with AsyncClient(
        transport=ASGITransport(app=build_app()), base_url="http://test"
    ) as client:
        response = await client.post(
            "/api/v1/speaking/evaluate",
            headers={"Authorization": "Bearer test-internal-key"},
            json={
                "request_id": "93d4cb7f-f43d-4a54-bec8-c8d8c65f2341",
                "activity_type": "short_answer",
                "level": "A1",
                "prompt": "Where do you live and what do you enjoy?",
                "transcript": "I live in Hanoi and I enjoy reading books.",
                "duration_seconds": 8,
                "target_seconds": 30,
                "locale": "vi-VN",
            },
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["data"]["score"] == (
        36 + 22 + 16 + payload["data"]["fluency_proxy"]["score"]
    )
    assert payload["data"]["fluency_proxy"]["words_per_minute"] > 0
    assert payload["metadata"]["prompt_version"] == "speaking-evaluation-v1"
