import base64

from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.main import create_app
from app.providers.base import EvaluationProvider
from app.schemas.writing import ProviderEvaluation
from app.services.speech_synthesizer import SpeechSynthesizer


class SpeechProvider(EvaluationProvider):
    name = "fake"
    model = "fake-tts-model"
    voice = "Kore"

    async def evaluate(self, system_prompt: str, user_prompt: str) -> ProviderEvaluation:
        raise AssertionError("Writing evaluation should not be called.")

    async def synthesize_speech(
        self,
        transcript: str,
        language: str,
        speech_rate: float,
    ) -> tuple[str, str]:
        assert transcript == "Hi, I am Anna."
        assert language == "en-US"
        assert speech_rate == 0.75
        return base64.b64encode(b"RIFF" + (b"\x00" * 60)).decode(), "audio/wav"


async def test_synthesize_speech_returns_audio_envelope() -> None:
    settings = Settings(
        environment="test",
        internal_api_key="test-internal-key",
        gemini_api_key="test-gemini-key",
        gemini_model="test-model",
        gemini_tts_model="test-tts-model",
    )
    application = create_app(
        settings=settings,
        speech_synthesizer=SpeechSynthesizer(SpeechProvider()),
    )
    transport = ASGITransport(app=application)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/listening/speech",
            headers={"Authorization": "Bearer test-internal-key"},
            json={
                "request_id": "93d4cb7f-f43d-4a54-bec8-c8d8c65f2341",
                "transcript": "Hi, I am Anna.",
                "language": "en-US",
                "speech_rate": 0.75,
            },
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["success"] is True
    assert payload["data"]["mime_type"] == "audio/wav"
    assert payload["data"]["voice"] == "Kore"
    assert base64.b64decode(payload["data"]["audio_base64"]).startswith(b"RIFF")
    assert payload["metadata"]["model"] == "fake-tts-model"
