from time import monotonic

from app.providers.base import EvaluationProvider
from app.schemas.common import ApiMetadata
from app.schemas.speech import SpeechSynthesisData, SpeechSynthesisRequest


class SpeechSynthesizer:
    def __init__(self, provider: EvaluationProvider) -> None:
        self.provider = provider

    async def synthesize(
        self,
        payload: SpeechSynthesisRequest,
    ) -> tuple[SpeechSynthesisData, ApiMetadata]:
        started_at = monotonic()
        audio_base64, mime_type = await self.provider.synthesize_speech(
            payload.transcript,
            payload.language,
            payload.speech_rate,
        )
        data = SpeechSynthesisData(
            audio_base64=audio_base64,
            mime_type=mime_type,
            voice=getattr(self.provider, "voice", "default"),
        )
        metadata = ApiMetadata(
            request_id=payload.request_id,
            provider=self.provider.name,
            model=self.provider.model,
            prompt_version="listening-tts-v1",
            latency_ms=round((monotonic() - started_at) * 1_000),
            **self.provider.consume_usage(),
        )
        return data, metadata
