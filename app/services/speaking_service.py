import re
from time import monotonic

from app.prompts.speaking_evaluation_v1 import (
    PROMPT_VERSION as EVALUATION_PROMPT_VERSION,
)
from app.prompts.speaking_evaluation_v1 import SYSTEM_PROMPT as EVALUATION_SYSTEM_PROMPT
from app.prompts.speaking_evaluation_v1 import build_user_prompt as build_evaluation_prompt
from app.prompts.speaking_transcription_v1 import (
    PROMPT_VERSION as TRANSCRIPTION_PROMPT_VERSION,
)
from app.prompts.speaking_transcription_v1 import SYSTEM_PROMPT as TRANSCRIPTION_SYSTEM_PROMPT
from app.prompts.speaking_transcription_v1 import build_user_prompt as build_transcription_prompt
from app.providers.base import EvaluationProvider, ProviderError
from app.schemas.common import ApiMetadata
from app.schemas.speaking import (
    FluencyProxy,
    ProviderSpeakingEvaluation,
    SpeakingEvaluationData,
    SpeakingEvaluationRequest,
    SpeakingTranscriptionData,
    SpeakingTranscriptionRequest,
)


class SpeakingService:
    WORD_PATTERN = re.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)*")
    FILLER_PATTERN = re.compile(r"\b(?:um+|uh+|erm+|you know)\b", re.IGNORECASE)
    TARGET_WPM = {"A1": 70, "A2": 85, "B1": 100, "B2": 115, "C1": 130}
    VIETNAMESE_CHARACTER_PATTERN = re.compile(
        r"[àáạảãăằắặẳẵâầấậẩẫèéẹẻẽêềếệểễ"
        r"ìíịỉĩòóọỏõôồốộổỗơờớợởỡ"
        r"ùúụủũưừứựửữỳýỵỷỹđ]",
        re.IGNORECASE,
    )

    def __init__(self, provider: EvaluationProvider) -> None:
        self.provider = provider

    async def transcribe(
        self, payload: SpeakingTranscriptionRequest
    ) -> tuple[SpeakingTranscriptionData, ApiMetadata]:
        started_at = monotonic()
        result = await self.provider.transcribe_audio(
            payload.audio_base64,
            payload.mime_type,
            TRANSCRIPTION_SYSTEM_PROMPT,
            build_transcription_prompt(payload.language, payload.duration_seconds),
        )
        return SpeakingTranscriptionData(transcript=result.transcript.strip()), ApiMetadata(
            request_id=payload.request_id,
            provider=self.provider.name,
            model=self.provider.model,
            prompt_version=TRANSCRIPTION_PROMPT_VERSION,
            latency_ms=round((monotonic() - started_at) * 1_000),
            **self.provider.consume_usage(),
        )

    async def evaluate(
        self, payload: SpeakingEvaluationRequest
    ) -> tuple[SpeakingEvaluationData, ApiMetadata]:
        started_at = monotonic()
        result = await self.provider.evaluate_speaking(
            EVALUATION_SYSTEM_PROMPT,
            build_evaluation_prompt(payload),
        )
        self._validate_feedback_locale(result, payload.locale)
        fluency = self._calculate_fluency(payload)
        score = min(
            100,
            result.scores.content
            + result.scores.grammar
            + result.scores.vocabulary
            + fluency.score,
        )
        return SpeakingEvaluationData(
            score=score,
            scores=result.scores,
            fluency_proxy=fluency,
            strengths=result.strengths,
            improvements=result.improvements,
        ), ApiMetadata(
            request_id=payload.request_id,
            provider=self.provider.name,
            model=self.provider.model,
            prompt_version=EVALUATION_PROMPT_VERSION,
            latency_ms=round((monotonic() - started_at) * 1_000),
            **self.provider.consume_usage(),
        )

    def _calculate_fluency(self, payload: SpeakingEvaluationRequest) -> FluencyProxy:
        words = self.WORD_PATTERN.findall(payload.transcript)
        duration = max(0.1, payload.duration_seconds)
        words_per_minute = min(1_000, round(len(words) * 60 / duration))
        target_wpm = self.TARGET_WPM[payload.level]
        pace_score = max(0.0, 10.0 - abs(words_per_minute - target_wpm) / target_wpm * 10.0)
        target_words = max(1.0, target_wpm * payload.target_seconds / 60)
        completion_score = min(5.0, len(words) / target_words * 5.0)
        filler_count = len(self.FILLER_PATTERN.findall(payload.transcript))
        fluency_score = round(max(0.0, pace_score + completion_score - min(3, filler_count)))
        return FluencyProxy(
            score=fluency_score,
            words_per_minute=words_per_minute,
            word_count=len(words),
            filler_count=filler_count,
            duration_seconds=payload.duration_seconds,
        )

    def _validate_feedback_locale(
        self, result: ProviderSpeakingEvaluation, locale: str
    ) -> None:
        if locale != "vi-VN":
            return
        messages = [item.message for item in [*result.strengths, *result.improvements]]
        if any(not self.VIETNAMESE_CHARACTER_PATTERN.search(message) for message in messages):
            raise ProviderError("The provider returned speaking feedback in the wrong locale.")
