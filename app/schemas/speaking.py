from typing import Literal
from uuid import UUID

from pydantic import Field

from app.schemas.common import StrictModel

SpeakingActivityType = Literal["read_aloud", "short_answer", "role_play"]
SpeakingFeedbackCategory = Literal["content", "grammar", "vocabulary"]
AudioMimeType = Literal[
    "audio/webm",
    "audio/ogg",
    "audio/mp4",
    "audio/wav",
    "audio/x-wav",
    "audio/mpeg",
]


class SpeakingTranscriptionRequest(StrictModel):
    request_id: UUID
    audio_base64: str = Field(min_length=16, max_length=8_000_000)
    mime_type: AudioMimeType
    language: Literal["en-US"] = "en-US"
    duration_seconds: float = Field(ge=0.1, le=120)


class ProviderTranscription(StrictModel):
    transcript: str = Field(min_length=1, max_length=5_000)


class SpeakingTranscriptionData(StrictModel):
    transcript: str = Field(min_length=1, max_length=5_000)


class SpeakingEvaluationRequest(StrictModel):
    request_id: UUID
    activity_type: SpeakingActivityType
    level: Literal["A1", "A2", "B1", "B2", "C1"]
    prompt: str = Field(min_length=1, max_length=2_000)
    reference_text: str = Field(default="", max_length=2_000)
    transcript: str = Field(min_length=1, max_length=5_000)
    duration_seconds: float = Field(ge=0.1, le=300)
    target_seconds: int = Field(ge=10, le=180)
    locale: Literal["vi-VN", "en-US"] = "vi-VN"


class SpeakingScores(StrictModel):
    content: int = Field(ge=0, le=40)
    grammar: int = Field(ge=0, le=25)
    vocabulary: int = Field(ge=0, le=20)


class SpeakingFeedback(StrictModel):
    category: SpeakingFeedbackCategory
    message: str = Field(min_length=1, max_length=400)


class ProviderSpeakingEvaluation(StrictModel):
    scores: SpeakingScores
    strengths: list[SpeakingFeedback] = Field(max_length=3)
    improvements: list[SpeakingFeedback] = Field(max_length=4)


class FluencyProxy(StrictModel):
    score: int = Field(ge=0, le=15)
    words_per_minute: int = Field(ge=0, le=1_000)
    word_count: int = Field(ge=0)
    filler_count: int = Field(ge=0)
    duration_seconds: float = Field(gt=0, le=300)


class SpeakingEvaluationData(StrictModel):
    score: int = Field(ge=0, le=100)
    scores: SpeakingScores
    fluency_proxy: FluencyProxy
    strengths: list[SpeakingFeedback]
    improvements: list[SpeakingFeedback]
