from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

FeedbackCategory = Literal[
    "meaning", "grammar", "vocabulary", "naturalness", "coherence", "mechanics"
]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class WritingEvaluationRequest(StrictModel):
    request_id: UUID
    source_text: str = Field(min_length=1, max_length=2_000)
    reference_answer: str = Field(min_length=1, max_length=2_000)
    learner_answer: str = Field(min_length=1, max_length=2_000)
    focus_word: str | None = Field(default=None, max_length=100)
    level: str | None = Field(default=None, max_length=20)
    locale: Literal["vi-VN", "en-US"] = "vi-VN"
    activity_type: Literal["sentence_translation", "paragraph"] = "sentence_translation"
    prompt: str = Field(default="", max_length=2_000)
    word_limit_min: int | None = Field(default=None, ge=1, le=2_000)
    word_limit_max: int | None = Field(default=None, ge=1, le=2_000)

    @model_validator(mode="after")
    def validate_word_limits(self) -> WritingEvaluationRequest:
        if (
            self.word_limit_min is not None
            and self.word_limit_max is not None
            and self.word_limit_min > self.word_limit_max
        ):
            raise ValueError("The minimum word limit cannot exceed the maximum.")
        return self


class EvaluationSubscores(StrictModel):
    meaning: int = Field(ge=0, le=30)
    grammar: int = Field(ge=0, le=25)
    vocabulary: int = Field(ge=0, le=15)
    naturalness: int = Field(ge=0, le=15)
    coherence: int = Field(ge=0, le=10)
    mechanics: int = Field(ge=0, le=5)

    @property
    def total(self) -> int:
        return (
            self.meaning
            + self.grammar
            + self.vocabulary
            + self.naturalness
            + self.coherence
            + self.mechanics
        )


class EvaluationStrength(StrictModel):
    category: FeedbackCategory
    message: str = Field(min_length=1, max_length=300)


class EvaluationImprovement(StrictModel):
    category: FeedbackCategory
    message: str = Field(min_length=1, max_length=400)
    span: str | None = Field(default=None, max_length=200)
    replacement: str | None = Field(default=None, max_length=200)
    code: str = Field(default="", pattern=r"^[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*$", max_length=64)


class ProviderEvaluation(StrictModel):
    subscores: EvaluationSubscores
    strengths: list[EvaluationStrength] = Field(max_length=3)
    improvements: list[EvaluationImprovement] = Field(max_length=4)

    @model_validator(mode="after")
    def require_improvement_for_imperfect_score(self) -> ProviderEvaluation:
        if self.subscores.total < 95 and not self.improvements:
            raise ValueError("A score below 95 requires at least one concrete improvement.")
        return self


class EvaluationMetadata(StrictModel):
    provider: str
    model: str
    prompt_version: str
    latency_ms: int = Field(ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    thinking_tokens: int | None = Field(default=None, ge=0)
    cached_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)


class WritingEvaluationResponse(StrictModel):
    request_id: UUID
    score: int = Field(ge=0, le=100)
    subscores: EvaluationSubscores
    strengths: list[EvaluationStrength]
    improvements: list[EvaluationImprovement]
    metadata: EvaluationMetadata


class WritingHintRequest(StrictModel):
    request_id: UUID
    activity_type: Literal["sentence_translation", "paragraph"]
    level: str = Field(min_length=1, max_length=20)
    source_text: str = Field(default="", max_length=2_000)
    prompt: str = Field(default="", max_length=2_000)
    focus_words: list[str] = Field(default_factory=list, max_length=12)
    draft: str = Field(default="", max_length=5_000)
    hint_level: int = Field(ge=1, le=3)
    locale: Literal["vi-VN", "en-US"] = "vi-VN"


class ProviderWritingHint(StrictModel):
    hint: str = Field(min_length=1, max_length=600)


class WritingHintData(StrictModel):
    level: int = Field(ge=1, le=3)
    hint: str = Field(min_length=1, max_length=600)
