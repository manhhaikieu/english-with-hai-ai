from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

FeedbackCategory = Literal["meaning", "grammar", "naturalness", "vocabulary", "mechanics"]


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


class EvaluationSubscores(StrictModel):
    meaning: int = Field(ge=0, le=35)
    grammar: int = Field(ge=0, le=30)
    naturalness: int = Field(ge=0, le=20)
    vocabulary: int = Field(ge=0, le=10)
    mechanics: int = Field(ge=0, le=5)

    @property
    def total(self) -> int:
        return self.meaning + self.grammar + self.naturalness + self.vocabulary + self.mechanics


class EvaluationStrength(StrictModel):
    category: FeedbackCategory
    message: str = Field(min_length=1, max_length=300)


class EvaluationImprovement(StrictModel):
    category: FeedbackCategory
    message: str = Field(min_length=1, max_length=400)
    span: str | None = Field(default=None, max_length=200)
    replacement: str | None = Field(default=None, max_length=200)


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


class WritingEvaluationResponse(StrictModel):
    request_id: UUID
    score: int = Field(ge=0, le=100)
    subscores: EvaluationSubscores
    strengths: list[EvaluationStrength]
    improvements: list[EvaluationImprovement]
    metadata: EvaluationMetadata
