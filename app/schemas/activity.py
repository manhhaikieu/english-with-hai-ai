from typing import Literal
from uuid import UUID

from pydantic import Field, model_validator

from app.schemas.common import StrictModel

SkillName = Literal["reading", "listening", "writing", "speaking"]
GeneratedSkillName = SkillName
LevelName = Literal["A1", "A2", "B1", "B2", "C1"]
LocaleName = Literal["vi-VN", "en-US"]


class ActivityGenerationRequest(StrictModel):
    request_id: UUID
    skill: GeneratedSkillName
    activity_type: str = Field(pattern=r"^[a-z][a-z0-9_]*$", max_length=32)
    level: LevelName
    topic: str = Field(min_length=1, max_length=100)
    locale: LocaleName = "vi-VN"
    constraints: dict[str, object] = Field(default_factory=dict)


class ActivityEvaluationRequest(StrictModel):
    request_id: UUID
    activity_id: int = Field(ge=1)
    skill: SkillName
    answer: dict[str, object] = Field(min_length=1)
    locale: LocaleName = "vi-VN"


class ReadingEvaluationQuestion(StrictModel):
    id: str = Field(min_length=1, max_length=32)
    prompt: str = Field(min_length=1, max_length=500)
    options: list[str] = Field(min_length=2, max_length=4)
    answer: str = Field(min_length=1, max_length=300)
    explanation: str = Field(default="", max_length=1_000)

    @model_validator(mode="after")
    def answer_must_match_an_option(self) -> ReadingEvaluationQuestion:
        if self.answer not in self.options:
            raise ValueError("The correct answer must exactly match one option.")
        return self


class ReadingEvaluationRequest(ActivityEvaluationRequest):
    skill: Literal["reading"]
    passage: str = Field(min_length=1, max_length=3_000)
    questions: list[ReadingEvaluationQuestion] = Field(min_length=1, max_length=5)


class ReadingQuestionResult(StrictModel):
    id: str
    prompt: str
    submitted_answer: str
    correct_answer: str
    is_correct: bool
    explanation: str


class ReadingEvaluationData(StrictModel):
    score: int = Field(ge=0, le=100)
    correct_count: int = Field(ge=0)
    total_count: int = Field(ge=1)
    questions: list[ReadingQuestionResult] = Field(min_length=1, max_length=5)


class GeneratedQuestion(StrictModel):
    id: str = Field(min_length=1, max_length=32)
    prompt: str = Field(min_length=1, max_length=500)
    options: list[str] = Field(min_length=2, max_length=4)
    answer: str = Field(min_length=1, max_length=300)
    explanation: str = Field(default="", max_length=1_000)

    @model_validator(mode="after")
    def answer_must_match_an_option(self) -> GeneratedQuestion:
        if self.answer not in self.options:
            raise ValueError("The correct answer must exactly match one option.")
        return self


class ProviderGeneratedActivity(StrictModel):
    title: str = Field(min_length=1, max_length=200)
    instruction: str = Field(min_length=1, max_length=500)
    passage: str = Field(default="", max_length=3_000)
    transcript: str = Field(default="", max_length=3_000)
    speech_rate: float = Field(default=1.0, ge=0.5, le=1.5)
    source_text: str = Field(default="", max_length=2_000)
    focus_words: list[str] = Field(default_factory=list, max_length=12)
    reference_answer: str = Field(default="", max_length=2_000)
    prompt: str = Field(default="", max_length=1_000)
    word_limit_min: int = Field(default=0, ge=0, le=2_000)
    word_limit_max: int = Field(default=0, ge=0, le=2_000)
    target_seconds: int = Field(default=0, ge=0, le=300)
    questions: list[GeneratedQuestion] = Field(default_factory=list, max_length=5)


class GeneratedActivityData(StrictModel):
    skill: GeneratedSkillName
    activity_type: str = Field(pattern=r"^[a-z][a-z0-9_]*$", max_length=32)
    level: LevelName
    topic: str = Field(min_length=1, max_length=100)
    content: ProviderGeneratedActivity

    @model_validator(mode="after")
    def validate_content_for_skill(self) -> GeneratedActivityData:
        content = self.content
        if self.skill == "reading" and (not content.passage or not content.questions):
            raise ValueError("A reading activity requires a passage and questions.")
        if self.skill == "listening" and (not content.transcript or not content.questions):
            raise ValueError("A listening activity requires a transcript and questions.")
        if self.skill == "writing":
            if self.activity_type == "paragraph":
                if (
                    not content.prompt
                    or not content.reference_answer
                    or not content.focus_words
                    or content.word_limit_min <= 0
                    or content.word_limit_max < content.word_limit_min
                ):
                    raise ValueError(
                        "A paragraph activity requires a prompt, answer, focus words, "
                        "and word range."
                    )
            elif not content.source_text or not content.reference_answer or not content.focus_words:
                raise ValueError(
                    "A writing activity requires source text, an answer, and focus words."
                )
        if self.skill == "speaking" and (not content.prompt or content.target_seconds <= 0):
            raise ValueError("A speaking activity requires a prompt and target duration.")
        if (
            self.skill == "speaking"
            and self.activity_type == "read_aloud"
            and not content.source_text
        ):
            raise ValueError("A read-aloud activity requires source text.")
        return self
