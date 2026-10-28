from typing import Literal
from uuid import UUID

from pydantic import Field, model_validator

from app.schemas.common import StrictModel


class VocabularyCourseContext(StrictModel):
    id: int = Field(ge=1)
    title: str = Field(min_length=1, max_length=255)
    description: str = Field(default="", max_length=2_000)


class VocabularyCandidate(StrictModel):
    word: str = Field(min_length=1, max_length=60)
    definition: str = Field(default="", max_length=500)
    level: Literal["A1", "A2", "B1", "B2", "C1", "C2"]
    frequency_rank: int | None = Field(default=None, ge=1)
    source: str = Field(min_length=1, max_length=80)


class VocabularySuggestionRequest(StrictModel):
    request_id: UUID
    course: VocabularyCourseContext
    topic: str = Field(min_length=1, max_length=160)
    level: str = Field(
        pattern=r"^(A1|A2|B1|B2|C1|C2)(-(A1|A2|B1|B2|C1|C2))?$",
        max_length=5,
    )
    count: int = Field(ge=1, le=50)
    locale: Literal["vi-VN", "en-US"] = "vi-VN"
    candidate_pool: list[VocabularyCandidate] = Field(min_length=1, max_length=200)

    @model_validator(mode="after")
    def candidate_words_must_be_unique(self) -> VocabularySuggestionRequest:
        words = [candidate.word.casefold() for candidate in self.candidate_pool]
        if len(words) != len(set(words)):
            raise ValueError("Candidate words must be unique.")
        return self


class ProviderVocabularySuggestion(StrictModel):
    word: str = Field(min_length=1, max_length=60)
    definition_vi: str = Field(default="", max_length=500)
    reason: str = Field(min_length=1, max_length=300)


class ProviderVocabularySuggestions(StrictModel):
    suggestions: list[ProviderVocabularySuggestion] = Field(min_length=1, max_length=50)


class VocabularySuggestionData(StrictModel):
    suggestions: list[ProviderVocabularySuggestion] = Field(min_length=1, max_length=50)
