from collections.abc import AsyncIterator

import pytest
from httpx import ASGITransport, AsyncClient

from app.api.dependencies import get_vocabulary_ranker
from app.core.config import Settings
from app.main import create_app
from app.providers.base import EvaluationProvider
from app.schemas.vocabulary import (
    ProviderVocabularySuggestion,
    ProviderVocabularySuggestions,
)
from app.schemas.writing import ProviderEvaluation
from app.services.vocabulary_ranker import VocabularyRanker


class FakeVocabularyProvider(EvaluationProvider):
    name = "fake"
    model = "fake-vocabulary-model"

    def __init__(self, words: list[str]) -> None:
        self.words = words

    async def evaluate(self, system_prompt: str, user_prompt: str) -> ProviderEvaluation:
        raise NotImplementedError

    async def suggest_vocabulary(
        self, system_prompt: str, user_prompt: str
    ) -> ProviderVocabularySuggestions:
        return ProviderVocabularySuggestions(
            suggestions=[
                ProviderVocabularySuggestion(
                    word=word,
                    definition_vi=f"Nghĩa của {word}",
                    reason="Phù hợp với chủ đề và trình độ.",
                )
                for word in self.words
            ]
        )


def payload() -> dict[str, object]:
    return {
        "request_id": "93d4cb7f-f43d-4a54-bec8-c8d8c65f2341",
        "course": {"id": 1, "title": "Travel English", "description": "Travel basics"},
        "topic": "travel",
        "level": "A2-C2",
        "count": 2,
        "locale": "vi-VN",
        "candidate_pool": [
            {
                "word": "ticket",
                "definition": "a pass for travel",
                "level": "A2",
                "frequency_rank": 700,
                "source": "local_frequency",
            },
            {
                "word": "passport",
                "definition": "an identity document for travel",
                "level": "A2",
                "frequency_rank": None,
                "source": "datamuse",
            },
            {
                "word": "itinerary",
                "definition": "a planned route",
                "level": "B2",
                "frequency_rank": None,
                "source": "datamuse",
            },
        ],
    }


async def build_client(words: list[str]) -> AsyncIterator[AsyncClient]:
    settings = Settings(
        environment="test",
        internal_api_key="test-internal-key",
        gemini_api_key="test-gemini-key",
        gemini_model="test-model",
    )
    app = create_app(settings=settings)
    ranker = VocabularyRanker(FakeVocabularyProvider(words))
    app.dependency_overrides[get_vocabulary_ranker] = lambda: ranker
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client


@pytest.mark.asyncio
async def test_vocabulary_endpoint_ranks_only_supplied_candidates() -> None:
    async for client in build_client(["passport", "ticket"]):
        response = await client.post(
            "/api/v1/vocabulary/suggest",
            headers={"Authorization": "Bearer test-internal-key"},
            json=payload(),
        )

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert [item["word"] for item in body["data"]["suggestions"]] == ["passport", "ticket"]
    assert body["metadata"]["provider"] == "fake"
    assert body["metadata"]["prompt_version"] == "vocabulary-suggest-v1"


@pytest.mark.asyncio
async def test_vocabulary_endpoint_rejects_provider_word_outside_pool() -> None:
    async for client in build_client(["invented-word"]):
        response = await client.post(
            "/api/v1/vocabulary/suggest",
            headers={"Authorization": "Bearer test-internal-key"},
            json=payload(),
        )

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "provider_unavailable"
