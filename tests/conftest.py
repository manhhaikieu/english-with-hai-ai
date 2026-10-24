from collections.abc import AsyncIterator

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.main import create_app
from app.providers.base import EvaluationProvider
from app.schemas.writing import ProviderEvaluation, ProviderWritingHint
from app.services.writing_evaluator import WritingEvaluator


class FakeProvider(EvaluationProvider):
    name = "fake"
    model = "fake-writing-model"

    def __init__(self, result: ProviderEvaluation) -> None:
        self.result = result
        self.system_prompt = ""
        self.user_prompt = ""

    async def evaluate(self, system_prompt: str, user_prompt: str) -> ProviderEvaluation:
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        return self.result

    async def generate_writing_hint(
        self, system_prompt: str, user_prompt: str
    ) -> ProviderWritingHint:
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        return ProviderWritingHint(hint="Hãy dùng trạng từ tần suất trước động từ chính.")


@pytest.fixture
def provider_result() -> ProviderEvaluation:
    return ProviderEvaluation.model_validate(
        {
            "subscores": {
                "meaning": 27,
                "grammar": 21,
                "vocabulary": 10,
                "naturalness": 12,
                "coherence": 8,
                "mechanics": 5,
            },
            "strengths": [{"category": "meaning", "message": "Bạn đã truyền đạt đúng ý chính."}],
            "improvements": [
                {
                    "category": "grammar",
                    "message": "Thêm mạo từ trước danh từ.",
                    "span": "key",
                    "replacement": "the key",
                    "code": "grammar.article",
                }
            ],
        }
    )


@pytest.fixture
def fake_provider(provider_result: ProviderEvaluation) -> FakeProvider:
    return FakeProvider(provider_result)


@pytest.fixture
def app(fake_provider: FakeProvider) -> FastAPI:
    settings = Settings(
        environment="test",
        internal_api_key="test-internal-key",
        gemini_api_key="test-gemini-key",
        gemini_model="test-model",
    )
    return create_app(settings=settings, evaluator=WritingEvaluator(fake_provider))


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[AsyncClient]:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as test_client:
        yield test_client


@pytest.fixture
def valid_payload() -> dict[str, str]:
    return {
        "request_id": "93d4cb7f-f43d-4a54-bec8-c8d8c65f2341",
        "source_text": "Chăm chỉ làm việc là chìa khóa dẫn đến thành công trong sự nghiệp.",
        "reference_answer": "Hard work is the key to success in a professional career.",
        "learner_answer": "Hard work is key to success professional career.",
        "focus_word": "success",
        "level": "B1",
        "locale": "vi-VN",
    }
