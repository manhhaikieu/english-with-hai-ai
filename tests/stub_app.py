"""Local contract-test app used to verify the Yii HTTP adapter."""

from app.core.config import Settings
from app.main import create_app
from app.providers.base import EvaluationProvider
from app.schemas.writing import ProviderEvaluation
from app.services.writing_evaluator import WritingEvaluator


class ContractStubProvider(EvaluationProvider):
    name = "contract-stub"
    model = "contract-stub-v1"

    async def evaluate(self, system_prompt: str, user_prompt: str) -> ProviderEvaluation:
        return ProviderEvaluation.model_validate(
            {
                "subscores": {
                    "meaning": 30,
                    "grammar": 20,
                    "vocabulary": 12,
                    "naturalness": 13,
                    "coherence": 8,
                    "mechanics": 5,
                },
                "strengths": [
                    {"category": "meaning", "message": "Bạn đã truyền đạt được ý chính."}
                ],
                "improvements": [
                    {
                        "category": "grammar",
                        "message": "Cần thêm mạo từ trước danh từ.",
                        "span": "key",
                        "replacement": "the key",
                        "code": "grammar.article",
                    }
                ],
            }
        )


settings = Settings(
    environment="test",
    internal_api_key="yii-contract-test-key",
    gemini_api_key="test-gemini-key",
    gemini_model="contract-stub-v1",
)
app = create_app(settings=settings, evaluator=WritingEvaluator(ContractStubProvider()))
