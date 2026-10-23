from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.main import create_app
from app.providers.base import EvaluationProvider
from app.schemas.activity import ProviderGeneratedActivity
from app.schemas.writing import ProviderEvaluation
from app.services.activity_generator import ActivityGenerator


class ActivityProvider(EvaluationProvider):
    name = "fake"
    model = "fake-activity-model"

    async def evaluate(self, system_prompt: str, user_prompt: str) -> ProviderEvaluation:
        raise AssertionError("Writing evaluation should not be called.")

    async def generate_activity(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> ProviderGeneratedActivity:
        assert "CEFR" in system_prompt
        assert '"level": "B1"' in user_prompt
        return ProviderGeneratedActivity(
            title="A Useful Work Meeting",
            instruction="Đọc đoạn văn và chọn câu trả lời đúng.",
            passage="Nora presents a practical plan during the weekly team meeting.",
            questions=[
                {
                    "id": "q1",
                    "prompt": "What does Nora present?",
                    "options": ["A practical plan", "A new laptop", "A holiday photo"],
                    "answer": "A practical plan",
                    "explanation": "The passage says that Nora presents a practical plan.",
                }
            ],
        )


class ListeningActivityProvider(EvaluationProvider):
    name = "fake"
    model = "fake-listening-model"

    async def evaluate(self, system_prompt: str, user_prompt: str) -> ProviderEvaluation:
        raise AssertionError("Writing evaluation should not be called.")

    async def generate_activity(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> ProviderGeneratedActivity:
        assert "natural spoken transcript" in system_prompt
        assert '"exercise_mode": "comprehension_and_dictation"' in user_prompt
        return ProviderGeneratedActivity(
            title="Đặt món tại quán cà phê",
            instruction="Nghe hội thoại, chọn đáp án và chép lại nội dung.",
            transcript=(
                "Good morning. Could I have a small coffee and a cheese sandwich, please? "
                "Of course. Would you like your coffee with milk? Yes, please."
            ),
            speech_rate=0.75,
            questions=[
                {
                    "id": "q1",
                    "prompt": "What food does the customer order?",
                    "options": ["A cheese sandwich", "A salad", "A bowl of soup"],
                    "answer": "A cheese sandwich",
                    "explanation": "Khách gọi một chiếc bánh mì kẹp phô mai.",
                }
            ],
        )


async def test_generate_b1_activity_returns_valid_envelope() -> None:
    settings = Settings(
        environment="test",
        internal_api_key="test-internal-key",
        gemini_api_key="test-gemini-key",
        gemini_model="test-model",
    )
    application = create_app(
        settings=settings,
        activity_generator=ActivityGenerator(ActivityProvider()),
    )
    transport = ASGITransport(app=application)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/reading/generate",
            headers={"Authorization": "Bearer test-internal-key"},
            json={
                "request_id": "93d4cb7f-f43d-4a54-bec8-c8d8c65f2341",
                "skill": "reading",
                "activity_type": "multiple_choice",
                "level": "B1",
                "topic": "Work",
                "locale": "vi-VN",
                "constraints": {"question_count": 1},
            },
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["success"] is True
    assert payload["data"]["skill"] == "reading"
    assert payload["data"]["level"] == "B1"
    assert payload["data"]["content"]["questions"][0]["answer"] == "A practical plan"


async def test_generate_rejects_mismatched_path_skill() -> None:
    settings = Settings(
        environment="test",
        internal_api_key="test-internal-key",
        gemini_api_key="test-gemini-key",
        gemini_model="test-model",
    )
    application = create_app(
        settings=settings,
        activity_generator=ActivityGenerator(ActivityProvider()),
    )
    transport = ASGITransport(app=application)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/reading/generate",
            headers={"Authorization": "Bearer test-internal-key"},
            json={
                "request_id": "93d4cb7f-f43d-4a54-bec8-c8d8c65f2341",
                "skill": "listening",
                "activity_type": "listen_and_choose",
                "level": "B1",
                "topic": "Work",
                "locale": "vi-VN",
                "constraints": {},
            },
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"


async def test_generate_listening_returns_transcript_and_questions() -> None:
    settings = Settings(
        environment="test",
        internal_api_key="test-internal-key",
        gemini_api_key="test-gemini-key",
        gemini_model="test-model",
    )
    application = create_app(
        settings=settings,
        activity_generator=ActivityGenerator(ListeningActivityProvider()),
    )
    transport = ASGITransport(app=application)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/listening/generate",
            headers={"Authorization": "Bearer test-internal-key"},
            json={
                "request_id": "93d4cb7f-f43d-4a54-bec8-c8d8c65f2341",
                "skill": "listening",
                "activity_type": "listen_and_choose",
                "level": "A2",
                "topic": "Ordering food",
                "locale": "vi-VN",
                "constraints": {
                    "question_count": 1,
                    "exercise_mode": "comprehension_and_dictation",
                },
            },
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["data"]["skill"] == "listening"
    assert payload["data"]["content"]["transcript"].startswith("Good morning")
    assert payload["data"]["content"]["speech_rate"] == 0.75
    assert payload["data"]["content"]["questions"][0]["answer"] == "A cheese sandwich"


async def test_evaluate_reading_scores_and_explains_each_question() -> None:
    settings = Settings(
        environment="test",
        internal_api_key="test-internal-key",
        gemini_api_key="test-gemini-key",
        gemini_model="test-model",
    )
    application = create_app(settings=settings)
    transport = ASGITransport(app=application)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/reading/evaluate",
            headers={"Authorization": "Bearer test-internal-key"},
            json={
                "request_id": "93d4cb7f-f43d-4a54-bec8-c8d8c65f2341",
                "activity_id": 10,
                "skill": "reading",
                "locale": "vi-VN",
                "passage": "Nora presents a plan and Tom takes notes.",
                "questions": [
                    {
                        "id": "q1",
                        "prompt": "What does Nora present?",
                        "options": ["A plan", "A photo"],
                        "answer": "A plan",
                        "explanation": "The first clause states that Nora presents a plan.",
                    },
                    {
                        "id": "q2",
                        "prompt": "Who takes notes?",
                        "options": ["Nora", "Tom"],
                        "answer": "Tom",
                        "explanation": "The passage explicitly says Tom takes notes.",
                    },
                ],
                "answer": {"q1": "A plan", "q2": "Nora"},
            },
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["data"]["score"] == 50
    assert payload["data"]["correct_count"] == 1
    assert payload["data"]["questions"][0]["is_correct"] is True
    assert payload["data"]["questions"][1]["correct_answer"] == "Tom"
    assert payload["metadata"]["provider"] == "deterministic"


async def test_evaluate_reading_rejects_missing_answers() -> None:
    settings = Settings(
        environment="test",
        internal_api_key="test-internal-key",
        gemini_api_key="test-gemini-key",
        gemini_model="test-model",
    )
    application = create_app(settings=settings)
    transport = ASGITransport(app=application)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/reading/evaluate",
            headers={"Authorization": "Bearer test-internal-key"},
            json={
                "request_id": "93d4cb7f-f43d-4a54-bec8-c8d8c65f2341",
                "activity_id": 10,
                "skill": "reading",
                "locale": "vi-VN",
                "passage": "A short passage.",
                "questions": [
                    {
                        "id": "q1",
                        "prompt": "Which passage?",
                        "options": ["Short", "Long"],
                        "answer": "Short",
                        "explanation": "It is described as short.",
                    }
                ],
                "answer": {"another_question": "Short"},
            },
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"
