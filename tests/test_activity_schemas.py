import pytest
from pydantic import ValidationError

from app.schemas.activity import (
    ActivityEvaluationRequest,
    ActivityGenerationRequest,
    GeneratedActivityData,
    GeneratedQuestion,
    ProviderGeneratedActivity,
    ReadingEvaluationRequest,
)


def test_activity_generation_contract_accepts_supported_values() -> None:
    request = ActivityGenerationRequest.model_validate(
        {
            "request_id": "93d4cb7f-f43d-4a54-bec8-c8d8c65f2341",
            "skill": "reading",
            "activity_type": "multiple_choice",
            "level": "A1",
            "topic": "Daily life",
            "locale": "vi-VN",
        }
    )

    assert request.level == "A1"
    assert request.constraints == {}


def test_activity_generation_contract_rejects_unknown_level() -> None:
    with pytest.raises(ValidationError):
        ActivityGenerationRequest.model_validate(
            {
                "request_id": "93d4cb7f-f43d-4a54-bec8-c8d8c65f2341",
                "skill": "reading",
                "activity_type": "multiple_choice",
                "level": "C2",
                "topic": "Daily life",
            }
        )


def test_activity_evaluation_contract_requires_an_answer() -> None:
    with pytest.raises(ValidationError):
        ActivityEvaluationRequest.model_validate(
            {
                "request_id": "93d4cb7f-f43d-4a54-bec8-c8d8c65f2341",
                "activity_id": 1,
                "skill": "reading",
                "answer": {},
            }
        )


def test_generated_question_requires_answer_to_match_an_option() -> None:
    with pytest.raises(ValidationError):
        GeneratedQuestion(
            id="q1",
            prompt="Where does Anna live?",
            options=["London", "Paris"],
            answer="Hanoi",
        )


def test_reading_evaluation_requires_reading_content() -> None:
    request = ReadingEvaluationRequest.model_validate(
        {
            "request_id": "93d4cb7f-f43d-4a54-bec8-c8d8c65f2341",
            "activity_id": 1,
            "skill": "reading",
            "answer": {"q1": "Saturday"},
            "locale": "vi-VN",
            "passage": "Mai shops on Saturday.",
            "questions": [
                {
                    "id": "q1",
                    "prompt": "When does Mai shop?",
                    "options": ["Saturday", "Sunday"],
                    "answer": "Saturday",
                    "explanation": "The passage states Saturday.",
                }
            ],
        }
    )

    assert request.questions[0].answer == "Saturday"


def test_listening_activity_requires_transcript_and_questions() -> None:
    with pytest.raises(ValidationError):
        GeneratedActivityData(
            skill="listening",
            activity_type="listen_and_choose",
            level="A1",
            topic="Introductions",
            content=ProviderGeneratedActivity(
                title="Chào hỏi",
                instruction="Nghe và chọn đáp án.",
                transcript="",
                questions=[],
            ),
        )
