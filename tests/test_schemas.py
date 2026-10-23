import pytest
from pydantic import ValidationError

from app.schemas.writing import ProviderEvaluation


def test_provider_cannot_exceed_rubric_score_limits() -> None:
    with pytest.raises(ValidationError):
        ProviderEvaluation.model_validate(
            {
                "subscores": {
                    "meaning": 36,
                    "grammar": 30,
                    "naturalness": 20,
                    "vocabulary": 10,
                    "mechanics": 5,
                },
                "strengths": [],
                "improvements": [],
            }
        )


def test_provider_cannot_return_complete_suggested_answer_field() -> None:
    with pytest.raises(ValidationError):
        ProviderEvaluation.model_validate(
            {
                "subscores": {
                    "meaning": 35,
                    "grammar": 30,
                    "naturalness": 20,
                    "vocabulary": 10,
                    "mechanics": 5,
                },
                "strengths": [],
                "improvements": [],
                "suggested_answer": "This field is intentionally forbidden.",
            }
        )


def test_provider_requires_improvement_when_score_is_below_95() -> None:
    with pytest.raises(ValidationError):
        ProviderEvaluation.model_validate(
            {
                "subscores": {
                    "meaning": 35,
                    "grammar": 25,
                    "naturalness": 19,
                    "vocabulary": 10,
                    "mechanics": 5,
                },
                "strengths": [],
                "improvements": [],
            }
        )
