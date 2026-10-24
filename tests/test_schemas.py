import pytest
from pydantic import ValidationError

from app.schemas.writing import ProviderEvaluation


def test_provider_cannot_exceed_rubric_score_limits() -> None:
    with pytest.raises(ValidationError):
        ProviderEvaluation.model_validate(
            {
                "subscores": {
                    "meaning": 31,
                    "grammar": 25,
                    "vocabulary": 15,
                    "naturalness": 15,
                    "coherence": 10,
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
                    "meaning": 30,
                    "grammar": 25,
                    "vocabulary": 15,
                    "naturalness": 15,
                    "coherence": 10,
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
                    "meaning": 30,
                    "grammar": 25,
                    "vocabulary": 15,
                    "naturalness": 10,
                    "coherence": 9,
                    "mechanics": 5,
                },
                "strengths": [],
                "improvements": [],
            }
        )
