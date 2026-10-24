from time import monotonic

from app.schemas.activity import (
    ReadingEvaluationData,
    ReadingEvaluationRequest,
    ReadingQuestionResult,
)
from app.schemas.common import ApiMetadata

PROMPT_VERSION = "reading-evaluate-v1"


class ReadingEvaluator:
    """Scores objective reading questions without spending LLM quota."""

    def evaluate(
        self,
        payload: ReadingEvaluationRequest,
    ) -> tuple[ReadingEvaluationData, ApiMetadata]:
        started_at = monotonic()
        question_ids = [question.id for question in payload.questions]
        if len(question_ids) != len(set(question_ids)):
            raise ValueError("Reading question IDs must be unique.")

        results: list[ReadingQuestionResult] = []
        correct_count = 0
        for question in payload.questions:
            submitted = payload.answer.get(question.id)
            if not isinstance(submitted, str) or submitted not in question.options:
                raise ValueError("Every reading question requires one valid option.")

            is_correct = submitted == question.answer
            if is_correct:
                correct_count += 1

            explanation = question.explanation.strip()
            if not explanation:
                explanation = (
                    f"Đáp án đúng là “{question.answer}”."
                    if payload.locale == "vi-VN"
                    else f"The correct answer is “{question.answer}”."
                )

            results.append(
                ReadingQuestionResult(
                    id=question.id,
                    prompt=question.prompt,
                    submitted_answer=submitted,
                    correct_answer=question.answer,
                    is_correct=is_correct,
                    explanation=explanation,
                )
            )

        total_count = len(results)
        score = round((correct_count / total_count) * 100)
        data = ReadingEvaluationData(
            score=score,
            correct_count=correct_count,
            total_count=total_count,
            questions=results,
        )
        metadata = ApiMetadata(
            request_id=payload.request_id,
            provider="deterministic",
            prompt_version=PROMPT_VERSION,
            latency_ms=round((monotonic() - started_at) * 1_000),
        )
        return data, metadata
