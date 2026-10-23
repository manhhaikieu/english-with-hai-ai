from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.dependencies import get_writing_evaluator
from app.core.security import verify_internal_api_key
from app.providers.base import ProviderError
from app.schemas.writing import WritingEvaluationRequest, WritingEvaluationResponse
from app.services.writing_evaluator import WritingEvaluator

router = APIRouter(
    prefix="/api/v1/writing",
    tags=["writing"],
    dependencies=[Depends(verify_internal_api_key)],
)


@router.post("/evaluate", response_model=WritingEvaluationResponse)
async def evaluate_writing(
    payload: WritingEvaluationRequest,
    evaluator: Annotated[WritingEvaluator, Depends(get_writing_evaluator)],
) -> WritingEvaluationResponse:
    try:
        return await evaluator.evaluate(payload)
    except ProviderError as exception:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The AI evaluation provider is temporarily unavailable.",
        ) from exception
