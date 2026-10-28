from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.dependencies import get_writing_evaluator
from app.core.security import verify_internal_api_key
from app.prompts.writing_hint_v1 import PROMPT_VERSION as HINT_PROMPT_VERSION
from app.providers.base import ProviderError
from app.schemas.common import ApiMetadata, ApiSuccessResponse
from app.schemas.writing import (
    WritingEvaluationRequest,
    WritingEvaluationResponse,
    WritingHintData,
    WritingHintRequest,
)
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


@router.post("/hint", response_model=ApiSuccessResponse[WritingHintData])
async def writing_hint(
    payload: WritingHintRequest,
    evaluator: Annotated[WritingEvaluator, Depends(get_writing_evaluator)],
) -> ApiSuccessResponse[WritingHintData]:
    try:
        data = await evaluator.hint(payload)
    except ProviderError as exception:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The AI hint provider is temporarily unavailable.",
        ) from exception

    return ApiSuccessResponse[WritingHintData](
        data=data,
        metadata=ApiMetadata(
            request_id=payload.request_id,
            provider=evaluator.provider.name,
            model=evaluator.provider.model,
            prompt_version=HINT_PROMPT_VERSION,
            **evaluator.provider.consume_usage(),
        ),
    )
