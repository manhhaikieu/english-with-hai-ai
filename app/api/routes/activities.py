from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.dependencies import get_activity_generator
from app.core.security import verify_internal_api_key
from app.providers.base import ProviderError
from app.schemas.activity import (
    ActivityGenerationRequest,
    GeneratedActivityData,
    GeneratedSkillName,
    ReadingEvaluationData,
    ReadingEvaluationRequest,
)
from app.schemas.common import ApiSuccessResponse
from app.services.activity_generator import ActivityGenerator
from app.services.reading_evaluator import ReadingEvaluator

router = APIRouter(
    prefix="/api/v1",
    tags=["activities"],
    dependencies=[Depends(verify_internal_api_key)],
)

reading_evaluator = ReadingEvaluator()


@router.post(
    "/{skill}/generate",
    response_model=ApiSuccessResponse[GeneratedActivityData],
)
async def generate_activity(
    skill: GeneratedSkillName,
    payload: ActivityGenerationRequest,
    generator: Annotated[ActivityGenerator, Depends(get_activity_generator)],
) -> ApiSuccessResponse[GeneratedActivityData]:
    if payload.skill != skill:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The path skill must match the request skill.",
        )

    try:
        data, metadata = await generator.generate(payload)
    except ProviderError as exception:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The AI generation provider is temporarily unavailable.",
        ) from exception

    return ApiSuccessResponse[GeneratedActivityData](
        data=data,
        metadata=metadata,
    )


@router.post(
    "/reading/evaluate",
    response_model=ApiSuccessResponse[ReadingEvaluationData],
)
async def evaluate_reading(
    payload: ReadingEvaluationRequest,
) -> ApiSuccessResponse[ReadingEvaluationData]:
    try:
        data, metadata = reading_evaluator.evaluate(payload)
    except ValueError as exception:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exception),
        ) from exception

    return ApiSuccessResponse[ReadingEvaluationData](
        data=data,
        metadata=metadata,
    )
