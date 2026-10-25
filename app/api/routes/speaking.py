from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.dependencies import get_speaking_service
from app.core.security import verify_internal_api_key
from app.providers.base import ProviderError
from app.schemas.common import ApiSuccessResponse
from app.schemas.speaking import (
    SpeakingEvaluationData,
    SpeakingEvaluationRequest,
    SpeakingTranscriptionData,
    SpeakingTranscriptionRequest,
)
from app.services.speaking_service import SpeakingService

router = APIRouter(
    prefix="/api/v1/speaking",
    tags=["speaking"],
    dependencies=[Depends(verify_internal_api_key)],
)


@router.post("/transcribe", response_model=ApiSuccessResponse[SpeakingTranscriptionData])
async def transcribe_speaking(
    payload: SpeakingTranscriptionRequest,
    service: Annotated[SpeakingService, Depends(get_speaking_service)],
) -> ApiSuccessResponse[SpeakingTranscriptionData]:
    try:
        data, metadata = await service.transcribe(payload)
    except ProviderError as exception:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The speech-to-text provider is temporarily unavailable.",
        ) from exception
    return ApiSuccessResponse[SpeakingTranscriptionData](data=data, metadata=metadata)


@router.post("/evaluate", response_model=ApiSuccessResponse[SpeakingEvaluationData])
async def evaluate_speaking(
    payload: SpeakingEvaluationRequest,
    service: Annotated[SpeakingService, Depends(get_speaking_service)],
) -> ApiSuccessResponse[SpeakingEvaluationData]:
    try:
        data, metadata = await service.evaluate(payload)
    except ProviderError as exception:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The speaking evaluation provider is temporarily unavailable.",
        ) from exception
    return ApiSuccessResponse[SpeakingEvaluationData](data=data, metadata=metadata)

