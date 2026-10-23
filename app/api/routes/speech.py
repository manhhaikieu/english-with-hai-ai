from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.dependencies import get_speech_synthesizer
from app.core.security import verify_internal_api_key
from app.providers.base import ProviderError
from app.schemas.common import ApiSuccessResponse
from app.schemas.speech import SpeechSynthesisData, SpeechSynthesisRequest
from app.services.speech_synthesizer import SpeechSynthesizer

router = APIRouter(
    prefix="/api/v1/listening",
    tags=["listening"],
    dependencies=[Depends(verify_internal_api_key)],
)


@router.post("/speech", response_model=ApiSuccessResponse[SpeechSynthesisData])
async def synthesize_speech(
    payload: SpeechSynthesisRequest,
    synthesizer: Annotated[SpeechSynthesizer, Depends(get_speech_synthesizer)],
) -> ApiSuccessResponse[SpeechSynthesisData]:
    try:
        data, metadata = await synthesizer.synthesize(payload)
    except ProviderError as exception:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The speech provider is temporarily unavailable.",
        ) from exception

    return ApiSuccessResponse[SpeechSynthesisData](data=data, metadata=metadata)
