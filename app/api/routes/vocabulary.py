from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.dependencies import get_vocabulary_ranker
from app.core.security import verify_internal_api_key
from app.providers.base import ProviderError
from app.schemas.common import ApiSuccessResponse
from app.schemas.vocabulary import VocabularySuggestionData, VocabularySuggestionRequest
from app.services.vocabulary_ranker import VocabularyRanker

router = APIRouter(
    prefix="/api/v1/vocabulary",
    tags=["vocabulary"],
    dependencies=[Depends(verify_internal_api_key)],
)


@router.post("/suggest", response_model=ApiSuccessResponse[VocabularySuggestionData])
async def suggest_vocabulary(
    payload: VocabularySuggestionRequest,
    ranker: Annotated[VocabularyRanker, Depends(get_vocabulary_ranker)],
) -> ApiSuccessResponse[VocabularySuggestionData]:
    try:
        data, metadata = await ranker.rank(payload)
    except ProviderError as exception:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The AI vocabulary provider is temporarily unavailable.",
        ) from exception
    return ApiSuccessResponse[VocabularySuggestionData](data=data, metadata=metadata)
