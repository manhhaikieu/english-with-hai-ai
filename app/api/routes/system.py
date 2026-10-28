from typing import Annotated
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, Header, Request

from app.core.security import verify_internal_api_key
from app.schemas.common import ApiMetadata, ApiSuccessResponse
from app.schemas.system import CapabilitiesData, SkillCapability

router = APIRouter(
    prefix="/api/v1/system",
    tags=["system"],
    dependencies=[Depends(verify_internal_api_key)],
)


@router.get("/capabilities", response_model=ApiSuccessResponse[CapabilitiesData])
async def capabilities(
    request: Request,
    request_id: Annotated[UUID | None, Header(alias="X-Request-ID")] = None,
) -> ApiSuccessResponse[CapabilitiesData]:
    resolved_request_id = request_id or uuid4()
    return ApiSuccessResponse[CapabilitiesData](
        data=CapabilitiesData(
            skills=[
                SkillCapability(skill="reading", status="available"),
                SkillCapability(skill="listening", status="available"),
                SkillCapability(skill="writing", status="available"),
                SkillCapability(skill="speaking", status="available"),
                SkillCapability(skill="vocabulary", status="available"),
            ],
            supported_levels=["A1", "A2", "B1", "B2", "C1"],
            default_text_model=request.app.state.settings.gemini_model,
            default_tts_model=request.app.state.settings.gemini_tts_model,
            text_models=request.app.state.settings.allowed_text_models,
            tts_models=request.app.state.settings.allowed_tts_models,
        ),
        metadata=ApiMetadata(request_id=resolved_request_id),
    )
