from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ApiMetadata(StrictModel):
    request_id: UUID
    provider: str | None = None
    model: str | None = None
    prompt_version: str | None = None
    latency_ms: int | None = Field(default=None, ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    thinking_tokens: int | None = Field(default=None, ge=0)
    cached_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)


class ApiError(StrictModel):
    code: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    message: str = Field(min_length=1, max_length=500)
    retryable: bool = False
    details: dict[str, object] | None = None


class ApiSuccessResponse[DataT](StrictModel):
    success: Literal[True] = True
    data: DataT
    metadata: ApiMetadata
    error: None = None


class ApiErrorResponse(StrictModel):
    success: Literal[False] = False
    data: None = None
    metadata: ApiMetadata
    error: ApiError
