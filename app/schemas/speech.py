from typing import Literal
from uuid import UUID

from pydantic import Field

from app.schemas.common import StrictModel


class SpeechSynthesisRequest(StrictModel):
    request_id: UUID
    transcript: str = Field(min_length=1, max_length=3_000)
    language: Literal["en-US", "en-GB"] = "en-US"
    speech_rate: float = Field(default=1.0, ge=0.5, le=1.5)


class SpeechSynthesisData(StrictModel):
    audio_base64: str = Field(min_length=1)
    mime_type: str = Field(pattern=r"(?i)^audio/[a-z0-9.+-]+(?:;.*)?$")
    voice: str = Field(min_length=1, max_length=100)
