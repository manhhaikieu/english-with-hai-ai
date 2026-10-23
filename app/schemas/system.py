from typing import Literal

from app.schemas.common import StrictModel

SkillName = Literal["reading", "listening", "writing", "speaking"]


class SkillCapability(StrictModel):
    skill: SkillName
    status: Literal["foundation", "available"]


class CapabilitiesData(StrictModel):
    api_version: Literal["v1"] = "v1"
    skills: list[SkillCapability]
    supported_levels: list[Literal["A1", "A2", "B1", "B2", "C1"]]
    response_envelope: Literal["v1"] = "v1"
