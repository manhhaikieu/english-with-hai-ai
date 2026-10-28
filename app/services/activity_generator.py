from time import monotonic

from app.prompts.activity_generation_v1 import PROMPT_VERSION, SYSTEM_PROMPT, build_user_prompt
from app.providers.base import EvaluationProvider
from app.schemas.activity import (
    ActivityGenerationRequest,
    GeneratedActivityData,
)
from app.schemas.common import ApiMetadata


class ActivityGenerator:
    def __init__(self, provider: EvaluationProvider) -> None:
        self.provider = provider

    async def generate(
        self,
        payload: ActivityGenerationRequest,
    ) -> tuple[GeneratedActivityData, ApiMetadata]:
        started_at = monotonic()
        content = await self.provider.generate_activity(
            SYSTEM_PROMPT,
            build_user_prompt(payload),
        )
        data = GeneratedActivityData(
            skill=payload.skill,
            activity_type=payload.activity_type,
            level=payload.level,
            topic=payload.topic,
            content=content,
        )
        metadata = ApiMetadata(
            request_id=payload.request_id,
            provider=self.provider.name,
            model=self.provider.model,
            prompt_version=PROMPT_VERSION,
            latency_ms=round((monotonic() - started_at) * 1_000),
            **self.provider.consume_usage(),
        )
        return data, metadata
