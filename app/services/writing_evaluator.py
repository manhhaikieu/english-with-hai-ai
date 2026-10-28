import re
from time import monotonic

from app.prompts.writing_evaluation_v1 import PROMPT_VERSION, SYSTEM_PROMPT, build_user_prompt
from app.prompts.writing_hint_v1 import (
    SYSTEM_PROMPT as HINT_SYSTEM_PROMPT,
)
from app.prompts.writing_hint_v1 import (
    build_user_prompt as build_hint_user_prompt,
)
from app.providers.base import EvaluationProvider, ProviderError
from app.schemas.writing import (
    EvaluationMetadata,
    ProviderEvaluation,
    WritingEvaluationRequest,
    WritingEvaluationResponse,
    WritingHintData,
    WritingHintRequest,
)


class WritingEvaluator:
    VIETNAMESE_CHARACTER_PATTERN = re.compile(
        r"[àáạảãăằắặẳẵâầấậẩẫèéẹẻẽêềếệểễ"
        r"ìíịỉĩòóọỏõôồốộổỗơờớợởỡ"
        r"ùúụủũưừứựửữỳýỵỷỹđ]",
        re.IGNORECASE,
    )

    def __init__(self, provider: EvaluationProvider) -> None:
        self.provider = provider

    async def evaluate(self, payload: WritingEvaluationRequest) -> WritingEvaluationResponse:
        started_at = monotonic()
        result = await self.provider.evaluate(SYSTEM_PROMPT, build_user_prompt(payload))
        self._validate_feedback_locale(result, payload.locale)
        latency_ms = round((monotonic() - started_at) * 1_000)

        return WritingEvaluationResponse(
            request_id=payload.request_id,
            score=result.subscores.total,
            subscores=result.subscores,
            strengths=result.strengths,
            improvements=result.improvements,
            metadata=EvaluationMetadata(
                provider=self.provider.name,
                model=self.provider.model,
                prompt_version=PROMPT_VERSION,
                latency_ms=latency_ms,
                **self.provider.consume_usage(),
            ),
        )

    async def hint(self, payload: WritingHintRequest) -> WritingHintData:
        result = await self.provider.generate_writing_hint(
            HINT_SYSTEM_PROMPT,
            build_hint_user_prompt(payload),
        )
        return WritingHintData(level=payload.hint_level, hint=result.hint)

    def _validate_feedback_locale(
        self,
        result: ProviderEvaluation,
        locale: str,
    ) -> None:
        if locale != "vi-VN":
            return

        messages = [item.message for item in [*result.strengths, *result.improvements]]
        if any(not self.VIETNAMESE_CHARACTER_PATTERN.search(message) for message in messages):
            raise ProviderError("The provider returned feedback in the wrong locale.")
