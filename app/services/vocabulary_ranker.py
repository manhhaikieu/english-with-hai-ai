from time import monotonic

from app.prompts.vocabulary_suggestion_v1 import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    build_user_prompt,
)
from app.providers.base import EvaluationProvider, ProviderError
from app.schemas.common import ApiMetadata
from app.schemas.vocabulary import VocabularySuggestionData, VocabularySuggestionRequest


class VocabularyRanker:
    def __init__(self, provider: EvaluationProvider) -> None:
        self.provider = provider

    async def rank(
        self,
        payload: VocabularySuggestionRequest,
    ) -> tuple[VocabularySuggestionData, ApiMetadata]:
        started_at = monotonic()
        generated = await self.provider.suggest_vocabulary(
            SYSTEM_PROMPT,
            build_user_prompt(payload),
        )
        pool = {candidate.word.casefold(): candidate.word for candidate in payload.candidate_pool}
        seen: set[str] = set()
        suggestions = []
        for suggestion in generated.suggestions:
            key = suggestion.word.casefold()
            if key not in pool:
                raise ProviderError("The provider returned a word outside the candidate pool.")
            if key in seen:
                continue
            seen.add(key)
            suggestions.append(suggestion.model_copy(update={"word": pool[key]}))
            if len(suggestions) >= payload.count:
                break
        if not suggestions:
            raise ProviderError("The provider returned no usable vocabulary suggestions.")

        return VocabularySuggestionData(suggestions=suggestions), ApiMetadata(
            request_id=payload.request_id,
            provider=self.provider.name,
            model=self.provider.model,
            prompt_version=PROMPT_VERSION,
            latency_ms=round((monotonic() - started_at) * 1_000),
            **self.provider.consume_usage(),
        )
