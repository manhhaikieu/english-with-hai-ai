from app.core.config import Settings
from app.providers.base import EvaluationProvider, ProviderConfigurationError
from app.providers.gemini_provider import GeminiProvider


def create_provider(settings: Settings) -> EvaluationProvider:
    if not settings.gemini_model:
        raise ProviderConfigurationError("AI_GEMINI_MODEL is not configured.")
    if settings.gemini_api_key is None:
        raise ProviderConfigurationError("AI_GEMINI_API_KEY is not configured.")

    return GeminiProvider(
        api_key=settings.gemini_api_key.get_secret_value(),
        model=settings.gemini_model,
        timeout_seconds=settings.gemini_timeout_seconds,
        max_output_tokens=settings.gemini_max_output_tokens,
        base_url=settings.gemini_base_url,
    )


def create_speech_provider(settings: Settings) -> EvaluationProvider:
    if not settings.gemini_tts_model:
        raise ProviderConfigurationError("AI_GEMINI_TTS_MODEL is not configured.")
    if settings.gemini_api_key is None:
        raise ProviderConfigurationError("AI_GEMINI_API_KEY is not configured.")

    return GeminiProvider(
        api_key=settings.gemini_api_key.get_secret_value(),
        model=settings.gemini_tts_model,
        timeout_seconds=settings.gemini_timeout_seconds,
        max_output_tokens=settings.gemini_max_output_tokens,
        base_url=settings.gemini_base_url,
        voice=settings.gemini_tts_voice,
    )
