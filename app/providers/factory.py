from app.core.config import Settings
from app.providers.base import EvaluationProvider, ProviderConfigurationError
from app.providers.gemini_provider import GeminiProvider


def create_provider(settings: Settings, model: str | None = None) -> EvaluationProvider:
    resolved_model = model or settings.gemini_model
    if not resolved_model:
        raise ProviderConfigurationError("AI_GEMINI_MODEL is not configured.")
    if resolved_model not in settings.allowed_text_models:
        raise ProviderConfigurationError("The requested text model is not allowed.")
    if settings.gemini_api_key is None:
        raise ProviderConfigurationError("AI_GEMINI_API_KEY is not configured.")

    return GeminiProvider(
        api_key=settings.gemini_api_key.get_secret_value(),
        model=resolved_model,
        timeout_seconds=settings.gemini_timeout_seconds,
        max_output_tokens=settings.gemini_max_output_tokens,
        base_url=settings.gemini_base_url,
    )


def create_speech_provider(settings: Settings, model: str | None = None) -> EvaluationProvider:
    resolved_model = model or settings.gemini_tts_model
    if not resolved_model:
        raise ProviderConfigurationError("AI_GEMINI_TTS_MODEL is not configured.")
    if resolved_model not in settings.allowed_tts_models:
        raise ProviderConfigurationError("The requested TTS model is not allowed.")
    if settings.gemini_api_key is None:
        raise ProviderConfigurationError("AI_GEMINI_API_KEY is not configured.")

    return GeminiProvider(
        api_key=settings.gemini_api_key.get_secret_value(),
        model=resolved_model,
        timeout_seconds=settings.gemini_timeout_seconds,
        max_output_tokens=settings.gemini_max_output_tokens,
        base_url=settings.gemini_base_url,
        voice=settings.gemini_tts_voice,
    )
