from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="AI_",
        extra="ignore",
    )

    app_name: str = "EnglishWithHai AI"
    environment: Literal["development", "test", "production"] = "development"
    internal_api_key: SecretStr = SecretStr("development-only-change-me")
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_tts_model: str = "gemini-3.8-flash-lite-tts"
    gemini_allowed_models: str = ""
    gemini_tts_allowed_models: str = ""
    gemini_tts_voice: str = "Kore"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    gemini_timeout_seconds: float = 20.0
    gemini_max_output_tokens: int = Field(default=1_200, ge=16, le=8_000)

    @field_validator("gemini_base_url", mode="before")
    @classmethod
    def empty_url_uses_default(cls, value: object) -> object:
        if value == "":
            return "https://generativelanguage.googleapis.com/v1beta"
        return value

    @field_validator("gemini_api_key", mode="before")
    @classmethod
    def empty_api_key_is_none(cls, value: object) -> object:
        return None if value == "" else value

    @model_validator(mode="after")
    def validate_production_secret(self) -> Settings:
        if self.environment == "production" and len(self.internal_api_key.get_secret_value()) < 32:
            raise ValueError(
                "AI_INTERNAL_API_KEY must contain at least 32 characters in production"
            )
        return self

    @property
    def provider_is_configured(self) -> bool:
        return bool(self.gemini_model and self.gemini_api_key is not None)

    @property
    def allowed_text_models(self) -> list[str]:
        return self._model_list(self.gemini_allowed_models, self.gemini_model)

    @property
    def allowed_tts_models(self) -> list[str]:
        return self._model_list(self.gemini_tts_allowed_models, self.gemini_tts_model)

    @staticmethod
    def _model_list(configured: str, default_model: str) -> list[str]:
        models = [item.strip() for item in configured.split(",") if item.strip()]
        if default_model and default_model not in models:
            models.insert(0, default_model)
        return list(dict.fromkeys(models))


@lru_cache
def get_settings() -> Settings:
    return Settings()
