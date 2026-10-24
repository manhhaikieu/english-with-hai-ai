from abc import ABC, abstractmethod

from app.schemas.activity import ProviderGeneratedActivity
from app.schemas.writing import ProviderEvaluation, ProviderWritingHint


class ProviderError(RuntimeError):
    """Raised when an LLM provider cannot return a valid evaluation."""


class ProviderConfigurationError(ProviderError):
    """Raised when provider configuration is incomplete."""


class EvaluationProvider(ABC):
    name: str
    model: str

    @abstractmethod
    async def evaluate(self, system_prompt: str, user_prompt: str) -> ProviderEvaluation:
        """Return one schema-validated writing evaluation."""

    async def generate_activity(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> ProviderGeneratedActivity:
        """Return one schema-validated activity."""
        raise ProviderError("The configured provider does not support activity generation.")

    async def synthesize_speech(
        self,
        transcript: str,
        language: str,
        speech_rate: float,
    ) -> tuple[str, str]:
        """Return base64-encoded audio and its MIME type."""
        raise ProviderError("The configured provider does not support speech synthesis.")

    async def generate_writing_hint(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> ProviderWritingHint:
        """Return one progressive hint without a complete model answer."""
        raise ProviderError("The configured provider does not support writing hints.")
