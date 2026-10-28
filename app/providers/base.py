from abc import ABC, abstractmethod

from app.schemas.activity import ProviderGeneratedActivity
from app.schemas.speaking import ProviderSpeakingEvaluation, ProviderTranscription
from app.schemas.vocabulary import ProviderVocabularySuggestions
from app.schemas.writing import ProviderEvaluation, ProviderWritingHint


class ProviderError(RuntimeError):
    """Raised when an LLM provider cannot return a valid evaluation."""


class ProviderConfigurationError(ProviderError):
    """Raised when provider configuration is incomplete."""


class EvaluationProvider(ABC):
    name: str
    model: str

    def consume_usage(self) -> dict[str, int | None]:
        """Return token usage for the current request context, then clear it."""
        return {}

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

    async def suggest_vocabulary(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> ProviderVocabularySuggestions:
        """Rank a supplied vocabulary pool without inventing new words."""
        raise ProviderError("The configured provider does not support vocabulary suggestions.")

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

    async def transcribe_audio(
        self,
        audio_base64: str,
        mime_type: str,
        system_prompt: str,
        user_prompt: str,
    ) -> ProviderTranscription:
        """Return a faithful transcript for one learner recording."""
        raise ProviderError("The configured provider does not support speech transcription.")

    async def evaluate_speaking(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> ProviderSpeakingEvaluation:
        """Evaluate a confirmed transcript without claiming phoneme-level accuracy."""
        raise ProviderError("The configured provider does not support speaking evaluation.")
