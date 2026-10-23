from abc import ABC, abstractmethod

from app.schemas.writing import ProviderEvaluation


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
