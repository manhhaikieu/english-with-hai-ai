import asyncio
from collections.abc import Mapping
from typing import Any

import httpx
from pydantic import ValidationError

from app.providers.base import EvaluationProvider, ProviderError
from app.schemas.writing import ProviderEvaluation

FEEDBACK_CATEGORIES = ["meaning", "grammar", "naturalness", "vocabulary", "mechanics"]
GEMINI_EVALUATION_SCHEMA = {
    "type": "object",
    "properties": {
        "subscores": {
            "type": "object",
            "properties": {
                "meaning": {"type": "integer", "minimum": 0, "maximum": 35},
                "grammar": {"type": "integer", "minimum": 0, "maximum": 30},
                "naturalness": {"type": "integer", "minimum": 0, "maximum": 20},
                "vocabulary": {"type": "integer", "minimum": 0, "maximum": 10},
                "mechanics": {"type": "integer", "minimum": 0, "maximum": 5},
            },
            "required": ["meaning", "grammar", "naturalness", "vocabulary", "mechanics"],
        },
        "strengths": {
            "type": "array",
            "maxItems": 3,
            "items": {
                "type": "object",
                "properties": {
                    "category": {"type": "string", "enum": FEEDBACK_CATEGORIES},
                    "message": {"type": "string"},
                },
                "required": ["category", "message"],
            },
        },
        "improvements": {
            "type": "array",
            "maxItems": 4,
            "items": {
                "type": "object",
                "properties": {
                    "category": {"type": "string", "enum": FEEDBACK_CATEGORIES},
                    "message": {"type": "string"},
                    "span": {"type": "string"},
                    "replacement": {"type": "string"},
                },
                "required": ["category", "message", "span", "replacement"],
            },
        },
    },
    "required": ["subscores", "strengths", "improvements"],
}


class GeminiProvider(EvaluationProvider):
    name = "gemini"
    retryable_status_codes = {429, 500, 502, 503, 504}
    max_attempts = 3

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        timeout_seconds: float,
        max_output_tokens: int,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_output_tokens = max_output_tokens
        self.base_url = base_url.rstrip("/")
        self.transport = transport

    async def evaluate(self, system_prompt: str, user_prompt: str) -> ProviderEvaluation:
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": user_prompt}],
                }
            ],
            "generationConfig": {
                "maxOutputTokens": self.max_output_tokens,
                "thinkingConfig": {"thinkingLevel": "MINIMAL"},
                "responseFormat": {
                    "text": {
                        "mimeType": "APPLICATION_JSON",
                        "schema": GEMINI_EVALUATION_SCHEMA,
                    }
                },
            },
        }

        try:
            async with httpx.AsyncClient(
                timeout=self.timeout_seconds,
                transport=self.transport,
            ) as client:
                response = await self._post_with_retry(client, payload)
                response.raise_for_status()
                content = self._extract_text(response.json())
            return ProviderEvaluation.model_validate_json(content)
        except (httpx.HTTPError, KeyError, TypeError, ValueError, ValidationError) as exception:
            raise ProviderError("Gemini returned an invalid evaluation.") from exception

    async def _post_with_retry(
        self,
        client: httpx.AsyncClient,
        payload: Mapping[str, Any],
    ) -> httpx.Response:
        response: httpx.Response | None = None
        for attempt in range(self.max_attempts):
            response = await client.post(
                f"{self.base_url}/models/{self.model}:generateContent",
                headers={"x-goog-api-key": self.api_key},
                json=payload,
            )
            if response.status_code not in self.retryable_status_codes:
                return response
            if attempt < self.max_attempts - 1:
                await asyncio.sleep(0.5 * (2**attempt))

        if response is None:
            raise ProviderError("Gemini did not return a response.")
        return response

    @staticmethod
    def _extract_text(payload: Mapping[str, Any]) -> str:
        candidates = payload["candidates"]
        first_candidate = candidates[0]
        parts = first_candidate["content"]["parts"]
        text_parts = [part["text"] for part in parts if part.get("text")]
        if not text_parts:
            raise ValueError("Gemini returned no text content.")
        return "".join(text_parts)
