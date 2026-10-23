import asyncio
from collections.abc import Mapping
from typing import Any

import httpx
from pydantic import ValidationError

from app.providers.base import EvaluationProvider, ProviderError
from app.schemas.activity import ProviderGeneratedActivity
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

GEMINI_ACTIVITY_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "instruction": {"type": "string"},
        "passage": {"type": "string"},
        "transcript": {"type": "string"},
        "source_text": {"type": "string"},
        "focus_words": {
            "type": "array",
            "maxItems": 12,
            "items": {"type": "string"},
        },
        "reference_answer": {"type": "string"},
        "prompt": {"type": "string"},
        "target_seconds": {"type": "integer", "minimum": 0, "maximum": 300},
        "questions": {
            "type": "array",
            "maxItems": 5,
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "prompt": {"type": "string"},
                    "options": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 4,
                        "items": {"type": "string"},
                    },
                    "answer": {"type": "string"},
                    "explanation": {"type": "string"},
                },
                "required": ["id", "prompt", "options", "answer", "explanation"],
            },
        },
    },
    "required": [
        "title",
        "instruction",
        "passage",
        "transcript",
        "source_text",
        "focus_words",
        "reference_answer",
        "prompt",
        "target_seconds",
        "questions",
    ],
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
        try:
            content = await self._generate_json(
                system_prompt,
                user_prompt,
                GEMINI_EVALUATION_SCHEMA,
            )
            return ProviderEvaluation.model_validate_json(content)
        except (httpx.HTTPError, KeyError, TypeError, ValueError, ValidationError) as exception:
            raise ProviderError("Gemini returned an invalid evaluation.") from exception

    async def generate_activity(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> ProviderGeneratedActivity:
        try:
            content = await self._generate_json(
                system_prompt,
                user_prompt,
                GEMINI_ACTIVITY_SCHEMA,
            )
            return ProviderGeneratedActivity.model_validate_json(content)
        except (httpx.HTTPError, KeyError, TypeError, ValueError, ValidationError) as exception:
            raise ProviderError("Gemini returned an invalid activity.") from exception

    async def _generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: Mapping[str, Any],
    ) -> str:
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
                        "schema": response_schema,
                    }
                },
            },
        }

        async with httpx.AsyncClient(
            timeout=self.timeout_seconds,
            transport=self.transport,
        ) as client:
            response = await self._post_with_retry(client, payload)
            response.raise_for_status()
            return self._extract_text(response.json())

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
