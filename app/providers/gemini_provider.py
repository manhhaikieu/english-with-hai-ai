import asyncio
import base64
import binascii
from collections.abc import Mapping
from contextvars import ContextVar
from typing import Any

import httpx
from pydantic import ValidationError

from app.providers.base import EvaluationProvider, ProviderError
from app.schemas.activity import ProviderGeneratedActivity
from app.schemas.speaking import ProviderSpeakingEvaluation, ProviderTranscription
from app.schemas.vocabulary import ProviderVocabularySuggestions
from app.schemas.writing import ProviderEvaluation, ProviderWritingHint

FEEDBACK_CATEGORIES = ["meaning", "grammar", "vocabulary", "naturalness", "coherence", "mechanics"]
GEMINI_EVALUATION_SCHEMA = {
    "type": "object",
    "properties": {
        "subscores": {
            "type": "object",
            "properties": {
                "meaning": {"type": "integer", "minimum": 0, "maximum": 30},
                "grammar": {"type": "integer", "minimum": 0, "maximum": 25},
                "vocabulary": {"type": "integer", "minimum": 0, "maximum": 15},
                "naturalness": {"type": "integer", "minimum": 0, "maximum": 15},
                "coherence": {"type": "integer", "minimum": 0, "maximum": 10},
                "mechanics": {"type": "integer", "minimum": 0, "maximum": 5},
            },
            "required": [
                "meaning",
                "grammar",
                "vocabulary",
                "naturalness",
                "coherence",
                "mechanics",
            ],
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
                    "code": {"type": "string"},
                },
                "required": ["category", "message", "span", "replacement", "code"],
            },
        },
    },
    "required": ["subscores", "strengths", "improvements"],
}

GEMINI_WRITING_HINT_SCHEMA = {
    "type": "object",
    "properties": {"hint": {"type": "string"}},
    "required": ["hint"],
}

GEMINI_TRANSCRIPTION_SCHEMA = {
    "type": "object",
    "properties": {"transcript": {"type": "string"}},
    "required": ["transcript"],
}

GEMINI_SPEAKING_EVALUATION_SCHEMA = {
    "type": "object",
    "properties": {
        "scores": {
            "type": "object",
            "properties": {
                "content": {"type": "integer", "minimum": 0, "maximum": 40},
                "grammar": {"type": "integer", "minimum": 0, "maximum": 25},
                "vocabulary": {"type": "integer", "minimum": 0, "maximum": 20},
            },
            "required": ["content", "grammar", "vocabulary"],
        },
        "strengths": {
            "type": "array",
            "maxItems": 3,
            "items": {
                "type": "object",
                "properties": {
                    "category": {"type": "string", "enum": ["content", "grammar", "vocabulary"]},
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
                    "category": {"type": "string", "enum": ["content", "grammar", "vocabulary"]},
                    "message": {"type": "string"},
                },
                "required": ["category", "message"],
            },
        },
    },
    "required": ["scores", "strengths", "improvements"],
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
        "word_limit_min": {"type": "integer", "minimum": 0, "maximum": 2_000},
        "word_limit_max": {"type": "integer", "minimum": 0, "maximum": 2_000},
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
        "word_limit_min",
        "word_limit_max",
        "target_seconds",
        "questions",
    ],
}

GEMINI_VOCABULARY_SCHEMA = {
    "type": "object",
    "properties": {
        "suggestions": {
            "type": "array",
            "minItems": 1,
            "maxItems": 50,
            "items": {
                "type": "object",
                "properties": {
                    "word": {"type": "string"},
                    "definition_vi": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["word", "definition_vi", "reason"],
            },
        }
    },
    "required": ["suggestions"],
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
        voice: str = "Kore",
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_output_tokens = max_output_tokens
        self.base_url = base_url.rstrip("/")
        self.transport = transport
        self.voice = voice
        self._usage: ContextVar[dict[str, int | None] | None] = ContextVar(
            f"gemini_usage_{id(self)}",
            default=None,
        )

    def consume_usage(self) -> dict[str, int | None]:
        usage = self._usage.get()
        self._usage.set(None)
        return usage or {}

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

    async def suggest_vocabulary(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> ProviderVocabularySuggestions:
        try:
            content = await self._generate_json(
                system_prompt,
                user_prompt,
                GEMINI_VOCABULARY_SCHEMA,
            )
            return ProviderVocabularySuggestions.model_validate_json(content)
        except (httpx.HTTPError, KeyError, TypeError, ValueError, ValidationError) as exception:
            raise ProviderError("Gemini returned invalid vocabulary suggestions.") from exception

    async def generate_writing_hint(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> ProviderWritingHint:
        try:
            content = await self._generate_json(
                system_prompt,
                user_prompt,
                GEMINI_WRITING_HINT_SCHEMA,
            )
            return ProviderWritingHint.model_validate_json(content)
        except (httpx.HTTPError, KeyError, TypeError, ValueError, ValidationError) as exception:
            raise ProviderError("Gemini returned an invalid writing hint.") from exception

    async def transcribe_audio(
        self,
        audio_base64: str,
        mime_type: str,
        system_prompt: str,
        user_prompt: str,
    ) -> ProviderTranscription:
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{
                "role": "user",
                "parts": [
                    {"text": user_prompt},
                    {"inlineData": {"mimeType": mime_type, "data": audio_base64}},
                ],
            }],
            "generationConfig": {
                "maxOutputTokens": self.max_output_tokens,
                "thinkingConfig": {"thinkingLevel": "MINIMAL"},
                "responseFormat": {
                    "text": {"mimeType": "APPLICATION_JSON", "schema": GEMINI_TRANSCRIPTION_SCHEMA}
                },
            },
        }
        try:
            content = await self._send_json_payload(payload)
            return ProviderTranscription.model_validate_json(content)
        except (httpx.HTTPError, KeyError, TypeError, ValueError, ValidationError) as exception:
            raise ProviderError("Gemini returned an invalid transcript.") from exception

    async def evaluate_speaking(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> ProviderSpeakingEvaluation:
        try:
            content = await self._generate_json(
                system_prompt,
                user_prompt,
                GEMINI_SPEAKING_EVALUATION_SCHEMA,
            )
            return ProviderSpeakingEvaluation.model_validate_json(content)
        except (httpx.HTTPError, KeyError, TypeError, ValueError, ValidationError) as exception:
            raise ProviderError("Gemini returned an invalid speaking evaluation.") from exception

    async def synthesize_speech(
        self,
        transcript: str,
        language: str,
        speech_rate: float,
    ) -> tuple[str, str]:
        pace = f"at approximately {speech_rate:.2f} times normal conversational speed"
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "text": transcript,
                            "speech_metadata": {
                                "style": "Speak "
                                f"{pace} in clear {language} English for a language learner."
                            },
                        }
                    ],
                }
            ],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {
                    "voiceConfig": {"voice": self.voice},
                    "languageCode": language,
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
                response_payload = response.json()
                self._capture_usage(response_payload)
                audio_base64, mime_type = self._extract_audio(response_payload)
                decoded_audio = base64.b64decode(audio_base64, validate=True)
                if len(decoded_audio) < 44:
                    raise ValueError("Gemini returned an empty audio file.")
                return audio_base64, mime_type
        except (
            binascii.Error,
            httpx.HTTPError,
            KeyError,
            TypeError,
            ValueError,
        ) as exception:
            raise ProviderError("Gemini returned invalid speech audio.") from exception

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

        return await self._send_json_payload(payload)

    async def _send_json_payload(self, payload: Mapping[str, Any]) -> str:
        async with httpx.AsyncClient(
            timeout=self.timeout_seconds,
            transport=self.transport,
        ) as client:
            response = await self._post_with_retry(client, payload)
            response.raise_for_status()
            response_payload = response.json()
            self._capture_usage(response_payload)
            return self._extract_text(response_payload)

    def _capture_usage(self, payload: Mapping[str, Any]) -> None:
        usage = payload.get("usageMetadata") or payload.get("usage_metadata") or {}
        if not isinstance(usage, Mapping):
            self._usage.set({})
            return
        self._usage.set({
            "input_tokens": self._optional_int(usage.get("promptTokenCount")),
            "output_tokens": self._optional_int(usage.get("candidatesTokenCount")),
            "thinking_tokens": self._optional_int(usage.get("thoughtsTokenCount")),
            "cached_tokens": self._optional_int(usage.get("cachedContentTokenCount")),
            "total_tokens": self._optional_int(usage.get("totalTokenCount")),
        })

    @staticmethod
    def _optional_int(value: Any) -> int | None:
        return int(value) if isinstance(value, (int, float)) and value >= 0 else None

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

    @staticmethod
    def _extract_audio(payload: Mapping[str, Any]) -> tuple[str, str]:
        parts = payload["candidates"][0]["content"]["parts"]
        for part in parts:
            inline_data = part.get("inlineData") or part.get("inline_data")
            if inline_data and inline_data.get("data"):
                return (
                    str(inline_data["data"]),
                    str(inline_data.get("mimeType") or inline_data.get("mime_type") or "audio/wav"),
                )
        raise ValueError("Gemini returned no audio content.")
