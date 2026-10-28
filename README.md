# EnglishWithHai AI

Internal FastAPI service that generates four-skill English activities and evaluates
Vietnamese-to-English writing exercises with schema-constrained LLM responses. The Yii
application remains responsible for users, courses, progress, completion rules, and persistence.

## Requirements

- Python 3.15
- [uv](https://docs.astral.sh/uv/)
- A Gemini API key from Google AI Studio

## Local setup

```bash
cp .env.example .env
uv sync
uv run uvicorn app.main:app --reload --host 127.0.0.1 --port 8091
```

API documentation is available at `http://127.0.0.1:8091/docs` outside production.

## Configuration

```text
AI_ENVIRONMENT=development
AI_INTERNAL_API_KEY=replace-with-a-long-random-secret
AI_GEMINI_API_KEY=replace-with-your-gemini-api-key
AI_GEMINI_MODEL=gemini-3.5-flash-lite
AI_GEMINI_TTS_MODEL=gemini-3.8-flash-lite-tts
AI_GEMINI_ALLOWED_MODELS=gemini-3.5-flash-lite,gemini-3.5-flash,gemini-3.1-pro-preview
AI_GEMINI_TTS_ALLOWED_MODELS=gemini-3.8-flash-lite-tts,gemini-3.8-flash-tts,gemini-3.1-flash-tts-preview
AI_GEMINI_TTS_VOICE=Kore
AI_GEMINI_BASE_URL=https://generativelanguage.googleapis.com/v1beta
AI_GEMINI_TIMEOUT_SECONDS=20
AI_GEMINI_MAX_OUTPUT_TOKENS=1200
```

`AI_GEMINI_MAX_OUTPUT_TOKENS` limits the total generated tokens for one evaluation,
including any non-visible reasoning tokens.

The two allowlists control which models an authenticated Yii admin may select at runtime through
the `X-AI-Model` internal header. Keep the default model in its corresponding allowlist. The
capabilities endpoint returns these names but never returns either API key.

Create the key in Google AI Studio and keep it only in the untracked `.env` file. The browser and
the Yii application never receive the Gemini key. `gemini-3.5-flash-lite` is selected for its free
tier and low latency; quotas and data-use terms are controlled by Google.

## Endpoints

- `GET /health/live`
- `GET /health/ready`
- `GET /api/v1/system/capabilities`
- `POST /api/v1/reading/generate`
- `POST /api/v1/reading/evaluate`
- `POST /api/v1/listening/generate`
- `POST /api/v1/listening/speech`
- `POST /api/v1/writing/generate`
- `POST /api/v1/speaking/generate`
- `POST /api/v1/writing/evaluate`
- `POST /api/v1/vocabulary/suggest`

Every `/api/v1` endpoint requires `Authorization: Bearer <AI_INTERNAL_API_KEY>`.

```json
{
  "request_id": "93d4cb7f-f43d-4a54-bec8-c8d8c65f2341",
  "source_text": "Chăm chỉ làm việc là chìa khóa dẫn đến thành công trong sự nghiệp.",
  "reference_answer": "Hard work is the key to success in a professional career.",
  "learner_answer": "Hard work is key to success professional career.",
  "focus_word": "success",
  "level": "B1",
  "locale": "vi-VN"
}
```

The response contains rubric subscores, strengths, targeted improvements, and provider metadata.
It deliberately does not return a complete suggested answer.

## Yii integration

Configure the web application with the same internal secret:

```text
AI_WRITING_ENABLED=true
AI_WRITING_ENDPOINT=http://127.0.0.1:8091/api/v1/writing/evaluate
AI_WRITING_INTERNAL_API_KEY=<same value as AI_INTERNAL_API_KEY>
AI_WRITING_TIMEOUT=15
AI_API_ENABLED=true
AI_API_BASE_URL=http://127.0.0.1:8091
AI_API_INTERNAL_KEY=<same value as AI_INTERNAL_API_KEY>
AI_API_TIMEOUT=30
```

The generic `AI_API_*` settings are used by four-skill activity generation and server-side
vocabulary ranking. During migration,
Yii can reuse the legacy Writing internal key when `AI_API_INTERNAL_KEY` is not set.

Listening speech uses Gemini TTS. Yii stores the returned audio in its private runtime cache and
streams it to authenticated learners, so repeated playback does not call Gemini again. Keep
`AI_GEMINI_TTS_MODEL` and `AI_GEMINI_TTS_VOICE` aligned with the Yii listening-audio settings.

Keep the endpoint on a private network in production. The browser must call Yii; it must never
call this service or an LLM provider directly.

## Quality checks

```bash
uv run ruff check .
uv run pytest --cov=app
```

## Docker

```bash
docker compose up --build
```

## macOS background service

The development service definition is in
`deploy/macos/com.englishwithhai.ai.plist`. Install it in
`~/Library/LaunchAgents` and bootstrap it with `launchctl` to keep FastAPI
running after login. Logs are written to the ignored `runtime/` directory.
