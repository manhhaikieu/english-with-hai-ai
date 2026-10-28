from fastapi import FastAPI

from app.api.errors import install_exception_handlers
from app.api.routes import activities, health, speaking, speech, system, vocabulary, writing
from app.core.config import Settings, get_settings
from app.services.activity_generator import ActivityGenerator
from app.services.speaking_service import SpeakingService
from app.services.speech_synthesizer import SpeechSynthesizer
from app.services.writing_evaluator import WritingEvaluator


def create_app(
    settings: Settings | None = None,
    evaluator: WritingEvaluator | None = None,
    activity_generator: ActivityGenerator | None = None,
    speech_synthesizer: SpeechSynthesizer | None = None,
    speaking_service: SpeakingService | None = None,
) -> FastAPI:
    resolved_settings = settings or get_settings()
    application = FastAPI(
        title=resolved_settings.app_name,
        version="0.1.0",
        docs_url="/docs" if resolved_settings.environment != "production" else None,
        redoc_url=None,
    )
    application.state.settings = resolved_settings
    application.state.evaluator = evaluator
    application.state.activity_generator = activity_generator
    application.state.speech_synthesizer = speech_synthesizer
    application.state.speaking_service = speaking_service
    install_exception_handlers(application)
    application.include_router(health.router)
    application.include_router(system.router)
    application.include_router(activities.router)
    application.include_router(speech.router)
    application.include_router(writing.router)
    application.include_router(speaking.router)
    application.include_router(vocabulary.router)
    return application


app = create_app()
