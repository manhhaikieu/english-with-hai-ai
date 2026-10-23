from fastapi import FastAPI

from app.api.routes import health, writing
from app.core.config import Settings, get_settings
from app.services.writing_evaluator import WritingEvaluator


def create_app(
    settings: Settings | None = None,
    evaluator: WritingEvaluator | None = None,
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
    application.include_router(health.router)
    application.include_router(writing.router)
    return application


app = create_app()
