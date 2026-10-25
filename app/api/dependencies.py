from fastapi import HTTPException, Request, status

from app.providers.base import ProviderConfigurationError
from app.providers.factory import create_provider, create_speech_provider
from app.services.activity_generator import ActivityGenerator
from app.services.speaking_service import SpeakingService
from app.services.speech_synthesizer import SpeechSynthesizer
from app.services.writing_evaluator import WritingEvaluator


def get_activity_generator(request: Request) -> ActivityGenerator:
    if request.app.state.activity_generator is not None:
        return request.app.state.activity_generator

    try:
        provider = create_provider(request.app.state.settings)
    except ProviderConfigurationError as exception:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exception),
        ) from exception

    request.app.state.activity_generator = ActivityGenerator(provider)
    return request.app.state.activity_generator


def get_writing_evaluator(request: Request) -> WritingEvaluator:
    if request.app.state.evaluator is not None:
        return request.app.state.evaluator

    try:
        provider = create_provider(request.app.state.settings)
    except ProviderConfigurationError as exception:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exception),
        ) from exception

    request.app.state.evaluator = WritingEvaluator(provider)
    return request.app.state.evaluator


def get_speech_synthesizer(request: Request) -> SpeechSynthesizer:
    if request.app.state.speech_synthesizer is not None:
        return request.app.state.speech_synthesizer

    try:
        provider = create_speech_provider(request.app.state.settings)
    except ProviderConfigurationError as exception:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exception),
        ) from exception

    request.app.state.speech_synthesizer = SpeechSynthesizer(provider)
    return request.app.state.speech_synthesizer


def get_speaking_service(request: Request) -> SpeakingService:
    if request.app.state.speaking_service is not None:
        return request.app.state.speaking_service

    try:
        provider = create_provider(request.app.state.settings)
    except ProviderConfigurationError as exception:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exception),
        ) from exception

    request.app.state.speaking_service = SpeakingService(provider)
    return request.app.state.speaking_service
