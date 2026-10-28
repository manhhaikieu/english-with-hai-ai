from typing import Annotated

from fastapi import Header, HTTPException, Request, status

from app.providers.base import ProviderConfigurationError
from app.providers.factory import create_provider, create_speech_provider
from app.services.activity_generator import ActivityGenerator
from app.services.speaking_service import SpeakingService
from app.services.speech_synthesizer import SpeechSynthesizer
from app.services.vocabulary_ranker import VocabularyRanker
from app.services.writing_evaluator import WritingEvaluator


def get_activity_generator(
    request: Request,
    model: Annotated[str | None, Header(alias="X-AI-Model")] = None,
) -> ActivityGenerator:
    if model is None and request.app.state.activity_generator is not None:
        return request.app.state.activity_generator

    try:
        provider = create_provider(request.app.state.settings, model)
    except ProviderConfigurationError as exception:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exception),
        ) from exception

    service = ActivityGenerator(provider)
    if model is None:
        request.app.state.activity_generator = service
    return service


def get_writing_evaluator(
    request: Request,
    model: Annotated[str | None, Header(alias="X-AI-Model")] = None,
) -> WritingEvaluator:
    if model is None and request.app.state.evaluator is not None:
        return request.app.state.evaluator

    try:
        provider = create_provider(request.app.state.settings, model)
    except ProviderConfigurationError as exception:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exception),
        ) from exception

    service = WritingEvaluator(provider)
    if model is None:
        request.app.state.evaluator = service
    return service


def get_speech_synthesizer(
    request: Request,
    model: Annotated[str | None, Header(alias="X-AI-Model")] = None,
) -> SpeechSynthesizer:
    if model is None and request.app.state.speech_synthesizer is not None:
        return request.app.state.speech_synthesizer

    try:
        provider = create_speech_provider(request.app.state.settings, model)
    except ProviderConfigurationError as exception:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exception),
        ) from exception

    service = SpeechSynthesizer(provider)
    if model is None:
        request.app.state.speech_synthesizer = service
    return service


def get_speaking_service(
    request: Request,
    model: Annotated[str | None, Header(alias="X-AI-Model")] = None,
) -> SpeakingService:
    if model is None and request.app.state.speaking_service is not None:
        return request.app.state.speaking_service

    try:
        provider = create_provider(request.app.state.settings, model)
    except ProviderConfigurationError as exception:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exception),
        ) from exception

    service = SpeakingService(provider)
    if model is None:
        request.app.state.speaking_service = service
    return service


def get_vocabulary_ranker(
    request: Request,
    model: Annotated[str | None, Header(alias="X-AI-Model")] = None,
) -> VocabularyRanker:
    try:
        provider = create_provider(request.app.state.settings, model)
    except ProviderConfigurationError as exception:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exception),
        ) from exception
    return VocabularyRanker(provider)
