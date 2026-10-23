import secrets
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.config import Settings

bearer_scheme = HTTPBearer(auto_error=False)


def settings_from_request(request: Request) -> Settings:
    return request.app.state.settings


def verify_internal_api_key(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
    settings: Annotated[Settings, Depends(settings_from_request)],
) -> None:
    expected = settings.internal_api_key.get_secret_value()
    supplied = credentials.credentials if credentials else ""

    if not supplied or not secrets.compare_digest(supplied, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid internal API credentials.",
            headers={"WWW-Authenticate": "Bearer"},
        )
