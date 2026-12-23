"""Verifies Supabase Auth access tokens (JWTs) on every request.

Supports both Supabase setups:
  * New projects: asymmetric signing keys (ES256/RS256), verified offline
    against the project's public JWKS (keys cached, refreshed on rotation).
  * Legacy projects: HS256 shared secret (SUPABASE_JWT_SECRET).

The frontend logs the user in with Supabase and sends the access token as
`Authorization: Bearer <token>`. The backend never sees passwords.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from uuid import UUID

import jwt
from fastapi import Request
from jwt import PyJWKClient

from app.core.config import Settings
from app.core.errors import UnauthorizedError
from app.core.logging import user_id_var

logger = logging.getLogger(__name__)

DEMO_USER_ID = UUID("00000000-0000-0000-0000-000000000001")
_ASYMMETRIC_ALGS = ["ES256", "RS256", "EdDSA"]


@dataclass(frozen=True)
class CurrentUser:
    id: UUID
    email: str | None = None


class TokenVerifier:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._issuer = f"{settings.supabase_url.rstrip('/')}/auth/v1" if settings.supabase_url else None
        self._jwks: PyJWKClient | None = None
        if settings.supabase_url:
            self._jwks = PyJWKClient(
                f"{self._issuer}/.well-known/jwks.json", cache_keys=True, lifespan=600
            )

    def verify(self, token: str) -> CurrentUser:
        try:
            header = jwt.get_unverified_header(token)
        except jwt.PyJWTError as exc:
            raise UnauthorizedError("Malformed access token.") from exc

        alg = header.get("alg")
        options = {"require": ["exp", "sub"]}
        decode_kwargs = {"audience": "authenticated", "options": options, "leeway": 30}
        if self._issuer:
            decode_kwargs["issuer"] = self._issuer
        try:
            if alg == "HS256":
                secret = self._settings.supabase_jwt_secret.get_secret_value()
                if not secret:
                    raise UnauthorizedError("HS256 tokens need SUPABASE_JWT_SECRET configured.")
                claims = jwt.decode(token, secret, algorithms=["HS256"], **decode_kwargs)
            elif alg in _ASYMMETRIC_ALGS and self._jwks is not None:
                signing_key = self._jwks.get_signing_key_from_jwt(token)
                claims = jwt.decode(token, signing_key.key, algorithms=_ASYMMETRIC_ALGS, **decode_kwargs)
            else:
                raise UnauthorizedError("Unsupported token algorithm.")
        except jwt.ExpiredSignatureError as exc:
            raise UnauthorizedError("Access token expired. Please log in again.") from exc
        except jwt.PyJWTError as exc:
            raise UnauthorizedError("Invalid access token.") from exc

        if claims.get("role") != "authenticated":
            raise UnauthorizedError("Token is not for a signed-in user.")
        try:
            user_id = UUID(str(claims["sub"]))
        except ValueError as exc:
            raise UnauthorizedError("Invalid subject in token.") from exc
        return CurrentUser(id=user_id, email=claims.get("email"))


def _settings_and_verifier(request: Request) -> tuple[Settings, TokenVerifier]:
    """Settings come from the app (not a global), so tests and multiple apps
    in one process stay isolated. The verifier (with its JWKS cache) is
    created once per app."""
    state = request.app.state
    settings: Settings = state.settings
    verifier = getattr(state, "token_verifier", None)
    if verifier is None:
        verifier = TokenVerifier(settings)
        state.token_verifier = verifier
    return settings, verifier


def get_current_user(request: Request) -> CurrentUser:
    settings, verifier = _settings_and_verifier(request)
    if settings.auth_disabled:
        user = CurrentUser(id=DEMO_USER_ID, email="demo@localhost")
    else:
        header = request.headers.get("authorization", "")
        scheme, _, token = header.partition(" ")
        if scheme.lower() != "bearer" or not token:
            raise UnauthorizedError("Missing bearer token.")
        user = verifier.verify(token.strip())
    user_id_var.set(str(user.id))
    return user
