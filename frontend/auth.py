"""Supabase Auth from the frontend (email + password).

The frontend only ever holds the user's own short-lived access token and
refresh token (in the Streamlit session, server-side). It uses the
*publishable* key, which is safe to expose. Passwords go straight to
Supabase; the FinanceRAG backend never sees them.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import httpx

SUPABASE_URL = os.environ.get("SUPABASE_URL", "").rstrip("/")
SUPABASE_PUBLISHABLE_KEY = os.environ.get("SUPABASE_PUBLISHABLE_KEY", "")
AUTH_DISABLED = os.environ.get("AUTH_DISABLED", "false").lower() == "true"


class AuthError(Exception):
    pass


@dataclass
class Session:
    access_token: str
    refresh_token: str
    expires_at: float
    email: str

    @property
    def needs_refresh(self) -> bool:
        return time.time() > self.expires_at - 60


def _client() -> httpx.Client:
    if not SUPABASE_URL or not SUPABASE_PUBLISHABLE_KEY:
        raise AuthError("Login is not configured (SUPABASE_URL / SUPABASE_PUBLISHABLE_KEY missing).")
    return httpx.Client(
        base_url=f"{SUPABASE_URL}/auth/v1",
        headers={"apikey": SUPABASE_PUBLISHABLE_KEY, "Content-Type": "application/json"},
        timeout=15.0,
    )


def _error_message(resp: httpx.Response) -> str:
    try:
        data = resp.json()
    except ValueError:
        return f"Authentication failed ({resp.status_code})."
    if not isinstance(data, dict):
        return f"Authentication failed ({resp.status_code})."
    return data.get("msg") or data.get("error_description") or data.get("message") or "Authentication failed."


def _session_from(data: dict) -> Session:
    return Session(
        access_token=data["access_token"],
        refresh_token=data["refresh_token"],
        expires_at=time.time() + int(data.get("expires_in", 3600)),
        email=(data.get("user") or {}).get("email", ""),
    )


def _post(path: str, **kwargs) -> httpx.Response:  # noqa: ANN003
    try:
        with _client() as c:
            return c.post(path, **kwargs)
    except httpx.HTTPError as exc:
        raise AuthError("Could not reach the login service. Check your connection and try again.") from exc


def sign_in(email: str, password: str) -> Session:
    resp = _post("/token", params={"grant_type": "password"}, json={"email": email, "password": password})
    if resp.status_code != 200:
        raise AuthError(_error_message(resp))
    return _session_from(resp.json())


def sign_up(email: str, password: str) -> Session | None:
    """Returns a session, or None when Supabase requires email confirmation first."""
    resp = _post("/signup", json={"email": email, "password": password})
    if resp.status_code not in (200, 201):
        raise AuthError(_error_message(resp))
    data = resp.json()
    return _session_from(data) if data.get("access_token") else None


def refresh(session: Session) -> Session:
    resp = _post("/token", params={"grant_type": "refresh_token"}, json={"refresh_token": session.refresh_token})
    if resp.status_code != 200:
        raise AuthError("Your session expired. Please log in again.")
    new = _session_from(resp.json())
    new.email = new.email or session.email
    return new


def sign_out(session: Session) -> None:
    try:
        with _client() as c:
            c.post("/logout", headers={"Authorization": f"Bearer {session.access_token}"})
    except (httpx.HTTPError, AuthError):
        pass  # local logout still happens
