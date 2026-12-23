"""Frontend auth helpers, tested against a mocked Supabase Auth API."""

from __future__ import annotations

import json
import time

import httpx
import pytest

import auth


def _mock(monkeypatch: pytest.MonkeyPatch, handler) -> list[httpx.Request]:  # noqa: ANN001
    seen: list[httpx.Request] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    monkeypatch.setattr(auth, "SUPABASE_URL", "https://proj.supabase.co")
    monkeypatch.setattr(auth, "SUPABASE_PUBLISHABLE_KEY", "sb_publishable_test")
    real_client = httpx.Client
    monkeypatch.setattr(
        auth, "_client",
        lambda: real_client(base_url="https://proj.supabase.co/auth/v1",
                            headers={"apikey": "sb_publishable_test"}, transport=httpx.MockTransport(wrapped)),
    )
    return seen


def test_sign_in_returns_session(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _mock(monkeypatch, lambda r: httpx.Response(200, json={
        "access_token": "at", "refresh_token": "rt", "expires_in": 3600, "user": {"email": "a@b.com"}}))
    session = auth.sign_in("a@b.com", "password123")
    assert session.access_token == "at" and session.email == "a@b.com" and not session.needs_refresh
    assert seen[0].url.params["grant_type"] == "password"
    assert seen[0].headers["apikey"] == "sb_publishable_test"
    assert json.loads(seen[0].content) == {"email": "a@b.com", "password": "password123"}


def test_sign_in_error_message_is_readable(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock(monkeypatch, lambda r: httpx.Response(400, json={"error_description": "Invalid login credentials"}))
    with pytest.raises(auth.AuthError, match="Invalid login credentials"):
        auth.sign_in("a@b.com", "wrong")


def test_sign_up_requiring_confirmation_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock(monkeypatch, lambda r: httpx.Response(200, json={"id": "u1", "email": "a@b.com"}))
    assert auth.sign_up("a@b.com", "password123") is None


def test_refresh_keeps_email(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock(monkeypatch, lambda r: httpx.Response(200, json={"access_token": "new", "refresh_token": "rt2",
                                                            "expires_in": 3600, "user": {}}))
    old = auth.Session("old", "rt", time.time() - 10, "a@b.com")
    assert old.needs_refresh
    new = auth.refresh(old)
    assert new.access_token == "new" and new.email == "a@b.com"
