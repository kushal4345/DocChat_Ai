"""
===============================================================================
AUTHENTICATION ROUTES (Email/Password JWT + Refresh Rotation + GitHub OAuth)
===============================================================================
Exposes:
- `GET  /api/auth/providers`        -> Advertise enabled sign-in methods
- `POST /api/auth/signup`           -> Register account in Neon PostgreSQL
- `POST /api/auth/login`            -> Authenticate email + password
- `POST /api/auth/refresh`          -> Rotate refresh token & mint new JWTs
- `POST /api/auth/logout`           -> Revoke refresh token in Upstash Redis
- `GET  /api/auth/me`               -> Current authenticated user profile
- `PATCH /api/auth/me`              -> Update full name and/or password
- `GET  /api/auth/github/start`     -> Begin GitHub OAuth 2.0 flow (CSRF state)
- `GET  /api/auth/github/callback`  -> Exchange code, upsert user, redirect SPA
===============================================================================
"""

from __future__ import annotations

import secrets
from urllib.parse import urlencode

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import RedirectResponse

from app.api.deps import ServiceContainer, get_container
from app.core.auth import require_authenticated_user
from app.models.schemas import (
    AuthProvidersResponse,
    AuthResponse,
    LoginRequest,
    RefreshTokenRequest,
    SignupRequest,
    UpdateProfileRequest,
    UserPublic,
    UserRecord,
)

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


@router.get("/providers", response_model=AuthProvidersResponse)
async def auth_providers(
    container: ServiceContainer = Depends(get_container),  # noqa: B008
) -> AuthProvidersResponse:
    """Return available authentication providers for the sign-in screen."""
    return AuthProvidersResponse(
        email=True,
        github=container.auth.github_configured,
    )


@router.post("/signup", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
async def signup(
    request: SignupRequest,
    container: ServiceContainer = Depends(get_container),  # noqa: B008
) -> AuthResponse:
    """Create a new email/password account and return signed JWT tokens."""
    try:
        return await container.auth.signup(request)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/login", response_model=AuthResponse)
async def login(
    request: LoginRequest,
    container: ServiceContainer = Depends(get_container),  # noqa: B008
) -> AuthResponse:
    """Authenticate an existing email/password account."""
    try:
        return await container.auth.login(request)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from exc


@router.post("/refresh", response_model=AuthResponse)
async def refresh_session(
    request: RefreshTokenRequest,
    container: ServiceContainer = Depends(get_container),  # noqa: B008
) -> AuthResponse:
    """Rotate a valid refresh token and issue a new access/refresh JWT pair."""
    try:
        return await container.auth.refresh(request.refresh_token)
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from exc


@router.post("/logout")
async def logout(
    request: RefreshTokenRequest | None = None,
    container: ServiceContainer = Depends(get_container),  # noqa: B008
) -> dict[str, bool]:
    """Revoke the caller's refresh token in Upstash Redis."""
    await container.auth.logout(request.refresh_token if request else None)
    return {"logged_out": True}


@router.get("/me", response_model=UserPublic)
async def get_me(
    current_user: UserRecord = Depends(require_authenticated_user),  # noqa: B008
    container: ServiceContainer = Depends(get_container),  # noqa: B008
) -> UserPublic:
    """Return the currently authenticated user's profile."""
    return container.auth.to_public(current_user)


@router.patch("/me", response_model=UserPublic)
async def update_me(
    payload: UpdateProfileRequest,
    current_user: UserRecord = Depends(require_authenticated_user),  # noqa: B008
    container: ServiceContainer = Depends(get_container),  # noqa: B008
) -> UserPublic:
    """Update the authenticated user's display name and/or password."""
    try:
        return await container.auth.update_profile(current_user, payload)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc


@router.get("/github/start")
async def github_oauth_start(
    request: Request,
    container: ServiceContainer = Depends(get_container),  # noqa: B008
) -> RedirectResponse:
    """Initiate GitHub OAuth 2.0 login with a Redis-backed CSRF state token."""
    if not container.auth.github_configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="GitHub sign-in is not configured on this server.",
        )

    state = secrets.token_urlsafe(24)
    await container.redis_store.store_oauth_state(state, ttl_seconds=600)

    callback_url = (
        container.settings.github_callback_url
        or str(request.url_for("github_oauth_callback"))
    )
    params = urlencode(
        {
            "client_id": container.settings.github_client_id,
            "redirect_uri": callback_url,
            "scope": "read:user user:email",
            "state": state,
        }
    )
    return RedirectResponse(
        url=f"https://github.com/login/oauth/authorize?{params}",
        status_code=status.HTTP_302_FOUND,
    )


@router.get("/github/callback", name="github_oauth_callback")
async def github_oauth_callback(
    code: str | None = Query(default=None),
    state: str | None = Query(default=None),
    error: str | None = Query(default=None),
    container: ServiceContainer = Depends(get_container),  # noqa: B008
) -> RedirectResponse:
    """Handle GitHub OAuth callback, upsert user in Neon Postgres, and redirect to SPA."""
    frontend_base = (container.settings.frontend_url or "http://localhost:5173").rstrip("/")

    def _error_redirect(msg: str) -> RedirectResponse:
        return RedirectResponse(
            url=f"{frontend_base}/login?{urlencode({'error': msg})}",
            status_code=status.HTTP_302_FOUND,
        )

    if error or not code or not state:
        return _error_redirect("GitHub sign-in was cancelled or incomplete.")

    if not container.auth.github_configured:
        return _error_redirect("GitHub sign-in is not configured.")

    valid_state = await container.redis_store.consume_oauth_state(state)
    if not valid_state:
        return _error_redirect("Sign-in session expired. Please try again.")

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            token_resp = await client.post(
                "https://github.com/login/oauth/access_token",
                headers={"Accept": "application/json"},
                data={
                    "client_id": container.settings.github_client_id,
                    "client_secret": container.settings.github_client_secret,
                    "code": code,
                },
            )
            token_resp.raise_for_status()
            gh_token = token_resp.json().get("access_token")
            if not gh_token:
                return _error_redirect("Failed to verify GitHub authorization code.")

            gh_headers = {
                "Authorization": f"Bearer {gh_token}",
                "Accept": "application/vnd.github+json",
            }
            user_resp = await client.get("https://api.github.com/user", headers=gh_headers)
            user_resp.raise_for_status()
            gh_user = user_resp.json()

            email = gh_user.get("email")
            if not email:
                emails_resp = await client.get(
                    "https://api.github.com/user/emails", headers=gh_headers
                )
                if emails_resp.status_code == 200:
                    emails = emails_resp.json()
                    primary = next(
                        (e["email"] for e in emails if e.get("primary") and e.get("verified")),
                        None,
                    )
                    fallback = next(
                        (e["email"] for e in emails if e.get("verified")),
                        None,
                    )
                    email = primary or fallback

            if not email:
                login_name = gh_user.get("login") or f"gh{gh_user.get('id')}"
                email = f"{login_name}@users.noreply.github.com"

            session = await container.auth.get_or_create_github_user(
                github_id=str(gh_user["id"]),
                email=str(email),
                full_name=str(gh_user.get("name") or gh_user.get("login") or "GitHub User"),
                avatar_url=gh_user.get("avatar_url"),
            )
    except Exception:
        return _error_redirect("Could not complete GitHub sign-in. Please try again.")

    # Deliver tokens in URL fragment (`#`) so they never appear in HTTP server logs
    fragment = urlencode(
        {
            "access_token": session.access_token,
            "refresh_token": session.refresh_token,
        }
    )
    return RedirectResponse(
        url=f"{frontend_base}/auth/callback#{fragment}",
        status_code=status.HTTP_302_FOUND,
    )
