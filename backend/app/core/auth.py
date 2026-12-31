"""
===============================================================================
AUTHENTICATION SERVICE (scrypt Password Hashing + JWT + GitHub OAuth + Redis)
===============================================================================
Production Security Architecture:
1. **Memory-Hard Password Hashing (`hashlib.scrypt`)**:
   Uses Python's stdlib OpenSSL `scrypt` (`N=16384, r=8, p=1`) with a unique
   16-byte cryptographic salt per user and constant-time `hmac.compare_digest`
   verification — immune to rainbow tables and timing attacks with zero fragile
   C-wheel dependencies.
2. **Short-Lived JWT Access Tokens + Rotating Refresh Tokens**:
   - Access tokens (60m) authenticate API & SSE requests via `Authorization: Bearer`.
   - Refresh tokens (14d) carry a unique `jti` and rotate on every refresh,
     with immediate revocation stored in Upstash Redis (`docchat:auth:revoked:{jti}`).
3. **GitHub OAuth 2.0 with CSRF State Protection**:
   Stores single-use random `state` tokens in Upstash Redis (10m TTL) before
   redirecting to GitHub and delivers minted JWTs to the SPA via URL fragment
   (`#access_token=...`) so tokens never appear in server access logs.
===============================================================================
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import time
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import jwt
from fastapi import Depends, HTTPException, Request, status

from app.core.config import Settings
from app.models.schemas import (
    AuthResponse,
    LoginRequest,
    SignupRequest,
    UpdateProfileRequest,
    UserPublic,
    UserRecord,
)
from app.storage.redis_store import RedisCacheStore
from app.storage.relational_base import RelationalStore

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32


def hash_password(password: str) -> str:
    """Hash a plaintext password using salted scrypt."""
    salt = secrets.token_bytes(16)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
    )
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt.hex()}${derived.hex()}"


def verify_password(password: str, stored_hash: str | None) -> bool:
    """Verify a password against a stored scrypt hash in constant time."""
    if not stored_hash or not stored_hash.startswith("scrypt$"):
        return False
    parts = stored_hash.split("$")
    if len(parts) != 6:
        return False
    try:
        _, n_str, r_str, p_str, salt_hex, expected_hex = parts
        derived = hashlib.scrypt(
            password.encode("utf-8"),
            salt=bytes.fromhex(salt_hex),
            n=int(n_str),
            r=int(r_str),
            p=int(p_str),
            dklen=len(bytes.fromhex(expected_hex)),
        )
        return hmac.compare_digest(derived.hex(), expected_hex)
    except Exception:
        return False


def validate_email_address(email: str) -> str:
    """Normalize and validate an email address."""
    cleaned = email.strip().lower()
    if not _EMAIL_RE.match(cleaned):
        raise ValueError("Please enter a valid email address.")
    return cleaned


class AuthService:
    """Handles user registration, sign-in, JWT issuance, rotation, and OAuth."""

    def __init__(
        self,
        *,
        settings: Settings,
        db_store: RelationalStore,
        redis_store: RedisCacheStore,
    ) -> None:
        self._settings = settings
        self._db = db_store
        self._redis = redis_store

    @property
    def github_configured(self) -> bool:
        return bool(
            (self._settings.github_client_id or "").strip()
            and (self._settings.github_client_secret or "").strip()
        )

    @staticmethod
    def to_public(user: UserRecord) -> UserPublic:
        return UserPublic(
            user_id=user.user_id,
            email=user.email,
            full_name=user.full_name,
            auth_provider=user.auth_provider,
            avatar_url=user.avatar_url,
            created_at=user.created_at,
        )

    def create_session_tokens(self, user: UserRecord) -> AuthResponse:
        """Issue signed HS256 access & refresh JWTs for `user`."""
        now = datetime.now(UTC)
        access_ttl = timedelta(minutes=self._settings.jwt_access_expire_minutes)
        refresh_ttl = timedelta(days=self._settings.jwt_refresh_expire_days)

        access_payload = {
            "sub": user.user_id,
            "email": user.email,
            "name": user.full_name,
            "type": "access",
            "iat": int(now.timestamp()),
            "exp": int((now + access_ttl).timestamp()),
        }
        refresh_payload = {
            "sub": user.user_id,
            "type": "refresh",
            "jti": uuid.uuid4().hex,
            "iat": int(now.timestamp()),
            "exp": int((now + refresh_ttl).timestamp()),
        }

        access_token = jwt.encode(
            access_payload, self._settings.jwt_access_secret, algorithm="HS256"
        )
        refresh_token = jwt.encode(
            refresh_payload, self._settings.jwt_refresh_secret, algorithm="HS256"
        )
        return AuthResponse(
            access_token=access_token,
            refresh_token=refresh_token,
            token_type="bearer",
            expires_in=int(access_ttl.total_seconds()),
            user=self.to_public(user),
        )

    def decode_access_token(self, token: str) -> dict[str, Any]:
        payload = jwt.decode(
            token, self._settings.jwt_access_secret, algorithms=["HS256"]
        )
        if payload.get("type") != "access" or not payload.get("sub"):
            raise jwt.InvalidTokenError("Invalid access token type.")
        return payload

    def decode_refresh_token(self, token: str) -> dict[str, Any]:
        payload = jwt.decode(
            token, self._settings.jwt_refresh_secret, algorithms=["HS256"]
        )
        if payload.get("type") != "refresh" or not payload.get("sub") or not payload.get("jti"):
            raise jwt.InvalidTokenError("Invalid refresh token type.")
        return payload

    async def signup(self, req: SignupRequest) -> AuthResponse:
        email = validate_email_address(req.email)
        full_name = " ".join(req.full_name.strip().split())
        if len(full_name) < 2:
            raise ValueError("Full name must be at least 2 characters.")

        existing = await self._db.get_user_by_email(email)
        if existing is not None:
            raise LookupError("An account with this email already exists.")

        user = UserRecord(
            user_id=f"usr_{uuid.uuid4().hex[:14]}",
            email=email,
            full_name=full_name,
            password_hash=hash_password(req.password),
            auth_provider="email",
        )
        created = await self._db.create_user(user)
        return self.create_session_tokens(created)

    async def login(self, req: LoginRequest) -> AuthResponse:
        email = validate_email_address(req.email)
        user = await self._db.get_user_by_email(email)
        if user is None or not verify_password(req.password, user.password_hash):
            raise PermissionError("Invalid email or password.")
        return self.create_session_tokens(user)

    async def refresh(self, refresh_token: str) -> AuthResponse:
        try:
            payload = self.decode_refresh_token(refresh_token)
        except jwt.PyJWTError as exc:
            raise PermissionError("Session expired. Please sign in again.") from exc

        jti = str(payload["jti"])
        if await self._redis.is_refresh_token_revoked(jti):
            raise PermissionError("Session has been revoked. Please sign in again.")

        user = await self._db.get_user_by_id(str(payload["sub"]))
        if user is None:
            raise PermissionError("Account no longer exists.")

        # Rotate refresh token by revoking the consumed token's jti
        remaining = max(60, int(payload.get("exp", 0)) - int(time.time()))
        await self._redis.revoke_refresh_token(jti, remaining)
        return self.create_session_tokens(user)

    async def logout(self, refresh_token: str | None) -> None:
        if not refresh_token:
            return
        try:
            payload = self.decode_refresh_token(refresh_token)
            remaining = max(60, int(payload.get("exp", 0)) - int(time.time()))
            await self._redis.revoke_refresh_token(str(payload["jti"]), remaining)
        except jwt.PyJWTError:
            return

    async def get_user_from_access_token(self, token: str) -> UserRecord | None:
        try:
            payload = self.decode_access_token(token)
        except jwt.PyJWTError:
            return None
        return await self._db.get_user_by_id(str(payload["sub"]))

    async def update_profile(
        self, user: UserRecord, req: UpdateProfileRequest
    ) -> UserPublic:
        new_name: str | None = None
        if req.full_name is not None:
            cleaned = " ".join(req.full_name.strip().split())
            if len(cleaned) < 2:
                raise ValueError("Full name must be at least 2 characters.")
            new_name = cleaned

        new_pw_hash: str | None = None
        if req.new_password is not None:
            if user.auth_provider != "email" and not user.password_hash:
                raise ValueError("Password changes are not available for GitHub-only accounts.")
            if not req.current_password or not verify_password(
                req.current_password, user.password_hash
            ):
                raise PermissionError("Current password is incorrect.")
            new_pw_hash = hash_password(req.new_password)

        updated = await self._db.update_user_profile(
            user.user_id,
            full_name=new_name,
            password_hash=new_pw_hash,
        )
        return self.to_public(updated or user)

    async def get_or_create_github_user(
        self,
        *,
        github_id: str,
        email: str,
        full_name: str,
        avatar_url: str | None,
    ) -> AuthResponse:
        existing = await self._db.get_user_by_github_id(github_id)
        if existing is not None:
            updated = await self._db.update_user_profile(
                existing.user_id,
                full_name=full_name or existing.full_name,
                avatar_url=avatar_url or existing.avatar_url,
            )
            return self.create_session_tokens(updated or existing)

        normalized_email = validate_email_address(email)
        by_email = await self._db.get_user_by_email(normalized_email)
        if by_email is not None:
            updated = await self._db.update_user_profile(
                by_email.user_id,
                avatar_url=avatar_url or by_email.avatar_url,
            )
            return self.create_session_tokens(updated or by_email)

        user = UserRecord(
            user_id=f"usr_{uuid.uuid4().hex[:14]}",
            email=normalized_email,
            full_name=(full_name or normalized_email.split("@")[0]).strip()[:100],
            password_hash=None,
            auth_provider="github",
            github_id=github_id,
            avatar_url=avatar_url,
        )
        created = await self._db.create_user(user)
        return self.create_session_tokens(created)


def _extract_bearer_token(request: Request) -> str | None:
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.lower().startswith("bearer "):
        return None
    token = auth_header[7:].strip()
    return token or None


async def require_authenticated_user(request: Request) -> UserRecord:
    """Strictly require a valid Bearer JWT access token (used on `/api/auth/me`)."""
    token = _extract_bearer_token(request)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    container = request.app.state.container
    user = await container.auth.get_user_from_access_token(token)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired access token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


async def get_current_user_or_none(request: Request) -> UserRecord | None:
    """
    Protect workspace routes whenever `settings.require_auth=True` (production/dev).
    Returns `None` ONLY when `require_auth=False` (offline RAG unit test fixtures).
    """
    container = request.app.state.container
    token = _extract_bearer_token(request)
    if token:
        user = await container.auth.get_user_from_access_token(token)
        if user is not None:
            return user
        if container.settings.require_auth:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired access token.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return None

    if container.settings.require_auth:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please sign in to continue.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return None


# Convenience aliases for clean route signatures
RequireUser = Depends(require_authenticated_user)
ActiveUser = Depends(get_current_user_or_none)
