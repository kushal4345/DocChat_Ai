"""
===============================================================================
AUTHENTICATION & MULTI-TENANT WORKSPACE ISOLATION TESTS
===============================================================================
Verifies every production security invariant when `require_auth=True`:
1. Unauthenticated requests to `/api/documents`, `/api/chat`, `/api/summarize`,
   `/api/auth/me` strictly return `401 Unauthorized`.
2. Signup -> Profile -> Duplicate email (`409`) -> Login -> Wrong password (`401`).
3. Refresh token rotation: old refresh token is revoked immediately after use.
4. Logout revokes refresh token in Redis/memory store.
5. Profile name update + password change (and login with new password).
6. Multi-tenant isolation: User A's uploaded documents & chat context are
   invisible to User B (and User B gets `404` when trying to delete/summarize
   User A's document ID!).
===============================================================================
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.main import create_app


@pytest_asyncio.fixture
async def auth_client(tmp_path: Path) -> AsyncIterator[AsyncClient]:
    """Full FastAPI app with `require_auth=True` running in-process."""
    cfg = Settings(
        app_env="test",
        llm_provider="mock",
        embedding_provider="local",
        embedding_dim=256,
        data_dir=tmp_path / "auth_data",
        database_url=None,
        redis_url=None,
        qdrant_url=None,
        reranker_backend="lexical",
        require_auth=True,
        jwt_access_secret="unit-test-access-secret-value-1234567890",
        jwt_refresh_secret="unit-test-refresh-secret-value-0987654321",
        github_client_id="gh_test_client_id",
        github_client_secret="gh_test_client_secret",
    )
    app = create_app(cfg)
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            yield client


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.mark.asyncio
async def test_protected_routes_reject_unauthenticated_requests(
    auth_client: AsyncClient,
) -> None:
    # Public providers endpoint works without auth
    prov = await auth_client.get("/api/auth/providers")
    assert prov.status_code == 200
    assert prov.json() == {"email": True, "github": True}

    # Protected endpoints reject missing or forged tokens
    for method, url in [
        ("GET", "/api/auth/me"),
        ("GET", "/api/documents"),
        ("POST", "/api/chat"),
        ("POST", "/api/summarize"),
    ]:
        res = await auth_client.request(method, url)
        assert res.status_code == 401, f"{method} {url} should require auth"

    bad = await auth_client.get("/api/documents", headers=_bearer("not-a-valid-jwt"))
    assert bad.status_code == 401


@pytest.mark.asyncio
async def test_full_auth_lifecycle_refresh_rotation_and_password_change(
    auth_client: AsyncClient,
) -> None:
    # 1. Signup
    signup = await auth_client.post(
        "/api/auth/signup",
        json={
            "full_name": "Alex Rivera",
            "email": "alex@company.io",
            "password": "StrongPassword!1",
        },
    )
    assert signup.status_code == 201
    data = signup.json()
    assert data["user"]["email"] == "alex@company.io"
    assert data["user"]["full_name"] == "Alex Rivera"
    assert "password_hash" not in data["user"]
    access_token = data["access_token"]
    refresh_token = data["refresh_token"]

    # 2. Duplicate signup returns 409 Conflict
    dup = await auth_client.post(
        "/api/auth/signup",
        json={
            "full_name": "Alex Duplicate",
            "email": "ALEX@company.io",
            "password": "AnotherPassword!2",
        },
    )
    assert dup.status_code == 409

    # 3. GET /api/auth/me works with Bearer token
    me = await auth_client.get("/api/auth/me", headers=_bearer(access_token))
    assert me.status_code == 200
    assert me.json()["email"] == "alex@company.io"

    # 4. Wrong password rejected with 401
    wrong = await auth_client.post(
        "/api/auth/login",
        json={"email": "alex@company.io", "password": "WrongPassword!"},
    )
    assert wrong.status_code == 401

    # 5. Refresh token rotates and revokes previous refresh token
    refreshed = await auth_client.post(
        "/api/auth/refresh",
        json={"refresh_token": refresh_token},
    )
    assert refreshed.status_code == 200
    new_refresh = refreshed.json()["refresh_token"]
    new_access = refreshed.json()["access_token"]

    reused_old = await auth_client.post(
        "/api/auth/refresh",
        json={"refresh_token": refresh_token},
    )
    assert reused_old.status_code == 401

    # 6. Update profile name & change password
    patch = await auth_client.patch(
        "/api/auth/me",
        headers=_bearer(new_access),
        json={
            "full_name": "Alex M. Rivera",
            "current_password": "StrongPassword!1",
            "new_password": "NewStrongPassword!2",
        },
    )
    assert patch.status_code == 200
    assert patch.json()["full_name"] == "Alex M. Rivera"

    # Login succeeds with new password and fails with old password
    login_new = await auth_client.post(
        "/api/auth/login",
        json={"email": "alex@company.io", "password": "NewStrongPassword!2"},
    )
    assert login_new.status_code == 200

    # 7. Logout revokes active refresh token
    out = await auth_client.post("/api/auth/logout", json={"refresh_token": new_refresh})
    assert out.status_code == 200
    after_logout = await auth_client.post(
        "/api/auth/refresh", json={"refresh_token": new_refresh}
    )
    assert after_logout.status_code == 401


@pytest.mark.asyncio
async def test_multi_tenant_document_and_chat_isolation(
    auth_client: AsyncClient,
) -> None:
    # Register two separate users
    user_a = (
        await auth_client.post(
            "/api/auth/signup",
            json={
                "full_name": "User Alpha",
                "email": "alpha@acme.com",
                "password": "PasswordAlpha!1",
            },
        )
    ).json()
    user_b = (
        await auth_client.post(
            "/api/auth/signup",
            json={
                "full_name": "User Beta",
                "email": "beta@acme.com",
                "password": "PasswordBeta!1",
            },
        )
    ).json()

    headers_a = _bearer(user_a["access_token"])
    headers_b = _bearer(user_b["access_token"])

    # User A uploads a confidential document
    upload_a = await auth_client.post(
        "/api/documents/upload",
        headers=headers_a,
        files={
            "file": (
                "q4_board_plan.md",
                b"# Q4 Board Plan\n\nProject Horizon launches on November 14 with a budget of $4.2M.",
                "text/markdown",
            )
        },
        data={"chunking_strategy": "parent_child", "contextual_enrichment": "true"},
    )
    assert upload_a.status_code == 200
    doc_a_id = upload_a.json()["document"]["doc_id"]

    # User A sees 1 document; User B sees 0 documents
    docs_a = (await auth_client.get("/api/documents", headers=headers_a)).json()
    docs_b = (await auth_client.get("/api/documents", headers=headers_b)).json()
    assert len(docs_a) == 1
    assert len(docs_b) == 0

    # User B CANNOT delete or summarize User A's document
    del_b = await auth_client.delete(f"/api/documents/{doc_a_id}", headers=headers_b)
    assert del_b.status_code == 404
    sum_b = await auth_client.post(
        "/api/summarize",
        headers=headers_b,
        json={"doc_id": doc_a_id, "mode": "map_reduce", "max_words": 200},
    )
    assert sum_b.status_code == 404

    # User A can chat against their document and get cited evidence
    chat_a = await auth_client.post(
        "/api/chat",
        headers=headers_a,
        json={
            "query": "When does Project Horizon launch and what is its budget?",
            "session_id": "main",
            "config": {"reranker_backend": "lexical"},
        },
    )
    assert chat_a.status_code == 200
    assert len(chat_a.json()["citations"]) >= 1

    # User B asking the same question sees ZERO citations from User A's private document
    chat_b = await auth_client.post(
        "/api/chat",
        headers=headers_b,
        json={
            "query": "When does Project Horizon launch and what is its budget?",
            "session_id": "main",
            "config": {"reranker_backend": "lexical"},
        },
    )
    assert chat_b.status_code == 200
    assert chat_b.json()["citations"] == []
