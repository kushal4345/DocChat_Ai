"""
===============================================================================
UNIVERSAL MCP HUB & GITHUB REPOSITORY EXPLORER API ROUTES (`/api/mcp/...`)
===============================================================================
Exposes two clean surfaces:
1. **Universal Pluggable MCP Server Hub**:
   - `GET    /api/mcp/servers`              -> List built-in + custom MCP servers
   - `POST   /api/mcp/servers`              -> Connect ANY external MCP server (HTTP/SSE/Stdio)
   - `PATCH  /api/mcp/servers/{server_id}`  -> Update credentials/config or toggle enabled
   - `DELETE /api/mcp/servers/{server_id}`  -> Remove custom MCP server
   - `POST   /api/mcp/servers/{server_id}/test` -> Reconnect & discover tools via `list_tools()`
   - `POST   /api/mcp/servers/{server_id}/call` -> Directly invoke any discovered tool

2. **GitHub Repository Explorer & Explain-Every-File Engine**:
   - `POST   /api/mcp/github/inspect`            -> 1-request tarball tree + languages + README
   - `POST   /api/mcp/github/file`               -> Numbered source code + optional deep AI explanation
   - `POST   /api/mcp/github/explain-repo`       -> Batched Map-Reduce: explain EVERY file + architecture
   - `POST   /api/mcp/github/explain-repo/stream`-> Live SSE stream of per-file explanations
   - `POST   /api/mcp/github/index`              -> One-click RAG indexing into Qdrant + BM25 + Neon
===============================================================================
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse

from app.api.deps import ServiceContainer, get_container
from app.core.auth import get_current_user_or_none
from app.models.schemas import (
    CreateMCPServerRequest,
    DiagnoseFileIssueRequest,
    DiagnoseFileIssueResponse,
    DispatchFileIssueRequest,
    DispatchFileIssueResponse,
    GitHubExplainRepoRequest,
    GitHubExplainRepoResponse,
    GitHubFileReadRequest,
    GitHubFileReadResponse,
    GitHubIndexRepoRequest,
    GitHubIndexRepoResponse,
    GitHubInspectRequest,
    GitHubRepoOverviewResponse,
    MCPServerPublic,
    MCPToolCallRequest,
    MCPToolCallResponse,
    UpdateMCPServerRequest,
    UserRecord,
)

router = APIRouter(prefix="/api/mcp", tags=["MCP Connectors & GitHub Repos"])


def _sse_frame(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


# =============================================================================
# 1. Universal Pluggable MCP Server Hub Routes
# =============================================================================


@router.get("/servers", response_model=list[MCPServerPublic])
async def list_mcp_servers(
    container: ServiceContainer = Depends(get_container),  # noqa: B008
    current_user: UserRecord | None = Depends(get_current_user_or_none),  # noqa: B008
) -> list[MCPServerPublic]:
    owner_id = current_user.user_id if current_user else None
    return await container.mcp_hub.list_servers(owner_id=owner_id)


@router.post("/servers", response_model=MCPServerPublic, status_code=status.HTTP_201_CREATED)
async def add_mcp_server(
    request: CreateMCPServerRequest,
    container: ServiceContainer = Depends(get_container),  # noqa: B008
    current_user: UserRecord | None = Depends(get_current_user_or_none),  # noqa: B008
) -> MCPServerPublic:
    owner_id = current_user.user_id if current_user else None
    try:
        return await container.mcp_hub.add_server(request, owner_id=owner_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.patch("/servers/{server_id}", response_model=MCPServerPublic)
async def update_mcp_server(
    server_id: str,
    request: UpdateMCPServerRequest,
    container: ServiceContainer = Depends(get_container),  # noqa: B008
    current_user: UserRecord | None = Depends(get_current_user_or_none),  # noqa: B008
) -> MCPServerPublic:
    owner_id = current_user.user_id if current_user else None
    try:
        return await container.mcp_hub.update_server(server_id, request, owner_id=owner_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.delete("/servers/{server_id}")
async def delete_mcp_server(
    server_id: str,
    container: ServiceContainer = Depends(get_container),  # noqa: B008
    current_user: UserRecord | None = Depends(get_current_user_or_none),  # noqa: B008
) -> dict[str, Any]:
    owner_id = current_user.user_id if current_user else None
    try:
        deleted = await container.mcp_hub.delete_server(server_id, owner_id=owner_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="MCP server not found.")
    return {"deleted": True, "server_id": server_id}


@router.post("/servers/{server_id}/test", response_model=MCPServerPublic)
async def test_mcp_server(
    server_id: str,
    container: ServiceContainer = Depends(get_container),  # noqa: B008
    current_user: UserRecord | None = Depends(get_current_user_or_none),  # noqa: B008
) -> MCPServerPublic:
    owner_id = current_user.user_id if current_user else None
    try:
        return await container.mcp_hub.test_and_refresh_server(server_id, owner_id=owner_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/servers/{server_id}/call", response_model=MCPToolCallResponse)
async def call_mcp_tool(
    server_id: str,
    request: MCPToolCallRequest,
    container: ServiceContainer = Depends(get_container),  # noqa: B008
    current_user: UserRecord | None = Depends(get_current_user_or_none),  # noqa: B008
) -> MCPToolCallResponse:
    owner_id = current_user.user_id if current_user else None
    try:
        return await container.mcp_hub.call_tool(
            server_id=server_id,
            tool_name=request.tool_name,
            arguments=request.arguments,
            owner_id=owner_id,
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


# =============================================================================
# 2. GitHub Repository Explorer, Explain-Every-File & RAG Indexing Routes
# =============================================================================


@router.post("/github/inspect", response_model=GitHubRepoOverviewResponse)
async def inspect_github_repo(
    request: GitHubInspectRequest,
    container: ServiceContainer = Depends(get_container),  # noqa: B008
    current_user: UserRecord | None = Depends(get_current_user_or_none),  # noqa: B008
) -> GitHubRepoOverviewResponse:
    owner_id = current_user.user_id if current_user else None
    token = await container.mcp_hub.get_user_github_token(
        owner_id=owner_id,
        request_token=request.github_token,
    )
    try:
        snapshot, from_cache = await container.github_client.load_repo(
            request.repo_url,
            ref=request.ref,
            github_token=token,
            force_refresh=request.force_refresh,
        )
        return container.github_client.build_overview_response(snapshot, from_cache=from_cache)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/github/file", response_model=GitHubFileReadResponse)
async def read_github_file(
    request: GitHubFileReadRequest,
    container: ServiceContainer = Depends(get_container),  # noqa: B008
    current_user: UserRecord | None = Depends(get_current_user_or_none),  # noqa: B008
) -> GitHubFileReadResponse:
    owner_id = current_user.user_id if current_user else None
    token = await container.mcp_hub.get_user_github_token(
        owner_id=owner_id,
        request_token=request.github_token,
    )
    try:
        return await container.repo_explainer.read_and_explain_file(
            repo_url=request.repo_url,
            file_path=request.file_path,
            ref=request.ref,
            github_token=token,
            start_line=request.start_line,
            end_line=request.end_line,
            explain=request.explain,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/github/explain-repo", response_model=GitHubExplainRepoResponse)
async def explain_github_repo(
    request: GitHubExplainRepoRequest,
    container: ServiceContainer = Depends(get_container),  # noqa: B008
    current_user: UserRecord | None = Depends(get_current_user_or_none),  # noqa: B008
) -> GitHubExplainRepoResponse:
    owner_id = current_user.user_id if current_user else None
    token = await container.mcp_hub.get_user_github_token(
        owner_id=owner_id,
        request_token=request.github_token,
    )
    try:
        return await container.repo_explainer.explain_repository(
            repo_url=request.repo_url,
            ref=request.ref,
            github_token=token,
            path_prefix=request.path_prefix,
            max_files=request.max_files,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/github/explain-repo/stream")
async def explain_github_repo_stream(
    request: GitHubExplainRepoRequest,
    container: ServiceContainer = Depends(get_container),  # noqa: B008
    current_user: UserRecord | None = Depends(get_current_user_or_none),  # noqa: B008
) -> StreamingResponse:
    owner_id = current_user.user_id if current_user else None
    token = await container.mcp_hub.get_user_github_token(
        owner_id=owner_id,
        request_token=request.github_token,
    )

    async def _gen() -> AsyncIterator[str]:
        try:
            async for evt in container.repo_explainer.explain_repository_stream(
                repo_url=request.repo_url,
                ref=request.ref,
                github_token=token,
                path_prefix=request.path_prefix,
                max_files=request.max_files,
            ):
                yield _sse_frame(evt["event"], evt["data"])
        except Exception as exc:
            yield _sse_frame("error", {"message": str(exc)})

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/github/index", response_model=GitHubIndexRepoResponse)
async def index_github_repo(
    request: GitHubIndexRepoRequest,
    container: ServiceContainer = Depends(get_container),  # noqa: B008
    current_user: UserRecord | None = Depends(get_current_user_or_none),  # noqa: B008
) -> GitHubIndexRepoResponse:
    owner_id = current_user.user_id if current_user else None
    token = await container.mcp_hub.get_user_github_token(
        owner_id=owner_id,
        request_token=request.github_token,
    )
    try:
        return await container.repo_explainer.index_repository_into_rag(
            repo_url=request.repo_url,
            ref=request.ref,
            github_token=token,
            path_prefix=request.path_prefix,
            max_files=request.max_files,
            force_reindex=request.force_reindex,
            owner_id=owner_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


# =============================================================================
# 3. Direct File Issue Diagnosis & Dispatch to AutoOps AI (or any MCP Server)
# =============================================================================


@router.post("/issues/diagnose", response_model=DiagnoseFileIssueResponse)
async def diagnose_file_issue(
    request: DiagnoseFileIssueRequest,
    container: ServiceContainer = Depends(get_container),  # noqa: B008
    _current_user: UserRecord | None = Depends(get_current_user_or_none),  # noqa: B008
) -> DiagnoseFileIssueResponse:
    """Analyze a code snippet / error note with AI to draft a structured AutoOps issue."""
    return await container.issue_dispatcher.diagnose_file_issue(request)


@router.post("/issues/dispatch", response_model=DispatchFileIssueResponse)
async def dispatch_file_issue(
    request: DispatchFileIssueRequest,
    container: ServiceContainer = Depends(get_container),  # noqa: B008
    current_user: UserRecord | None = Depends(get_current_user_or_none),  # noqa: B008
) -> DispatchFileIssueResponse:
    """Map file error context to AutoOps AI's (or any MCP server's) tool schema and send it."""
    owner_id = current_user.user_id if current_user else None
    try:
        return await container.issue_dispatcher.dispatch_file_issue(request, owner_id=owner_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
