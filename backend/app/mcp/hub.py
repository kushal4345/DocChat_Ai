"""
===============================================================================
UNIVERSAL PLUGGABLE MCP HUB (Connect ANY MCP Server: Built-in, HTTP, SSE, Stdio)
===============================================================================
Production Architecture Note:
DocChat AI acts as a **Universal Model Context Protocol (MCP) Host**:
- Out of the box, it includes our built-in official **GitHub MCP Server**
  (`builtin_github`) for 1-request tarball repo inspection, file reading, and
  code search.
- At ANY time, users can register ANY external MCP server (Notion, Linear,
  Slack, Postgres, Google Drive, Jira, Filesystem, custom FastMCP servers, etc.)
  via:
    1. `streamable_http` (modern MCP Streamable HTTP transport)
    2. `sse` (legacy HTTP+SSE MCP transport)
    3. `stdio` (local subprocess MCP server like `npx`/`uvx`/`python`)
- Every server is persisted in Neon PostgreSQL (`docchat_mcp_servers`), tool
  schemas are auto-discovered via standard `list_tools()`, secret headers/env
  are NEVER returned to the browser, and all untrusted tool output is scanned
  by DocChat AI's indirect prompt-injection guardrail before entering the LLM!
===============================================================================
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import os
import re
import socket
import uuid
from typing import Any
from urllib.parse import urlparse

import httpx
from mcp.client.session import ClientSession
from mcp.client.sse import sse_client
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client

from app.core.config import Settings
from app.core.logging import get_logger, measure_ms
from app.guardrails.security import scan_prompt_injection
from app.mcp.github_client import GitHubRepoClient
from app.mcp.github_server import (
    build_github_mcp_server,
    reset_github_request_token,
    set_github_request_token,
)
from app.models.schemas import (
    CreateMCPServerRequest,
    MCPServerPublic,
    MCPServerRecord,
    MCPToolCallResponse,
    MCPToolDefinition,
    UpdateMCPServerRequest,
)
from app.storage.relational_base import RelationalStore

logger = get_logger(__name__)

BUILTIN_GITHUB_ID = "builtin_github"
_CLOUD_METADATA_HOSTS = {
    "169.254.169.254",
    "metadata.google.internal",
    "metadata.goog",
    "100.100.100.200",
}
_URL_IN_TEXT_RE = re.compile(r"https?://[^\s\"'<>)\]]+")
_UNSAFE_CMD_RE = re.compile(r"[;&|`$><\n\r]")


def _extract_source_url(text: str) -> str | None:
    """Pull the first clean URL from an MCP tool result for clickable UI citations."""
    for line in text.splitlines()[:12]:
        if line.startswith("URL:"):
            candidate = line.split("URL:", 1)[1].strip()
            if candidate.startswith(("http://", "https://")):
                return candidate
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            for key in ("html_url", "url", "blob_url", "source_url"):
                val = parsed.get(key)
                if isinstance(val, str) and val.startswith(("http://", "https://")):
                    return val
    except Exception:
        pass
    m = _URL_IN_TEXT_RE.search(text[:1500])
    return m.group(0).rstrip(".,;:") if m else None


def _extract_mcp_result_text(result: Any) -> tuple[str, bool]:
    """Normalize an MCP `CallToolResult` into `(text, is_error)`."""
    is_error = bool(getattr(result, "isError", False))
    content = getattr(result, "content", None)
    parts: list[str] = []
    if isinstance(content, list):
        for item in content:
            text_val = getattr(item, "text", None)
            if isinstance(text_val, str) and text_val:
                parts.append(text_val)
                continue
            resource = getattr(item, "resource", None)
            if resource is not None:
                res_text = getattr(resource, "text", None)
                if isinstance(res_text, str) and res_text:
                    parts.append(res_text)
                    continue
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
    elif content is not None:
        parts.append(str(content))

    structured = getattr(result, "structuredContent", None)
    if not parts and structured is not None:
        try:
            parts.append(json.dumps(structured, indent=2))
        except Exception:
            parts.append(str(structured))

    return "\n".join(parts).strip(), is_error


def _normalize_tool_def(server_id: str, server_name: str, tool_obj: Any) -> MCPToolDefinition:
    """Convert an official MCP SDK `Tool` object into `MCPToolDefinition`."""
    schema = (
        getattr(tool_obj, "inputSchema", None)
        or getattr(tool_obj, "input_schema", None)
        or {}
    )
    if not isinstance(schema, dict):
        try:
            schema = schema.model_dump()
        except Exception:
            schema = {}
    return MCPToolDefinition(
        server_id=server_id,
        server_name=server_name,
        name=str(getattr(tool_obj, "name", "")),
        description=str(getattr(tool_obj, "description", "") or "").strip(),
        input_schema=schema,
    )


class MCPHub:
    """Universal pluggable MCP client & server registry for DocChat AI."""

    def __init__(
        self,
        *,
        settings: Settings,
        db_store: RelationalStore,
        github_client: GitHubRepoClient,
    ) -> None:
        self._settings = settings
        self._db = db_store
        self.github_client = github_client
        self._github_mcp = build_github_mcp_server(github_client)
        self._builtin_github_tools: list[MCPToolDefinition] = []

    async def _get_builtin_github_tools(self) -> list[MCPToolDefinition]:
        if not self._builtin_github_tools:
            raw_tools = await self._github_mcp.list_tools()
            self._builtin_github_tools = [
                _normalize_tool_def(BUILTIN_GITHUB_ID, "GitHub", t) for t in raw_tools
            ]
        return list(self._builtin_github_tools)

    @staticmethod
    def _builtin_override_id(owner_id: str | None) -> str:
        return f"{BUILTIN_GITHUB_ID}:{owner_id}" if owner_id else BUILTIN_GITHUB_ID

    @staticmethod
    def to_public(record: MCPServerRecord) -> MCPServerPublic:
        """Strip secret header/env values before returning server info to clients."""
        header_keys = sorted(record.headers.keys())
        env_keys = sorted(record.env.keys())
        return MCPServerPublic(
            server_id=BUILTIN_GITHUB_ID if record.is_builtin else record.server_id,
            name=record.name,
            description=record.description,
            transport=record.transport,
            url=record.url,
            command=record.command,
            args=list(record.args),
            header_keys=header_keys,
            env_keys=env_keys,
            has_credentials=bool(header_keys or env_keys),
            enabled=record.enabled,
            is_builtin=record.is_builtin,
            tools=list(record.cached_tools),
            status="disabled" if not record.enabled else record.status,
            last_error=record.last_error,
            created_at=record.created_at,
            updated_at=record.updated_at,
        )

    def _validate_url(self, url: str) -> str:
        cleaned = url.strip()
        parsed = urlparse(cleaned)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("MCP server URL must start with http:// or https:// and include a hostname.")
        host = parsed.hostname.lower()
        if host in _CLOUD_METADATA_HOSTS:
            raise ValueError("Blocked unsafe cloud metadata host in MCP server URL.")
        if not self._settings.mcp_allow_private_urls:
            try:
                infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
                for info in infos:
                    ip = ipaddress.ip_address(info[4][0])
                    if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                        raise ValueError(
                            f"Private/local MCP server host '{host}' is disabled by server policy."
                        )
            except ValueError:
                raise
            except OSError:
                pass
        return cleaned

    def _validate_stdio(self, command: str | None) -> str:
        if not self._settings.mcp_allow_stdio:
            raise ValueError(
                "Local stdio MCP servers are disabled on this server (set MCP_ALLOW_STDIO=true to enable)."
            )
        cleaned = (command or "").strip()
        if not cleaned:
            raise ValueError("A command (e.g. 'npx', 'uvx', 'python') is required for stdio MCP servers.")
        if _UNSAFE_CMD_RE.search(cleaned):
            raise ValueError("Command contains disallowed shell characters.")
        return cleaned

    async def _build_builtin_github_record(
        self, owner_id: str | None = None
    ) -> MCPServerRecord:
        override = await self._db.get_mcp_server(self._builtin_override_id(owner_id))
        tools = await self._get_builtin_github_tools()
        if override is not None:
            return override.model_copy(
                update={
                    "is_builtin": True,
                    "transport": "builtin",
                    "cached_tools": tools,
                    "status": "connected" if override.enabled else "disabled",
                }
            )
        default_env = {"GITHUB_TOKEN": self._settings.github_token} if self._settings.github_token else {}
        return MCPServerRecord(
            server_id=BUILTIN_GITHUB_ID,
            owner_id=owner_id,
            name="GitHub",
            description=(
                "Built-in official GitHub MCP Server — inspect public & private repositories, "
                "read any file with line numbers, search code across branches, and explain entire codebases."
            ),
            transport="builtin",
            enabled=True,
            is_builtin=True,
            env=default_env,
            cached_tools=tools,
            status="connected",
        )

    async def list_server_records(
        self, *, owner_id: str | None = None
    ) -> list[MCPServerRecord]:
        """Return all MCP servers for `owner_id` (built-in GitHub + custom persisted servers)."""
        records: list[MCPServerRecord] = []
        if self._settings.mcp_enable_builtin_github:
            records.append(await self._build_builtin_github_record(owner_id=owner_id))

        persisted = await self._db.list_mcp_servers(owner_id=owner_id)
        for srv in persisted:
            if srv.is_builtin or srv.server_id.startswith(f"{BUILTIN_GITHUB_ID}:") or srv.server_id == BUILTIN_GITHUB_ID:
                continue
            records.append(srv)
        return records

    async def list_servers(self, *, owner_id: str | None = None) -> list[MCPServerPublic]:
        records = await self.list_server_records(owner_id=owner_id)
        return [self.to_public(r) for r in records]

    async def get_server_record(
        self, server_id: str, *, owner_id: str | None = None
    ) -> MCPServerRecord | None:
        if server_id == BUILTIN_GITHUB_ID and self._settings.mcp_enable_builtin_github:
            return await self._build_builtin_github_record(owner_id=owner_id)
        rec = await self._db.get_mcp_server(server_id)
        if rec is None:
            return None
        if owner_id is not None and rec.owner_id is not None and rec.owner_id != owner_id:
            return None
        return rec

    async def get_user_github_token(
        self, *, owner_id: str | None = None, request_token: str | None = None
    ) -> str | None:
        """Resolve GitHub PAT priority: explicit request token > user's saved GitHub MCP token > .env default."""
        if request_token and request_token.strip():
            return request_token.strip()
        if self._settings.mcp_enable_builtin_github:
            rec = await self._build_builtin_github_record(owner_id=owner_id)
            tok = rec.env.get("GITHUB_TOKEN") or rec.headers.get("Authorization", "")
            if tok.lower().startswith("bearer "):
                tok = tok[7:]
            elif tok.lower().startswith("token "):
                tok = tok[6:]
            if tok.strip():
                return tok.strip()
        return self._settings.github_token

    async def add_server(
        self,
        req: CreateMCPServerRequest,
        *,
        owner_id: str | None = None,
    ) -> MCPServerPublic:
        """Register ANY external MCP server (streamable_http, sse, or stdio) and optionally discover tools."""
        url: str | None = None
        command: str | None = None
        args: list[str] = []

        if req.transport in ("streamable_http", "sse"):
            if not req.url:
                raise ValueError(f"A server URL is required for '{req.transport}' MCP transport.")
            url = self._validate_url(req.url)
        elif req.transport == "stdio":
            command = self._validate_stdio(req.command)
            args = [str(a) for a in req.args]

        record = MCPServerRecord(
            server_id=f"mcp_{uuid.uuid4().hex[:10]}",
            owner_id=owner_id,
            name=req.name.strip(),
            description=req.description.strip(),
            transport=req.transport,
            url=url,
            command=command,
            args=args,
            headers={k.strip(): v for k, v in req.headers.items() if k.strip() and v != ""},
            env={k.strip(): v for k, v in req.env.items() if k.strip() and v != ""},
            enabled=req.enabled,
            is_builtin=False,
            status="configured" if req.enabled else "disabled",
        )

        if req.discover_tools and req.enabled:
            record = await self._refresh_tools_for_record(record)

        saved = await self._db.create_mcp_server(record)
        logger.info(
            "mcp_server_added",
            server_id=saved.server_id,
            name=saved.name,
            transport=saved.transport,
            tools=len(saved.cached_tools),
            status=saved.status,
        )
        return self.to_public(saved)

    async def update_server(
        self,
        server_id: str,
        req: UpdateMCPServerRequest,
        *,
        owner_id: str | None = None,
    ) -> MCPServerPublic:
        """Update an existing MCP server (including configuring PAT or toggling built-in GitHub)."""
        if server_id == BUILTIN_GITHUB_ID and self._settings.mcp_enable_builtin_github:
            current = await self._build_builtin_github_record(owner_id=owner_id)
            storage_id = self._builtin_override_id(owner_id)
            new_headers = dict(current.headers)
            if req.headers is not None:
                new_headers = {k.strip(): v for k, v in req.headers.items() if k.strip() and v != ""}
            new_env = dict(current.env)
            if req.env is not None:
                new_env = {k.strip(): v for k, v in req.env.items() if k.strip() and v != ""}
            new_enabled = current.enabled if req.enabled is None else req.enabled
            updated = current.model_copy(
                update={
                    "server_id": storage_id,
                    "owner_id": owner_id,
                    "headers": new_headers,
                    "env": new_env,
                    "enabled": new_enabled,
                    "status": "connected" if new_enabled else "disabled",
                    "cached_tools": await self._get_builtin_github_tools(),
                }
            )
            existing_override = await self._db.get_mcp_server(storage_id)
            if existing_override is None:
                saved = await self._db.create_mcp_server(updated)
            else:
                saved = await self._db.update_mcp_server(updated)
            return self.to_public(saved)

        current = await self.get_server_record(server_id, owner_id=owner_id)
        if current is None:
            raise KeyError(f"MCP server '{server_id}' not found.")

        updates: dict[str, Any] = {}
        if req.name is not None:
            updates["name"] = req.name.strip()
        if req.description is not None:
            updates["description"] = req.description.strip()
        if req.url is not None and current.transport in ("streamable_http", "sse"):
            updates["url"] = self._validate_url(req.url)
        if req.command is not None and current.transport == "stdio":
            updates["command"] = self._validate_stdio(req.command)
        if req.args is not None and current.transport == "stdio":
            updates["args"] = [str(a) for a in req.args]
        if req.headers is not None:
            updates["headers"] = {k.strip(): v for k, v in req.headers.items() if k.strip() and v != ""}
        if req.env is not None:
            updates["env"] = {k.strip(): v for k, v in req.env.items() if k.strip() and v != ""}
        if req.enabled is not None:
            updates["enabled"] = req.enabled
            if not req.enabled:
                updates["status"] = "disabled"
            elif current.status == "disabled":
                updates["status"] = "connected" if current.cached_tools else "configured"

        merged = current.model_copy(update=updates)
        saved = await self._db.update_mcp_server(merged)
        return self.to_public(saved)

    async def delete_server(self, server_id: str, *, owner_id: str | None = None) -> bool:
        if server_id == BUILTIN_GITHUB_ID:
            raise ValueError(
                "The built-in GitHub MCP server cannot be deleted, but you can disable it anytime."
            )
        rec = await self.get_server_record(server_id, owner_id=owner_id)
        if rec is None:
            return False
        return await self._db.delete_mcp_server(rec.server_id)

    async def test_and_refresh_server(
        self, server_id: str, *, owner_id: str | None = None
    ) -> MCPServerPublic:
        """Connect to the MCP server, verify handshake, and refresh its discovered tools."""
        rec = await self.get_server_record(server_id, owner_id=owner_id)
        if rec is None:
            raise KeyError(f"MCP server '{server_id}' not found.")

        if rec.is_builtin:
            return self.to_public(rec)

        refreshed = await self._refresh_tools_for_record(rec)
        saved = await self._db.update_mcp_server(refreshed)
        return self.to_public(saved)

    async def _refresh_tools_for_record(self, record: MCPServerRecord) -> MCPServerRecord:
        try:
            tools = await asyncio.wait_for(
                self._discover_external_tools(record),
                timeout=self._settings.mcp_tool_timeout_seconds,
            )
            return record.model_copy(
                update={
                    "cached_tools": tools,
                    "status": "connected" if record.enabled else "disabled",
                    "last_error": None,
                }
            )
        except Exception as exc:
            err_msg = str(exc).strip() or exc.__class__.__name__
            logger.warning(
                "mcp_tool_discovery_failed",
                server_id=record.server_id,
                transport=record.transport,
                error=err_msg,
            )
            return record.model_copy(
                update={
                    "status": "error",
                    "last_error": err_msg[:400],
                }
            )

    async def _discover_external_tools(
        self, record: MCPServerRecord
    ) -> list[MCPToolDefinition]:
        """Connect via official MCP client transport (`streamable_http`, `sse`, or `stdio`) and list tools."""
        if record.transport == "streamable_http":
            assert record.url
            async with httpx.AsyncClient(
                headers=record.headers or None,
                timeout=httpx.Timeout(connect=10.0, read=self._settings.mcp_tool_timeout_seconds, write=10.0, pool=10.0),
            ) as http_client:
                async with streamable_http_client(record.url, http_client=http_client) as (read_s, write_s):
                    async with ClientSession(read_s, write_s) as session:
                        await session.initialize()
                        res = await session.list_tools()
                        return [
                            _normalize_tool_def(record.server_id, record.name, t)
                            for t in getattr(res, "tools", [])
                        ]

        if record.transport == "sse":
            assert record.url
            async with sse_client(
                record.url,
                headers=record.headers or None,
                timeout=10.0,
                sse_read_timeout=self._settings.mcp_tool_timeout_seconds,
            ) as (read_s, write_s):
                async with ClientSession(read_s, write_s) as session:
                    await session.initialize()
                    res = await session.list_tools()
                    return [
                        _normalize_tool_def(record.server_id, record.name, t)
                        for t in getattr(res, "tools", [])
                    ]

        if record.transport == "stdio":
            assert record.command
            merged_env = {**os.environ, **record.env}
            params = StdioServerParameters(
                command=record.command,
                args=list(record.args),
                env=merged_env,
            )
            async with stdio_client(params) as (read_s, write_s):
                async with ClientSession(read_s, write_s) as session:
                    await session.initialize()
                    res = await session.list_tools()
                    return [
                        _normalize_tool_def(record.server_id, record.name, t)
                        for t in getattr(res, "tools", [])
                    ]

        raise ValueError(f"Unsupported MCP transport: {record.transport}")

    async def list_active_tools(
        self,
        *,
        owner_id: str | None = None,
        server_ids: list[str] | None = None,
    ) -> tuple[list[MCPServerRecord], list[MCPToolDefinition]]:
        """Return enabled servers and their flattened tool definitions for agent routing."""
        records = await self.list_server_records(owner_id=owner_id)
        allowed_set = set(server_ids) if server_ids else None
        active_servers: list[MCPServerRecord] = []
        tools: list[MCPToolDefinition] = []
        for srv in records:
            if not srv.enabled:
                continue
            pub_id = BUILTIN_GITHUB_ID if srv.is_builtin else srv.server_id
            if allowed_set is not None and pub_id not in allowed_set:
                continue
            active_servers.append(srv)
            tools.extend(srv.cached_tools)
        return active_servers, tools

    async def call_tool(
        self,
        *,
        server_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        owner_id: str | None = None,
        github_token_override: str | None = None,
    ) -> MCPToolCallResponse:
        """Execute a tool on ANY registered MCP server (built-in or external) with guardrails."""
        rec = await self.get_server_record(server_id, owner_id=owner_id)
        if rec is None:
            raise KeyError(f"MCP server '{server_id}' not found.")
        if not rec.enabled:
            raise ValueError(f"MCP server '{rec.name}' is currently disabled.")

        with measure_ms() as timer:
            try:
                raw_text, is_error = await asyncio.wait_for(
                    self._execute_tool(
                        rec,
                        tool_name=tool_name,
                        arguments=arguments,
                        owner_id=owner_id,
                        github_token_override=github_token_override,
                    ),
                    timeout=self._settings.mcp_tool_timeout_seconds,
                )
            except TimeoutError:
                return MCPToolCallResponse(
                    server_id=BUILTIN_GITHUB_ID if rec.is_builtin else rec.server_id,
                    server_name=rec.name,
                    tool_name=tool_name,
                    is_error=True,
                    content=f"MCP tool '{tool_name}' timed out after {self._settings.mcp_tool_timeout_seconds:.0f}s.",
                    duration_ms=timer.duration_ms,
                )
            except Exception as exc:
                return MCPToolCallResponse(
                    server_id=BUILTIN_GITHUB_ID if rec.is_builtin else rec.server_id,
                    server_name=rec.name,
                    tool_name=tool_name,
                    is_error=True,
                    content=f"MCP tool error ({tool_name}): {exc}",
                    duration_ms=timer.duration_ms,
                )

        # Defense-in-depth: cap size & neutralize indirect prompt injection in external tool output
        max_chars = self._settings.mcp_max_tool_output_chars
        if len(raw_text) > max_chars:
            raw_text = raw_text[:max_chars] + f"\n\n... [truncated at {max_chars} chars]"

        source_url = _extract_source_url(raw_text)
        if self._settings.enable_prompt_injection_guard and raw_text:
            check = scan_prompt_injection(raw_text, neutralize=True)
            if not check.is_safe:
                raw_text = check.sanitized_text

        return MCPToolCallResponse(
            server_id=BUILTIN_GITHUB_ID if rec.is_builtin else rec.server_id,
            server_name=rec.name,
            tool_name=tool_name,
            is_error=is_error,
            content=raw_text,
            duration_ms=timer.duration_ms,
            source_url=source_url,
        )

    async def _execute_tool(
        self,
        rec: MCPServerRecord,
        *,
        tool_name: str,
        arguments: dict[str, Any],
        owner_id: str | None = None,
        github_token_override: str | None = None,
    ) -> tuple[str, bool]:
        if rec.is_builtin and rec.transport == "builtin":
            effective_tok = await self.get_user_github_token(
                owner_id=owner_id,
                request_token=github_token_override,
            )
            ctx_tok = set_github_request_token(effective_tok)
            try:
                result = await self._github_mcp.call_tool(tool_name, dict(arguments or {}))
                return _extract_mcp_result_text(result)
            finally:
                reset_github_request_token(ctx_tok)

        if rec.transport == "streamable_http":
            assert rec.url
            async with httpx.AsyncClient(
                headers=rec.headers or None,
                timeout=httpx.Timeout(connect=10.0, read=self._settings.mcp_tool_timeout_seconds, write=10.0, pool=10.0),
            ) as http_client:
                async with streamable_http_client(rec.url, http_client=http_client) as (read_s, write_s):
                    async with ClientSession(read_s, write_s) as session:
                        await session.initialize()
                        res = await session.call_tool(tool_name, dict(arguments or {}))
                        return _extract_mcp_result_text(res)

        if rec.transport == "sse":
            assert rec.url
            async with sse_client(
                rec.url,
                headers=rec.headers or None,
                timeout=10.0,
                sse_read_timeout=self._settings.mcp_tool_timeout_seconds,
            ) as (read_s, write_s):
                async with ClientSession(read_s, write_s) as session:
                    await session.initialize()
                    res = await session.call_tool(tool_name, dict(arguments or {}))
                    return _extract_mcp_result_text(res)

        if rec.transport == "stdio":
            assert rec.command
            merged_env = {**os.environ, **rec.env}
            params = StdioServerParameters(
                command=rec.command,
                args=list(rec.args),
                env=merged_env,
            )
            async with stdio_client(params) as (read_s, write_s):
                async with ClientSession(read_s, write_s) as session:
                    await session.initialize()
                    res = await session.call_tool(tool_name, dict(arguments or {}))
                    return _extract_mcp_result_text(res)

        raise ValueError(f"Unsupported transport '{rec.transport}'")
