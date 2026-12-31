"""
===============================================================================
SMART MCP ISSUE DISPATCHER (Send File Errors Directly to AutoOps AI & Any MCP)
===============================================================================
Allows developers reading any file in DocChat AI's GitHub Repo Explorer to
flag an error (on the whole file or exact selected lines), optionally run an
instant AI root-cause diagnosis, and dispatch a rich structured issue directly
to **AutoOps AI** (or any connected external MCP server such as Linear, Jira,
Sentry, or a custom operations agent).

Key Design Choice — Zero Hardcoded Tool Contracts:
Because external MCP servers like AutoOps AI define their own tool names and
JSON `inputSchema` parameters via `list_tools()`, this dispatcher:
1. Auto-selects the connected AutoOps AI MCP server (or user-selected server)
   and scores its discovered tools to pick the best issue/incident/error tool.
2. Deterministically maps file & error context (`repo_url`, `file_path`,
   `start_line`, `end_line`, `code_snippet`, `blob_url`, `severity`, `title`,
   `error_description`, full Markdown report) onto the tool's real `inputSchema`
   (including enum normalization like `critical -> P0/SEV1/CRITICAL`).
3. Falls back to `fast_llm` structured JSON mapping ONLY for any remaining
   required schema fields not covered by semantic aliases.
4. Supports `dry_run=True` so users can inspect or customize the exact mapped
   MCP JSON payload before dispatching!
===============================================================================
"""

from __future__ import annotations

import json
import re
from typing import Any

from app.core.logging import get_logger
from app.mcp.hub import BUILTIN_GITHUB_ID, MCPHub
from app.models.schemas import (
    DiagnoseFileIssueRequest,
    DiagnoseFileIssueResponse,
    DispatchFileIssueRequest,
    DispatchFileIssueResponse,
    IssueSeverity,
    MCPServerRecord,
    MCPToolDefinition,
)
from app.providers.base import LLMProvider

logger = get_logger(__name__)

_AUTOOPS_SERVER_HINTS = (
    "autoops",
    "autops",
    "auto-ops",
    "auto_ops",
    "ops",
    "incident",
    "triage",
    "remediat",
    "sentry",
    "pagerduty",
    "linear",
    "jira",
)

_ISSUE_TOOL_KEYWORDS: list[tuple[str, int]] = [
    ("incident", 6),
    ("triage", 6),
    ("error", 5),
    ("issue", 5),
    ("bug", 5),
    ("alert", 4),
    ("report", 4),
    ("diagnose", 4),
    ("remediat", 4),
    ("fix", 4),
    ("ticket", 4),
    ("escalate", 4),
    ("create", 3),
    ("submit", 3),
    ("send", 3),
    ("dispatch", 3),
    ("log", 2),
    ("ingest", 2),
    ("analyze", 2),
]

_SEVERITY_ENUM_RANK: dict[IssueSeverity, list[str]] = {
    "critical": ["critical", "p0", "sev0", "sev1", "s0", "s1", "blocker", "urgent", "emergency", "fatal", "1"],
    "high": ["high", "p1", "sev2", "s2", "major", "important", "error", "2"],
    "medium": ["medium", "med", "moderate", "normal", "p2", "sev3", "s3", "warning", "3"],
    "low": ["low", "minor", "p3", "p4", "sev4", "s4", "info", "trivial", "4"],
}


def _norm_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", key.strip().lower()).strip("_")


def _match_enum_value(severity: IssueSeverity, enum_values: list[Any]) -> Any:
    """Match a canonical severity level onto an MCP tool's declared JSON enum."""
    str_candidates = [(v, str(v).strip().lower()) for v in enum_values]
    preferred = _SEVERITY_ENUM_RANK.get(severity, [severity])
    for target in preferred:
        for orig, lowered in str_candidates:
            if lowered == target:
                return orig
    for target in preferred:
        for orig, lowered in str_candidates:
            if target in lowered:
                return orig
    return enum_values[0] if enum_values else severity


def build_markdown_issue_report(req: DispatchFileIssueRequest) -> str:
    """Render a comprehensive, self-contained Markdown incident report for MCP tools."""
    lines: list[str] = [
        f"## {req.title.strip()}",
        "",
        "- **Source**: DocChat AI Repository Explorer",
        f"- **Severity**: `{req.severity.upper()}`",
    ]
    if req.repo_full_name or req.repo_url:
        repo_disp = req.repo_full_name or req.repo_url
        lines.append(f"- **Repository**: `{repo_disp}` (branch `{req.ref or 'main'}`)")
    if req.file_path:
        loc = req.file_path
        if req.start_line:
            loc += (
                f":L{req.start_line}-L{req.end_line}"
                if req.end_line and req.end_line != req.start_line
                else f":L{req.start_line}"
            )
        lines.append(f"- **File Location**: `{loc}`")
    if req.language:
        lines.append(f"- **Language**: `{req.language}`")
    if req.blob_url:
        lines.append(f"- **GitHub Permalink**: {req.blob_url}")

    lines.extend(["", "### Error / Issue Details", req.error_description.strip()])

    if req.code_snippet.strip():
        lang_tag = re.sub(r"[^a-z0-9_+-]+", "", (req.language or "").lower().split()[0])
        lines.extend(
            [
                "",
                "### Relevant Code Snippet",
                f"```{lang_tag}",
                req.code_snippet.strip()[:6000],
                "```",
            ]
        )

    if req.file_explanation and req.file_explanation.strip():
        lines.extend(
            [
                "",
                "### File Context (AI Summary)",
                req.file_explanation.strip()[:2000],
            ]
        )

    return "\n".join(lines).strip()


def score_server_for_issues(server: MCPServerRecord) -> int:
    """Prefer AutoOps AI / incident-triage MCP servers when no explicit server_id is given."""
    if server.is_builtin or server.server_id == BUILTIN_GITHUB_ID:
        return -100
    haystack = f"{server.name} {server.description} {server.url or ''} {server.command or ''}".lower()
    score = 0
    if "autoops" in haystack or "autops" in haystack or "auto-ops" in haystack or "auto_ops" in haystack:
        score += 100
    for hint in _AUTOOPS_SERVER_HINTS:
        if hint in haystack:
            score += 10
    if server.cached_tools:
        score += 5
    return score


def score_tool_for_issues(tool: MCPToolDefinition) -> int:
    """Pick the most relevant error/issue/incident reporting tool exposed by an MCP server."""
    name_l = tool.name.lower()
    desc_l = tool.description.lower()
    score = 0
    for kw, weight in _ISSUE_TOOL_KEYWORDS:
        if kw in name_l:
            score += weight * 2
        elif kw in desc_l:
            score += weight
    # Penalize obviously read-only list/get/search tools when a write/report tool exists
    if name_l.startswith(("list_", "get_", "read_", "search_", "fetch_")):
        score -= 4
    return score


def _coerce_value_for_schema(value: Any, prop_schema: dict[str, Any]) -> Any:
    """Coerce a mapped value cleanly to satisfy a property's JSON Schema type/enum."""
    enum_vals = prop_schema.get("enum")
    if isinstance(enum_vals, list) and enum_vals:
        if isinstance(value, str) and value.lower() in _SEVERITY_ENUM_RANK:
            return _match_enum_value(value.lower(), enum_vals)  # type: ignore[arg-type]
        if value in enum_vals:
            return value
        low = str(value).lower()
        for v in enum_vals:
            if str(v).lower() == low:
                return v
        return enum_vals[0]

    schema_type = prop_schema.get("type")
    if isinstance(schema_type, list):
        non_null = [t for t in schema_type if t != "null"]
        schema_type = non_null[0] if non_null else None

    if schema_type == "integer":
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        try:
            return int(value)
        except (TypeError, ValueError):
            return None
    if schema_type == "number":
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
    if schema_type == "boolean":
        return bool(value)
    if schema_type == "array":
        if isinstance(value, list):
            return value
        if value is None or value == "":
            return []
        return [str(value)]
    if schema_type == "object":
        if isinstance(value, dict):
            return value
        return {"value": value}
    if schema_type == "string":
        if value is None:
            return None
        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False)
        return str(value)
    return value


def map_issue_to_schema_deterministic(
    req: DispatchFileIssueRequest,
    input_schema: dict[str, Any] | None,
) -> dict[str, Any]:
    """
    Map a `DispatchFileIssueRequest` onto ANY MCP tool's JSON `inputSchema`.
    When a tool declares no `properties`, returns a clean standard AutoOps JSON object.
    """
    full_report = build_markdown_issue_report(req)
    schema = input_schema if isinstance(input_schema, dict) else {}
    properties = schema.get("properties")

    owner_name = ""
    short_repo = req.repo_full_name
    if "/" in req.repo_full_name:
        parts = req.repo_full_name.split("/", 1)
        owner_name, short_repo = parts[0], parts[1]

    line_range_str = ""
    if req.start_line:
        line_range_str = (
            f"{req.start_line}-{req.end_line}"
            if req.end_line and req.end_line != req.start_line
            else str(req.start_line)
        )

    location_str = req.file_path
    if req.file_path and line_range_str:
        location_str = f"{req.file_path}:{line_range_str}"

    default_payload: dict[str, Any] = {
        "title": req.title.strip(),
        "severity": req.severity,
        "error_description": req.error_description.strip(),
        "description": full_report,
        "repository": req.repo_full_name,
        "repo_url": req.repo_url,
        "branch": req.ref or "main",
        "file_path": req.file_path,
        "start_line": req.start_line,
        "end_line": req.end_line or req.start_line,
        "blob_url": req.blob_url,
        "language": req.language,
        "code_snippet": req.code_snippet.strip()[:6000] if req.code_snippet else "",
        "source": "docchat_ai",
    }

    if not isinstance(properties, dict) or not properties:
        return {k: v for k, v in default_payload.items() if v is not None and v != ""}

    norm_keys = {_norm_key(k) for k in properties}
    has_dedicated_file_fields = bool(
        norm_keys & {"file_path", "filepath", "file", "path", "code_snippet", "snippet", "code"}
    )

    mapped: dict[str, Any] = {}
    tags_list = [
        t
        for t in ("docchat-ai", req.severity, (req.language or "").lower().split(" ")[0])
        if t
    ]

    for raw_key, prop_meta in properties.items():
        prop_schema = prop_meta if isinstance(prop_meta, dict) else {}
        nk = _norm_key(raw_key)
        desc = str(prop_schema.get("description", "") or "").lower()
        val: Any = None

        if nk in {"title", "summary", "subject", "headline", "issue_title", "incident_title", "name", "alert_name"}:
            val = req.title.strip()
        elif nk in {"severity", "priority", "level", "urgency", "impact", "criticality"}:
            val = req.severity
        elif nk in {
            "error",
            "error_message",
            "error_description",
            "error_details",
            "error_log",
            "stack_trace",
            "stacktrace",
            "traceback",
            "exception",
            "symptom",
            "logs",
            "log",
            "failure",
        }:
            val = req.error_description.strip()
        elif nk in {
            "description",
            "body",
            "details",
            "report",
            "message",
            "content",
            "markdown",
            "prompt",
            "issue",
            "issue_description",
            "incident_description",
            "problem",
            "problem_statement",
            "context",
            "notes",
            "input",
            "query",
            "text",
        }:
            val = req.error_description.strip() if (has_dedicated_file_fields and nk == "message") else full_report
        elif nk in {"repo_url", "repository_url", "github_url", "git_url"}:
            val = req.repo_url or req.blob_url
        elif nk in {"repo_full_name", "repository", "repo", "repo_name", "github_repo"}:
            val = req.repo_full_name or req.repo_url
        elif nk in {"service", "service_name", "project", "project_name", "app", "application", "component"}:
            val = short_repo or req.repo_full_name or "DocChat AI"
        elif nk in {"owner", "org", "organization", "repo_owner"}:
            val = owner_name
        elif nk in {"branch", "ref", "git_ref", "revision", "base_branch"}:
            val = req.ref or "main"
        elif nk in {"file_path", "filepath", "file", "path", "filename", "source_file", "target_file"}:
            val = req.file_path
        elif nk in {"location", "file_location", "source_location"}:
            val = location_str
        elif nk in {"start_line", "line", "line_number", "lineno", "line_no", "line_start"}:
            val = req.start_line
        elif nk in {"end_line", "line_end"}:
            val = req.end_line or req.start_line
        elif nk in {"line_range", "lines"}:
            val = line_range_str
        elif nk in {"code", "code_snippet", "snippet", "source_code", "excerpt", "code_context"}:
            val = req.code_snippet.strip()[:6000] if req.code_snippet else None
        elif nk in {"blob_url", "file_url", "permalink", "url", "link", "source_url", "reference_url"}:
            val = req.blob_url or req.repo_url
        elif nk in {"language", "lang", "programming_language", "runtime"}:
            val = req.language
        elif nk in {"tags", "labels", "categories"}:
            val = tags_list if prop_schema.get("type") == "array" else ", ".join(tags_list)
        elif nk in {"source", "origin", "reporter", "reported_by", "client", "triggered_by"}:
            val = "DocChat AI"
        elif nk in {"metadata", "extra", "payload", "data", "context_data", "attributes"}:
            val = {k: v for k, v in default_payload.items() if v is not None and v != ""}
        else:
            # Secondary semantic matching via the tool property's description text
            if any(w in desc for w in ("stack trace", "error message", "exception", "bug description")):
                val = req.error_description.strip()
            elif any(w in desc for w in ("file path", "path to the file", "source file")):
                val = req.file_path
            elif any(w in desc for w in ("code snippet", "source code")):
                val = req.code_snippet.strip()[:6000] if req.code_snippet else None
            elif "repository" in desc or "github repo" in desc:
                val = req.repo_url if "url" in desc else (req.repo_full_name or req.repo_url)
            elif "severity" in desc or "priority" in desc:
                val = req.severity

        if val is not None and val != "":
            coerced = _coerce_value_for_schema(val, prop_schema)
            if coerced is not None and coerced != "":
                mapped[raw_key] = coerced

    return mapped


class MCPIssueDispatcher:
    """Diagnose file errors with AI and dispatch them to AutoOps AI (or any MCP server)."""

    def __init__(self, *, mcp_hub: MCPHub, fast_llm: LLMProvider) -> None:
        self._mcp_hub = mcp_hub
        self._fast_llm = fast_llm

    async def diagnose_file_issue(
        self, req: DiagnoseFileIssueRequest
    ) -> DiagnoseFileIssueResponse:
        """Analyze selected lines / file snippet + optional user note to draft a sharp issue."""
        loc = req.file_path
        if req.start_line:
            loc += (
                f" (lines {req.start_line}-{req.end_line})"
                if req.end_line and req.end_line != req.start_line
                else f" (line {req.start_line})"
            )

        system_prompt = (
            "You are a senior SRE and software engineer triaging a code issue for AutoOps AI. "
            "Given a source file snippet and optional user error note/stack trace, produce a "
            "concise, actionable incident report as strict JSON with keys:\n"
            '  "title": string (short, specific <= 100 chars),\n'
            '  "severity": "low" | "medium" | "high" | "critical",\n'
            '  "error_description": string (clear description of the bug/error, symptoms, and impact),\n'
            '  "suspected_root_cause": string (concrete line/symbol level root cause),\n'
            '  "suggested_fix": string (concrete remediation steps).\n'
            "Be grounded ONLY in the provided code and error note. Do not fabricate symbols."
        )
        user_prompt = (
            f"Repository: {req.repo_full_name or req.repo_url or 'unknown'} (branch: {req.ref})\n"
            f"File: {loc}\n"
            f"Language: {req.language}\n\n"
            f"User Error Note / Observation:\n{req.user_note.strip() or '(User requested proactive bug/error review of this code section)'}\n\n"
            f"Code Snippet:\n```{req.language.lower()}\n{req.code_snippet[:8000]}\n```"
        )

        try:
            data, _resp = await self._fast_llm.generate_json(
                prompt=user_prompt,
                system_prompt=system_prompt,
                temperature=0.1,
                max_tokens=900,
            )
            raw_sev = str(data.get("severity", "high")).strip().lower()
            sev: IssueSeverity = raw_sev if raw_sev in ("low", "medium", "high", "critical") else "high"  # type: ignore[assignment]
            title = str(data.get("title", "")).strip() or f"Issue in {req.file_path}"
            desc = str(data.get("error_description", "")).strip() or (
                req.user_note.strip() or f"Potential issue detected in {loc}."
            )
            root_cause = str(data.get("suspected_root_cause", "")).strip()
            fix = str(data.get("suggested_fix", "")).strip()
            return DiagnoseFileIssueResponse(
                title=title[:280],
                severity=sev,
                error_description=desc,
                suspected_root_cause=root_cause,
                suggested_fix=fix,
            )
        except Exception as exc:
            logger.warning("diagnose_file_issue_fallback", error=str(exc))
            fallback_title = f"Error in {req.file_path}" + (f" (L{req.start_line})" if req.start_line else "")
            return DiagnoseFileIssueResponse(
                title=fallback_title,
                severity="high",
                error_description=req.user_note.strip() or f"Error encountered while inspecting {loc}.",
                suspected_root_cause="Manual verification required.",
                suggested_fix="Inspect the referenced lines and verify inputs, error handling, and dependencies.",
            )

    async def _fill_missing_required_fields(
        self,
        req: DispatchFileIssueRequest,
        tool: MCPToolDefinition,
        mapped: dict[str, Any],
    ) -> dict[str, Any]:
        schema = tool.input_schema if isinstance(tool.input_schema, dict) else {}
        required = schema.get("required") or []
        properties = schema.get("properties") or {}
        missing = [k for k in required if k not in mapped and k in properties]
        if not missing:
            return mapped

        subset_schema = {
            "required": missing,
            "properties": {k: properties[k] for k in missing},
        }
        full_report = build_markdown_issue_report(req)
        try:
            filled, _resp = await self._fast_llm.generate_json(
                prompt=(
                    f"Tool: {tool.name} ({tool.description})\n"
                    f"Missing Required Schema:\n{json.dumps(subset_schema, indent=2)}\n\n"
                    f"Incident Report:\n{full_report[:4500]}"
                ),
                system_prompt=(
                    "Fill ONLY the missing required JSON fields for an external MCP tool "
                    "using the provided bug/incident report. Return a strict JSON object "
                    "whose keys are the missing field names and whose values match the "
                    "declared types and enums."
                ),
                temperature=0.0,
                max_tokens=600,
            )
            if isinstance(filled, dict):
                for key in missing:
                    if key in filled and filled[key] is not None:
                        coerced = _coerce_value_for_schema(filled[key], properties[key])
                        if coerced is not None:
                            mapped[key] = coerced
        except Exception as exc:
            logger.warning("mcp_issue_llm_schema_fill_failed", tool=tool.name, error=str(exc))

        # Final deterministic safety net for any still-missing required string fields
        for key in missing:
            if key not in mapped:
                p_schema = properties.get(key, {})
                if isinstance(p_schema.get("enum"), list) and p_schema["enum"]:
                    mapped[key] = p_schema["enum"][0]
                elif p_schema.get("type") in (None, "string"):
                    mapped[key] = full_report
                elif p_schema.get("type") == "integer":
                    mapped[key] = req.start_line or 1
                elif p_schema.get("type") == "boolean":
                    mapped[key] = False
                elif p_schema.get("type") == "array":
                    mapped[key] = []
                elif p_schema.get("type") == "object":
                    mapped[key] = {}

        return mapped

    async def dispatch_file_issue(
        self,
        req: DispatchFileIssueRequest,
        *,
        owner_id: str | None = None,
    ) -> DispatchFileIssueResponse:
        """Select AutoOps AI (or chosen MCP server), map issue context to its tool schema, and call it."""
        records = await self._mcp_hub.list_server_records(owner_id=owner_id)
        enabled_external = [
            s for s in records if s.enabled and not s.is_builtin and s.server_id != BUILTIN_GITHUB_ID
        ]

        target_server: MCPServerRecord | None = None
        if req.server_id:
            target_server = next(
                (s for s in records if (BUILTIN_GITHUB_ID if s.is_builtin else s.server_id) == req.server_id),
                None,
            )
            if target_server is None:
                raise KeyError(f"MCP server '{req.server_id}' not found.")
            if not target_server.enabled:
                raise ValueError(f"MCP server '{target_server.name}' is currently disabled.")
        else:
            if not enabled_external:
                raise ValueError(
                    "No external MCP server (such as AutoOps AI) is connected yet. "
                    "Add your AutoOps AI MCP server in Connectors -> MCP Servers first."
                )
            target_server = max(enabled_external, key=score_server_for_issues)

        pub_server_id = BUILTIN_GITHUB_ID if target_server.is_builtin else target_server.server_id
        tools = list(target_server.cached_tools)

        # If tools weren't discovered yet, try refreshing once before giving up
        if not tools and not target_server.is_builtin:
            refreshed = await self._mcp_hub.test_and_refresh_server(pub_server_id, owner_id=owner_id)
            tools = list(refreshed.tools)

        target_tool: MCPToolDefinition | None = None
        if req.tool_name:
            target_tool = next((t for t in tools if t.name == req.tool_name), None)
            if target_tool is None:
                target_tool = MCPToolDefinition(
                    server_id=pub_server_id,
                    server_name=target_server.name,
                    name=req.tool_name,
                    description="",
                    input_schema={},
                )
        else:
            if not tools:
                raise ValueError(
                    f"MCP server '{target_server.name}' has no discovered tools yet. "
                    "Click 'Refresh Tools' in Connectors -> MCP Servers or specify a tool name."
                )
            target_tool = max(tools, key=score_tool_for_issues)

        if req.override_arguments is not None:
            mapped_args = dict(req.override_arguments)
        else:
            mapped_args = map_issue_to_schema_deterministic(req, target_tool.input_schema)
            mapped_args = await self._fill_missing_required_fields(req, target_tool, mapped_args)

        if req.dry_run:
            return DispatchFileIssueResponse(
                dispatched=False,
                server_id=pub_server_id,
                server_name=target_server.name,
                tool_name=target_tool.name,
                mapped_arguments=mapped_args,
                is_error=False,
                content="Dry-run preview ready. Review the mapped MCP payload and click Send to dispatch.",
                duration_ms=0.0,
            )

        call_result = await self._mcp_hub.call_tool(
            server_id=pub_server_id,
            tool_name=target_tool.name,
            arguments=mapped_args,
            owner_id=owner_id,
        )

        logger.info(
            "mcp_issue_dispatched",
            server_id=pub_server_id,
            server_name=target_server.name,
            tool_name=target_tool.name,
            file_path=req.file_path,
            severity=req.severity,
            is_error=call_result.is_error,
            duration_ms=round(call_result.duration_ms, 1),
        )

        return DispatchFileIssueResponse(
            dispatched=True,
            server_id=call_result.server_id,
            server_name=call_result.server_name,
            tool_name=call_result.tool_name,
            mapped_arguments=mapped_args,
            is_error=call_result.is_error,
            content=call_result.content,
            source_url=call_result.source_url,
            duration_ms=call_result.duration_ms,
        )
