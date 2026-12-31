"""
===============================================================================
STANDARDS-COMPLIANT GITHUB MCP SERVER (Official `mcp` v2 `MCPServer`)
===============================================================================
This module defines DocChat AI's built-in **GitHub MCP Server** using the
official Python Model Context Protocol SDK (`mcp.server.mcpserver.MCPServer`).

Dual-Use Design:
1. **In-Process inside DocChat AI's `MCPHub`**: Zero subprocess overhead while
   executing the exact MCP tool schemas and tool handlers!
2. **Standalone External MCP Server**: Launch `uv run python backend/mcp_github_server.py`
   over `stdio` or `streamable-http` to connect the EXACT same GitHub MCP server
   to Cursor, Claude Desktop, VS Code, or any other MCP client!
===============================================================================
"""

from __future__ import annotations

import json
from collections import defaultdict
from contextvars import ContextVar

from mcp.server.mcpserver import MCPServer

from app.mcp.github_client import GitHubRepoClient

# Per-async-task GitHub PAT override (passed securely from user's server config or request;
# never exposed to LLM arguments or echoed in tool responses!).
_github_token_ctx: ContextVar[str | None] = ContextVar("docchat_github_token", default=None)


def set_github_request_token(token: str | None):
    """Bind a per-request GitHub PAT into async context for the active tool call."""
    return _github_token_ctx.set((token or "").strip() or None)


def reset_github_request_token(ctx_token) -> None:
    """Restore previous GitHub PAT context after a tool call finishes."""
    _github_token_ctx.reset(ctx_token)


def build_github_mcp_server(client: GitHubRepoClient) -> MCPServer:
    """Create and configure the official MCPServer exposing GitHub repository tools."""
    server = MCPServer(
        name="docchat-github",
        instructions=(
            "Read, inspect, search, and understand public or private GitHub repositories "
            "(any branch, directory, or source file) using fast 1-request archive loading."
        ),
    )

    @server.tool(
        name="github_repo_overview",
        description=(
            "Inspect a GitHub repository (URL or 'owner/repo') to get its description, "
            "default branch, language breakdown, top-level directory map, and README."
        ),
    )
    async def github_repo_overview(repo_url: str, ref: str = "") -> str:
        token = _github_token_ctx.get()
        snapshot, from_cache = await client.load_repo(
            repo_url,
            ref=ref or None,
            github_token=token,
        )
        dirs: dict[str, int] = defaultdict(int)
        for p in snapshot.ordered_paths:
            top = p.split("/", 1)[0] if "/" in p else "(root)"
            dirs[top] += 1

        top_dirs = sorted(dirs.items(), key=lambda item: (-item[1], item[0]))[:25]
        sample_files = snapshot.ordered_paths[:45]
        payload = {
            "repo": snapshot.full_name,
            "ref": snapshot.ref,
            "html_url": snapshot.html_url,
            "description": snapshot.description,
            "total_readable_files": len(snapshot.ordered_paths),
            "skipped_binary_or_vendor_files": snapshot.skipped_files,
            "total_lines": snapshot.total_lines,
            "languages": snapshot.languages,
            "top_directories": [{"directory": d, "file_count": c} for d, c in top_dirs],
            "sample_files": sample_files,
            "readme_preview": snapshot.readme_preview[:2400],
            "cached": from_cache,
        }
        return json.dumps(payload, indent=2)

    @server.tool(
        name="github_list_files",
        description=(
            "List readable source, config, and documentation files in a GitHub repository "
            "with line counts and languages. Supports filtering by path_prefix or language."
        ),
    )
    async def github_list_files(
        repo_url: str,
        ref: str = "",
        path_prefix: str = "",
        language: str = "",
        limit: int = 200,
    ) -> str:
        token = _github_token_ctx.get()
        snapshot, _ = await client.load_repo(
            repo_url,
            ref=ref or None,
            github_token=token,
        )
        prefix = path_prefix.strip().lstrip("./").replace("\\", "/").lower()
        lang_filter = language.strip().lower()
        safe_limit = max(1, min(int(limit), 500))

        matched: list[dict[str, object]] = []
        for path in snapshot.ordered_paths:
            if prefix and not path.lower().startswith(prefix):
                continue
            f = snapshot.files[path]
            if lang_filter and lang_filter not in f.language.lower():
                continue
            matched.append(
                {
                    "path": f.path,
                    "language": f.language,
                    "lines": f.line_count,
                    "bytes": f.size_bytes,
                    "url": f.blob_url,
                }
            )
            if len(matched) >= safe_limit:
                break

        return json.dumps(
            {
                "repo": snapshot.full_name,
                "ref": snapshot.ref,
                "total_repo_files": len(snapshot.ordered_paths),
                "returned_files": len(matched),
                "files": matched,
            },
            indent=2,
        )

    @server.tool(
        name="github_read_file",
        description=(
            "Read exact numbered source code lines of any file inside a GitHub repository. "
            "Use start_line and end_line to paginate large files."
        ),
    )
    async def github_read_file(
        repo_url: str,
        file_path: str,
        ref: str = "",
        start_line: int = 1,
        end_line: int = 350,
    ) -> str:
        token = _github_token_ctx.get()
        snapshot, _ = await client.load_repo(
            repo_url,
            ref=ref or None,
            github_token=token,
        )
        f = client.resolve_file(snapshot, file_path)
        lines = f.content.splitlines()
        total = len(lines)
        s = max(1, int(start_line))
        e = min(total, max(s, int(end_line)))
        numbered = "\n".join(f"{idx}: {lines[idx - 1]}" for idx in range(s, e + 1))
        header = (
            f"FILE: {f.path} ({f.language}, lines {s}-{e} of {total})\n"
            f"URL: {f.blob_url}\n"
            f"{'-' * 60}\n"
        )
        suffix = (
            f"\n... [{total - e} more lines available; call github_read_file with start_line={e + 1}]"
            if e < total
            else ""
        )
        return header + numbered + suffix

    @server.tool(
        name="github_search_code",
        description=(
            "Search for a symbol, function, class, route, import, or text/regex pattern "
            "across all source files in a GitHub repository. Returns matching file paths, "
            "line numbers, URLs, and surrounding code snippets."
        ),
    )
    async def github_search_code(
        repo_url: str,
        query: str,
        ref: str = "",
        path_prefix: str = "",
        max_matches: int = 25,
    ) -> str:
        token = _github_token_ctx.get()
        snapshot, _ = await client.load_repo(
            repo_url,
            ref=ref or None,
            github_token=token,
        )
        safe_max = max(1, min(int(max_matches), 60))
        matches = client.search_in_repo(
            snapshot,
            query,
            path_prefix=path_prefix,
            max_matches=safe_max,
        )
        return json.dumps(
            {
                "repo": snapshot.full_name,
                "ref": snapshot.ref,
                "query": query,
                "match_count": len(matches),
                "matches": matches,
            },
            indent=2,
        )

    @server.tool(
        name="github_directory_summary",
        description=(
            "Summarize all directories in a GitHub repository with their files, languages, "
            "and total line counts to help map out architecture or explain every file."
        ),
    )
    async def github_directory_summary(
        repo_url: str,
        directory: str = "",
        ref: str = "",
    ) -> str:
        token = _github_token_ctx.get()
        snapshot, _ = await client.load_repo(
            repo_url,
            ref=ref or None,
            github_token=token,
        )
        dir_filter = directory.strip().lstrip("./").rstrip("/").replace("\\", "/").lower()
        grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
        for path in snapshot.ordered_paths:
            f = snapshot.files[path]
            d = f.directory or "(root)"
            if dir_filter and not (d.lower() == dir_filter or d.lower().startswith(f"{dir_filter}/")):
                continue
            grouped[d].append(
                {
                    "file": f.filename,
                    "path": f.path,
                    "language": f.language,
                    "lines": f.line_count,
                }
            )

        summary = [
            {
                "directory": d,
                "file_count": len(items),
                "total_lines": sum(int(i["lines"]) for i in items),
                "files": items,
            }
            for d, items in sorted(grouped.items())
        ]
        return json.dumps(
            {
                "repo": snapshot.full_name,
                "ref": snapshot.ref,
                "directories": summary[:60],
            },
            indent=2,
        )

    return server
