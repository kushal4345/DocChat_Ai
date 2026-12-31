"""
Standalone CLI launcher for DocChat AI's GitHub MCP Server.

Connect from Claude Desktop, Cursor, VS Code, or any MCP-compatible client:
  Stdio (default):
    uv run --directory backend python mcp_github_server.py

  Streamable HTTP:
    uv run --directory backend python mcp_github_server.py --transport streamable-http
"""

from __future__ import annotations

import argparse
import os

from app.core.config import get_settings
from app.mcp.github_client import GitHubRepoClient
from app.mcp.github_server import build_github_mcp_server


def main() -> None:
    parser = argparse.ArgumentParser(description="DocChat AI GitHub MCP Server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http", "sse"],
        default="stdio",
        help="MCP transport protocol (default: stdio)",
    )
    args = parser.parse_args()

    settings = get_settings()
    token = os.environ.get("GITHUB_TOKEN") or settings.github_token
    client = GitHubRepoClient(
        default_token=token,
        cache_ttl_seconds=settings.github_cache_ttl_seconds,
        max_repo_mb=settings.github_max_repo_mb,
    )
    server = build_github_mcp_server(client)
    server.run(transport=args.transport)


if __name__ == "__main__":
    main()
