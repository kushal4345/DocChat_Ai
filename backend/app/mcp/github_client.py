"""
===============================================================================
GITHUB REPOSITORY ARCHIVE ENGINE (1-Request Tarball + TTL Cache + Code Search)
===============================================================================
Production Engineering Note:
Walking a 150-file GitHub repository via individual REST calls wastes 150+ API
requests and immediately trips GitHub's 60 req/hr unauthenticated rate limit.

Instead, `GitHubRepoClient`:
1. Fetches the repository archive in **1 single HTTP request** (API tarball or
   `codeload.github.com` fallback for public repos), supporting private repos
   via an optional GitHub Personal Access Token (`GITHUB_TOKEN` or per-request).
2. Enforces strict archive safety bounds (max download size, TarSlip path guard,
   binary null-byte detection, lockfile/vendor/build directory filtering).
3. Caches parsed text/code files in an in-memory TTL cache so subsequent
   `list_files`, `read_file`, `search_code`, and "Explain Every File" calls
   execute in milliseconds!
===============================================================================
"""

from __future__ import annotations

import asyncio
import io
import re
import tarfile
import time
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

import httpx

from app.core.logging import get_logger
from app.models.schemas import GitHubFileEntry, GitHubRepoOverviewResponse

logger = get_logger(__name__)

_GITHUB_URL_RE = re.compile(
    r"(?:https?://)?(?:www\.)?github\.com/"
    r"(?P<owner>[A-Za-z0-9_.\-]+)/(?P<repo>[A-Za-z0-9_.\-]+?)"
    r"(?:\.git)?"
    r"(?:/(?P<kind>tree|blob)/(?P<ref>[^/\s#?]+)(?:/(?P<subpath>[^\s#?]+))?)?"
    r"(?:[/?#][^\s]*)?(?=$|[\s,.;:)\]>\"'])",
    re.IGNORECASE,
)

_SHORTHAND_REPO_RE = re.compile(
    r"^(?P<owner>[A-Za-z0-9_.\-]+)/(?P<repo>[A-Za-z0-9_.\-]+?)(?:\.git)?$"
)

_SKIP_DIRS = {
    ".git",
    ".github/workflows/__pycache__",
    "node_modules",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "dist",
    "build",
    "out",
    ".next",
    ".nuxt",
    ".svelte-kit",
    ".turbo",
    "coverage",
    "target",
    "vendor",
    ".gradle",
    ".idea",
    ".vs",
    "Pods",
    "bower_components",
    "site-packages",
    "qdrant_storage",
}

_SKIP_FILENAMES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "uv.lock",
    "poetry.lock",
    "cargo.lock",
    "composer.lock",
    "gemfile.lock",
    "bun.lockb",
    "bun.lock",
    ".ds_store",
    "thumbs.db",
}

_SKIP_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".bmp",
    ".ico",
    ".svg",
    ".mp3",
    ".wav",
    ".ogg",
    ".mp4",
    ".webm",
    ".mov",
    ".avi",
    ".pdf",
    ".doc",
    ".docx",
    ".xls",
    ".xlsx",
    ".ppt",
    ".pptx",
    ".zip",
    ".tar",
    ".gz",
    ".tgz",
    ".bz2",
    ".xz",
    ".7z",
    ".rar",
    ".woff",
    ".woff2",
    ".ttf",
    ".otf",
    ".eot",
    ".exe",
    ".dll",
    ".so",
    ".dylib",
    ".bin",
    ".pyc",
    ".pyo",
    ".class",
    ".jar",
    ".war",
    ".o",
    ".a",
    ".sqlite",
    ".db",
    ".parquet",
    ".onnx",
    ".pt",
    ".pth",
    ".safetensors",
    ".map",
}

_EXT_TO_LANGUAGE = {
    ".py": "Python",
    ".pyi": "Python",
    ".ts": "TypeScript",
    ".tsx": "TypeScript (TSX)",
    ".js": "JavaScript",
    ".jsx": "JavaScript (JSX)",
    ".mjs": "JavaScript",
    ".cjs": "JavaScript",
    ".go": "Go",
    ".rs": "Rust",
    ".java": "Java",
    ".kt": "Kotlin",
    ".kts": "Kotlin",
    ".scala": "Scala",
    ".c": "C",
    ".h": "C/C++ Header",
    ".cpp": "C++",
    ".cc": "C++",
    ".cxx": "C++",
    ".hpp": "C++ Header",
    ".cs": "C#",
    ".rb": "Ruby",
    ".php": "PHP",
    ".swift": "Swift",
    ".dart": "Dart",
    ".r": "R",
    ".lua": "Lua",
    ".sql": "SQL",
    ".graphql": "GraphQL",
    ".gql": "GraphQL",
    ".proto": "Protocol Buffers",
    ".html": "HTML",
    ".htm": "HTML",
    ".css": "CSS",
    ".scss": "SCSS",
    ".sass": "Sass",
    ".less": "Less",
    ".vue": "Vue",
    ".svelte": "Svelte",
    ".md": "Markdown",
    ".markdown": "Markdown",
    ".mdx": "MDX",
    ".rst": "reStructuredText",
    ".txt": "Text",
    ".json": "JSON",
    ".jsonc": "JSON",
    ".yaml": "YAML",
    ".yml": "YAML",
    ".toml": "TOML",
    ".ini": "INI",
    ".cfg": "Config",
    ".env.example": "Env Config",
    ".sh": "Shell",
    ".bash": "Shell",
    ".zsh": "Shell",
    ".ps1": "PowerShell",
    ".bat": "Batch",
    ".tf": "Terraform",
    ".hcl": "HCL",
    ".xml": "XML",
    ".prisma": "Prisma",
    ".sol": "Solidity",
}

_NAME_TO_LANGUAGE = {
    "dockerfile": "Dockerfile",
    "makefile": "Makefile",
    "cmakelists.txt": "CMake",
    "procfile": "Procfile",
    "gemfile": "Ruby",
    "rakefile": "Ruby",
    ".gitignore": "Gitignore",
    ".dockerignore": "Dockerignore",
    ".env.example": "Env Config",
}


@dataclass
class ParsedGitHubRef:
    """Normalized owner/repo/ref/subpath parsed from any GitHub URL or shorthand."""

    owner: str
    repo: str
    ref: str | None = None
    subpath: str | None = None

    @property
    def full_name(self) -> str:
        return f"{self.owner}/{self.repo}"

    @property
    def html_url(self) -> str:
        return f"https://github.com/{self.owner}/{self.repo}"


@dataclass
class RepoFileData:
    """One extracted readable file stored in memory inside `CachedRepo`."""

    path: str
    directory: str
    filename: str
    language: str
    size_bytes: int
    line_count: int
    content: str
    blob_url: str


@dataclass
class CachedRepo:
    """Cached full snapshot of a GitHub repository's readable source files."""

    owner: str
    repo: str
    ref: str
    html_url: str
    description: str
    files: dict[str, RepoFileData] = field(default_factory=dict)
    ordered_paths: list[str] = field(default_factory=list)
    skipped_files: int = 0
    total_lines: int = 0
    languages: dict[str, int] = field(default_factory=dict)
    readme_preview: str = ""
    fetched_at: float = field(default_factory=time.time)

    @property
    def full_name(self) -> str:
        return f"{self.owner}/{self.repo}"


def parse_github_url(raw: str) -> ParsedGitHubRef:
    """Parse `https://github.com/owner/repo[/tree|blob/ref/path]` or `owner/repo`."""
    cleaned = raw.strip().strip("<>()[]\"'")
    if not cleaned:
        raise ValueError("GitHub repository URL cannot be empty.")

    m = _GITHUB_URL_RE.search(cleaned)
    if m:
        owner = m.group("owner")
        repo = m.group("repo")
        if repo.endswith(".git"):
            repo = repo[:-4]
        ref = m.group("ref") or None
        subpath = m.group("subpath") or None
        if subpath:
            subpath = subpath.rstrip("/")
        return ParsedGitHubRef(owner=owner, repo=repo, ref=ref, subpath=subpath)

    m2 = _SHORTHAND_REPO_RE.match(cleaned)
    if m2:
        owner = m2.group("owner")
        repo = m2.group("repo")
        if repo.endswith(".git"):
            repo = repo[:-4]
        return ParsedGitHubRef(owner=owner, repo=repo)

    raise ValueError(
        f"Invalid GitHub repository '{raw}'. Expected 'https://github.com/owner/repo' or 'owner/repo'."
    )


def extract_github_urls(text: str) -> list[ParsedGitHubRef]:
    """Extract all GitHub repository references embedded in a user query or message."""
    seen: set[str] = set()
    refs: list[ParsedGitHubRef] = []
    for m in _GITHUB_URL_RE.finditer(text or ""):
        owner = m.group("owner")
        repo = m.group("repo")
        if repo.endswith(".git"):
            repo = repo[:-4]
        key = f"{owner.lower()}/{repo.lower()}"
        if key in seen:
            continue
        seen.add(key)
        refs.append(
            ParsedGitHubRef(
                owner=owner,
                repo=repo,
                ref=m.group("ref") or None,
                subpath=(m.group("subpath") or "").rstrip("/") or None,
            )
        )
    return refs


def detect_language(rel_path: str) -> str:
    """Detect programming/markup language from a repository relative file path."""
    p = PurePosixPath(rel_path)
    name_lower = p.name.lower()
    if name_lower in _NAME_TO_LANGUAGE:
        return _NAME_TO_LANGUAGE[name_lower]
    if name_lower.startswith("dockerfile"):
        return "Dockerfile"
    if name_lower.endswith(".env.example"):
        return "Env Config"
    ext = p.suffix.lower()
    return _EXT_TO_LANGUAGE.get(ext, ext.lstrip(".").upper() if ext else "Text")


def should_skip_path(rel_path: str) -> bool:
    """Return True if a repo file path is build noise, vendor code, or binary asset."""
    parts = [part for part in PurePosixPath(rel_path).parts if part not in ("", ".")]
    if not parts:
        return True
    for part in parts[:-1]:
        if part in _SKIP_DIRS or part.lower() in _SKIP_DIRS:
            return True
    filename = parts[-1].lower()
    if filename in _SKIP_FILENAMES:
        return True
    if filename.endswith((".min.js", ".min.css", ".bundle.js", ".chunk.js")):
        return True
    ext = PurePosixPath(filename).suffix.lower()
    if ext in _SKIP_EXTENSIONS:
        return True
    return False


class GitHubRepoClient:
    """Fast, safe, 1-request tarball GitHub repository reader with TTL caching."""

    def __init__(
        self,
        *,
        default_token: str | None = None,
        cache_ttl_seconds: int = 1800,
        max_repo_mb: int = 50,
        max_single_file_bytes: int = 512 * 1024,
        max_cached_repos: int = 12,
    ) -> None:
        self._default_token = (default_token or "").strip() or None
        self._cache_ttl = cache_ttl_seconds
        self._max_repo_bytes = max_repo_mb * 1024 * 1024
        self._max_file_bytes = max_single_file_bytes
        self._max_cached_repos = max_cached_repos
        self._cache: dict[tuple[str, str, str, bool], CachedRepo] = {}
        self._locks: dict[tuple[str, str, str], asyncio.Lock] = {}

    def _effective_token(self, override: str | None = None) -> str | None:
        tok = (override or "").strip()
        return tok if tok else self._default_token

    def _api_headers(self, token: str | None) -> dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "DocChat-AI-MCP-GitHub/2.0",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def _evict_expired(self) -> None:
        now = time.time()
        expired = [k for k, v in self._cache.items() if now - v.fetched_at > self._cache_ttl]
        for k in expired:
            self._cache.pop(k, None)
        while len(self._cache) > self._max_cached_repos:
            oldest_key = min(self._cache.items(), key=lambda item: item[1].fetched_at)[0]
            self._cache.pop(oldest_key, None)

    async def load_repo(
        self,
        repo_url: str,
        *,
        ref: str | None = None,
        github_token: str | None = None,
        force_refresh: bool = False,
    ) -> tuple[CachedRepo, bool]:
        """
        Load (or return cached) full readable file tree + contents for a GitHub repo.
        Returns `(CachedRepo, from_cache)`.
        """
        parsed = parse_github_url(repo_url)
        requested_ref = (ref or parsed.ref or "").strip() or None
        token = self._effective_token(github_token)
        is_authed = bool(token)

        self._evict_expired()
        cache_key = (
            parsed.owner.lower(),
            parsed.repo.lower(),
            (requested_ref or "HEAD").lower(),
            is_authed,
        )
        if not force_refresh and cache_key in self._cache:
            return self._cache[cache_key], True

        lock_key = (parsed.owner.lower(), parsed.repo.lower(), (requested_ref or "HEAD").lower())
        lock = self._locks.setdefault(lock_key, asyncio.Lock())
        async with lock:
            if not force_refresh and cache_key in self._cache:
                return self._cache[cache_key], True

            repo_snapshot = await self._fetch_and_extract_repo(
                owner=parsed.owner,
                repo=parsed.repo,
                requested_ref=requested_ref,
                token=token,
            )
            self._cache[cache_key] = repo_snapshot
            # Also store under concrete resolved ref so ref=None and ref=main share cache
            resolved_key = (
                parsed.owner.lower(),
                parsed.repo.lower(),
                repo_snapshot.ref.lower(),
                is_authed,
            )
            self._cache[resolved_key] = repo_snapshot
            self._evict_expired()
            return repo_snapshot, False

    async def _fetch_and_extract_repo(
        self,
        *,
        owner: str,
        repo: str,
        requested_ref: str | None,
        token: str | None,
    ) -> CachedRepo:
        """Download repository archive via 1-request tarball API (with codeload fallback)."""
        headers = self._api_headers(token)
        description = ""
        resolved_ref = requested_ref

        timeout = httpx.Timeout(connect=10.0, read=45.0, write=10.0, pool=10.0)
        async with httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=True,
        ) as client:
            # 1. Try lightweight metadata lookup to discover default branch & description
            meta_url = f"https://api.github.com/repos/{owner}/{repo}"
            try:
                meta_resp = await client.get(meta_url, headers=headers)
                if meta_resp.status_code == 200:
                    meta = meta_resp.json()
                    description = str(meta.get("description") or "").strip()
                    if not resolved_ref:
                        resolved_ref = str(meta.get("default_branch") or "main")
                elif meta_resp.status_code == 404:
                    raise ValueError(
                        f"GitHub repository '{owner}/{repo}' was not found. "
                        "If this is a private repository, please provide a GitHub Personal Access Token (PAT)."
                    )
                elif meta_resp.status_code == 401:
                    raise ValueError(
                        "GitHub authentication failed (401). Please check your GitHub Personal Access Token."
                    )
            except ValueError:
                raise
            except Exception as exc:
                logger.warning("github_meta_lookup_failed", repo=f"{owner}/{repo}", error=str(exc))

            # 2. Download tarball (1 single request for ALL files in the repo!)
            tar_bytes, final_ref = await self._download_tarball(
                client=client,
                owner=owner,
                repo=repo,
                resolved_ref=resolved_ref,
                headers=headers,
                has_token=bool(token),
            )

        # 3. Extract safe text/code files in memory (offload CPU tar decompression to thread)
        return await asyncio.to_thread(
            self._parse_tarball_bytes,
            owner=owner,
            repo=repo,
            ref=final_ref,
            description=description,
            tar_bytes=tar_bytes,
        )

    async def _download_tarball(
        self,
        *,
        client: httpx.AsyncClient,
        owner: str,
        repo: str,
        resolved_ref: str | None,
        headers: dict[str, str],
        has_token: bool,
    ) -> tuple[bytes, str]:
        """Try GitHub API tarball first, falling back to codeload for rate-limited public repos."""
        candidate_urls: list[tuple[str, str]] = []
        if resolved_ref:
            candidate_urls.append(
                (f"https://api.github.com/repos/{owner}/{repo}/tarball/{resolved_ref}", resolved_ref)
            )
            if not has_token:
                candidate_urls.append(
                    (f"https://codeload.github.com/{owner}/{repo}/tar.gz/refs/heads/{resolved_ref}", resolved_ref)
                )
        else:
            candidate_urls.append((f"https://api.github.com/repos/{owner}/{repo}/tarball", "main"))
            if not has_token:
                candidate_urls.append(
                    (f"https://codeload.github.com/{owner}/{repo}/tar.gz/refs/heads/main", "main")
                )
                candidate_urls.append(
                    (f"https://codeload.github.com/{owner}/{repo}/tar.gz/refs/heads/master", "master")
                )

        last_error = "Failed to download GitHub repository archive."
        for url, candidate_ref in candidate_urls:
            req_headers = headers if "api.github.com" in url else {"User-Agent": headers["User-Agent"]}
            try:
                async with client.stream("GET", url, headers=req_headers) as resp:
                    if resp.status_code == 404:
                        last_error = (
                            f"Repository '{owner}/{repo}' (ref '{candidate_ref}') not found. "
                            "Check the URL/branch or provide a GitHub PAT if it is private."
                        )
                        continue
                    if resp.status_code == 401:
                        raise ValueError("GitHub token is invalid or expired (401 Unauthorized).")
                    if resp.status_code == 403:
                        last_error = (
                            "GitHub API rate limit or permission error (403). "
                            "Add a GitHub PAT in Connectors -> GitHub MCP for higher limits or private access."
                        )
                        continue
                    if resp.status_code != 200:
                        last_error = f"GitHub returned HTTP {resp.status_code} for {url}"
                        continue

                    buf = bytearray()
                    async for chunk in resp.aiter_bytes(chunk_size=65536):
                        buf.extend(chunk)
                        if len(buf) > self._max_repo_bytes:
                            raise ValueError(
                                f"Repository archive exceeds the {self._max_repo_bytes // (1024 * 1024)} MB safety limit."
                            )
                    if buf:
                        return bytes(buf), candidate_ref
            except ValueError:
                raise
            except Exception as exc:
                last_error = str(exc)

        raise ValueError(last_error)

    def _parse_tarball_bytes(
        self,
        *,
        owner: str,
        repo: str,
        ref: str,
        description: str,
        tar_bytes: bytes,
    ) -> CachedRepo:
        """Parse a downloaded `.tar.gz` archive into a safe in-memory `CachedRepo`."""
        files: dict[str, RepoFileData] = {}
        languages: dict[str, int] = {}
        skipped = 0
        total_lines = 0
        readme_preview = ""

        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                raw_name = member.name.replace("\\", "/").lstrip("/")
                # Strip GitHub's single top-level directory (`owner-repo-sha/...`)
                parts = raw_name.split("/", 1)
                if len(parts) < 2 or not parts[1]:
                    continue
                rel_path = parts[1]
                # Guard against TarSlip path traversal
                if ".." in PurePosixPath(rel_path).parts:
                    skipped += 1
                    continue

                if should_skip_path(rel_path):
                    skipped += 1
                    continue

                if member.size > self._max_file_bytes:
                    skipped += 1
                    continue

                extracted = tf.extractfile(member)
                if extracted is None:
                    skipped += 1
                    continue
                raw_bytes = extracted.read(self._max_file_bytes + 1)
                if len(raw_bytes) > self._max_file_bytes or b"\x00" in raw_bytes[:8192]:
                    skipped += 1
                    continue

                try:
                    text = raw_bytes.decode("utf-8")
                except UnicodeDecodeError:
                    try:
                        text = raw_bytes.decode("latin-1")
                    except Exception:
                        skipped += 1
                        continue

                p = PurePosixPath(rel_path)
                directory = str(p.parent) if str(p.parent) != "." else ""
                lang = detect_language(rel_path)
                line_count = text.count("\n") + (1 if text and not text.endswith("\n") else 0)
                blob_url = f"https://github.com/{owner}/{repo}/blob/{ref}/{rel_path}"

                files[rel_path] = RepoFileData(
                    path=rel_path,
                    directory=directory,
                    filename=p.name,
                    language=lang,
                    size_bytes=len(raw_bytes),
                    line_count=line_count,
                    content=text,
                    blob_url=blob_url,
                )
                languages[lang] = languages.get(lang, 0) + 1
                total_lines += line_count

                if not readme_preview and p.name.lower() in ("readme.md", "readme.rst", "readme.txt", "readme"):
                    readme_preview = text[:3000].strip()

        ordered_paths = sorted(files.keys(), key=lambda x: (x.count("/"), x.lower()))
        sorted_langs = dict(sorted(languages.items(), key=lambda item: item[1], reverse=True))
        return CachedRepo(
            owner=owner,
            repo=repo,
            ref=ref,
            html_url=f"https://github.com/{owner}/{repo}",
            description=description,
            files=files,
            ordered_paths=ordered_paths,
            skipped_files=skipped,
            total_lines=total_lines,
            languages=sorted_langs,
            readme_preview=readme_preview,
        )

    def build_overview_response(
        self, snapshot: CachedRepo, *, from_cache: bool = False
    ) -> GitHubRepoOverviewResponse:
        entries = [
            GitHubFileEntry(
                path=snapshot.files[p].path,
                directory=snapshot.files[p].directory,
                filename=snapshot.files[p].filename,
                language=snapshot.files[p].language,
                size_bytes=snapshot.files[p].size_bytes,
                line_count=snapshot.files[p].line_count,
                blob_url=snapshot.files[p].blob_url,
            )
            for p in snapshot.ordered_paths
        ]
        return GitHubRepoOverviewResponse(
            owner=snapshot.owner,
            repo=snapshot.repo,
            full_name=snapshot.full_name,
            ref=snapshot.ref,
            html_url=snapshot.html_url,
            description=snapshot.description,
            total_files=len(entries),
            skipped_files=snapshot.skipped_files,
            total_lines=snapshot.total_lines,
            languages=snapshot.languages,
            readme_preview=snapshot.readme_preview,
            files=entries,
            from_cache=from_cache,
        )

    def resolve_file(self, snapshot: CachedRepo, file_path: str) -> RepoFileData:
        """Resolve an exact or suffix-matched file path inside `snapshot`."""
        cleaned = file_path.strip().lstrip("./").replace("\\", "/")
        if cleaned in snapshot.files:
            return snapshot.files[cleaned]
        # Case-insensitive exact match
        lower_map = {k.lower(): k for k in snapshot.files}
        if cleaned.lower() in lower_map:
            return snapshot.files[lower_map[cleaned.lower()]]
        # Unique suffix match (e.g. user wrote `orchestrator.py`)
        suffix_matches = [
            k for k in snapshot.ordered_paths if k.lower().endswith(f"/{cleaned.lower()}")
        ]
        if len(suffix_matches) == 1:
            return snapshot.files[suffix_matches[0]]
        if suffix_matches:
            raise FileNotFoundError(
                f"Ambiguous file '{file_path}'. Matches: {', '.join(suffix_matches[:6])}"
            )
        raise FileNotFoundError(
            f"File '{file_path}' not found in {snapshot.full_name}@{snapshot.ref}."
        )

    def search_in_repo(
        self,
        snapshot: CachedRepo,
        query: str,
        *,
        path_prefix: str = "",
        max_matches: int = 30,
    ) -> list[dict[str, Any]]:
        """Fast case-insensitive literal/regex code search across all files in `snapshot`."""
        q = query.strip()
        if not q:
            return []
        prefix = path_prefix.strip().lstrip("./").replace("\\", "/").lower()
        try:
            pattern = re.compile(q, re.IGNORECASE)
        except re.error:
            pattern = re.compile(re.escape(q), re.IGNORECASE)

        matches: list[dict[str, Any]] = []
        for path in snapshot.ordered_paths:
            if prefix and not path.lower().startswith(prefix):
                continue
            f = snapshot.files[path]
            lines = f.content.splitlines()
            for idx, line in enumerate(lines, start=1):
                if pattern.search(line):
                    ctx_start = max(1, idx - 1)
                    ctx_end = min(len(lines), idx + 1)
                    snippet = "\n".join(
                        f"{ln}: {lines[ln - 1][:220]}" for ln in range(ctx_start, ctx_end + 1)
                    )
                    matches.append(
                        {
                            "path": f.path,
                            "language": f.language,
                            "line": idx,
                            "blob_url": f"{f.blob_url}#L{idx}",
                            "snippet": snippet,
                        }
                    )
                    if len(matches) >= max_matches:
                        return matches
        return matches
