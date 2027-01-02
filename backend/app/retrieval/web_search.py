"""
===============================================================================
CRAG WEB SEARCH & LIVE PAGE SCRAPING SERVICE
(DuckDuckGo + Optional Tavily + Parallel HTML Scraping + Redis Cache + Guardrails)
===============================================================================
RAG Learning Note:
Why does **Corrective RAG (CRAG — Yan et al., 2024)** pair local vector/BM25
search with an opt-in **Web Search** + **Web Page Scraping** pipeline?

Even the best hybrid retriever fails when the user's question asks about facts
that simply DO NOT exist in your uploaded PDFs — OR asks to **compare** facts
inside an uploaded document against live external platforms, market pricing,
or recent benchmarks.

And raw search-engine snippets alone (~150-300 chars) are often too shallow
for real comparisons (e.g., pricing tiers, plan limits, feature matrices).
That's why modern search-augmented assistants (ChatGPT Search, Perplexity):
  1. Run fast web search (DuckDuckGo zero-key or Tavily AI Search),
  2. **Scrape & extract clean text** from the top result pages concurrently
     (stripping `<script>`, `<style>`, `<nav>`, `<footer>` while preserving
     tables & pricing lines!),
  3. Cache the enriched, scrubbed pages in **Upstash Redis** (Layer-5, 15m TTL),
  4. Feed both **Document `[SOURCE N]`** and **Web `[SOURCE M]`** passages into
     a unified grounded synthesis prompt!

Production Safeguards Built In:
- **Zero-Key Default (`ddgs` DuckDuckGo)** + 1-env-var upgrade to **Tavily AI
  Search (`TAVILY_API_KEY`)** + deterministic **Mock** backend in `app_env="test"`.
- **SSRF Protection**: Blocks non-HTTP(S) schemes, `localhost`, `.local`/`.internal`
  hostnames, and private/loopback/link-local/reserved IP literals (including
  cloud metadata `169.254.169.254`) before issuing any outbound HTTP scrape.
- **Strict Resource Caps**: 4.5s per-page timeout, 400 KB max body read, safe
  redirect checking, graceful fallback to search snippet on 403/JS-only pages.
- **Indirect Prompt-Injection Defense**: Every fetched web title, snippet, and
  scraped page excerpt is scrubbed through `scan_prompt_injection(..., neutralize=True)`
  BEFORE entering the LLM context window or Redis cache.
===============================================================================
"""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import re
import socket
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

from app.core.config import Settings
from app.core.logging import get_logger
from app.guardrails.security import scan_prompt_injection
from app.models.schemas import RetrievedChunk
from app.storage.redis_store import RedisCacheStore

logger = get_logger(__name__)

RawWebFetcher = Callable[[str, int], Awaitable[list[dict[str, Any]]]]
RawPageFetcher = Callable[[str], Awaitable[str | None]]

_MAX_SCRAPE_BYTES = 450_000
_MAX_SCRAPED_CHARS = 3200
_WORD_RE = re.compile(r"[a-z0-9]{3,}")
_FULL_URL_RE = re.compile(r"https?://[^\s<>\"'\)\]\},;]+", re.IGNORECASE)
_BARE_LINK_RE = re.compile(
    r"(?<![/@\w])("
    r"(?:www\.)?(?:github\.com|linkedin\.com|x\.com|twitter\.com|medium\.com|dev\.to|kaggle\.com|leetcode\.com|huggingface\.co|behance\.net|dribbble\.com)/[^\s<>\"'\)\]\},;]+"
    r"|(?:[a-zA-Z0-9-]+\.)+(?:vercel\.app|onrender\.com|netlify\.app|github\.io|railway\.app|pages\.dev|fly\.dev|herokuapp\.com|sslip\.io|streamlit\.app|web\.app|firebaseapp\.com)(?:/[^\s<>\"'\)\]\},;]*)?"
    r")",
    re.IGNORECASE,
)
_SKIP_URL_EXTS = (
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".ico", ".css", ".js",
    ".woff", ".woff2", ".ttf", ".mp4", ".mp3", ".zip", ".gz", ".tar",
)
_GITHUB_PROFILE_RE = re.compile(r"^https?://(?:www\.)?github\.com/([A-Za-z0-9_.-]+)/?$", re.IGNORECASE)
_GITHUB_REPO_RE = re.compile(
    r"^https?://(?:www\.)?github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)(?:/.*)?$",
    re.IGNORECASE,
)
_BLOCKED_HOST_SUFFIXES = (".local", ".internal", ".localhost", ".lan", ".home")
_SCRAPE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5",
    "Accept-Language": "en-US,en;q=0.9",
}


def _is_safe_http_url(url: str) -> bool:
    """Only allow standard http/https URLs so untrusted results cannot inject javascript: links."""
    try:
        parsed = urlparse(url.strip())
        return parsed.scheme in ("http", "https") and bool(parsed.netloc)
    except Exception:
        return False


def _is_public_ip(ip_str: str) -> bool:
    """Return True strictly for globally routable public IP addresses (SSRF guard)."""
    try:
        addr = ipaddress.ip_address(ip_str)
        return not (
            addr.is_private
            or addr.is_loopback
            or addr.is_link_local
            or addr.is_multicast
            or addr.is_reserved
            or addr.is_unspecified
        )
    except ValueError:
        return False


def is_ssrf_safe_url(url: str, *, resolve_dns: bool = True) -> bool:
    """
    Verify a URL is safe to fetch server-side (blocks SSRF to localhost,
    RFC1918 LAN ranges, IPv6 ULA/loopback, and AWS/GCP 169.254.169.254 metadata).
    """
    if not _is_safe_http_url(url):
        return False
    parsed = urlparse(url.strip())
    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        return False
    if hostname in ("localhost", "ip6-localhost", "metadata.google.internal"):
        return False
    if any(hostname.endswith(sfx) for sfx in _BLOCKED_HOST_SUFFIXES):
        return False

    # Direct IP literal check
    try:
        ipaddress.ip_address(hostname)
        return _is_public_ip(hostname)
    except ValueError:
        pass

    if not resolve_dns:
        return True

    try:
        infos = socket.getaddrinfo(hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
        if not infos:
            return False
        for info in infos:
            ip_str = info[4][0]
            if not _is_public_ip(ip_str):
                return False
        return True
    except Exception:
        return False


def _extract_domain(url: str) -> str:
    """Extract clean display hostname (e.g. `docs.python.org`) from a URL."""
    try:
        host = urlparse(url).netloc.lower()
        return host[4:] if host.startswith("www.") else (host or "web")
    except Exception:
        return "web"


def extract_urls_from_text(text: str, *, max_urls: int = 12) -> list[str]:
    """
    Extract deduplicated public HTTP(S) URLs AND bare profile / deployed-app URLs
    (e.g. `github.com/user`, `linkedin.com/in/name`, `myapp.vercel.app`, `app.onrender.com`)
    from user prompts or uploaded resumes/documents.
    """
    if not text:
        return []

    raw_candidates: list[str] = []
    for m in _FULL_URL_RE.finditer(text):
        raw_candidates.append(m.group(0))
    for m in _BARE_LINK_RE.finditer(text):
        candidate = m.group(1)
        if not candidate.lower().startswith(("http://", "https://")):
            candidate = f"https://{candidate}"
        raw_candidates.append(candidate)

    cleaned: list[str] = []
    seen_norm: set[str] = set()
    for raw in raw_candidates:
        url = raw.rstrip(".,;:!?)\"'`]>")
        if not _is_safe_http_url(url):
            continue
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        if not host or "." not in host:
            continue
        path_lower = (parsed.path or "").lower()
        if any(path_lower.endswith(ext) for ext in _SKIP_URL_EXTS):
            continue
        # Skip email-like or placeholder example domains unless explicitly real
        if host in ("w3.org", "www.w3.org", "schemas.openxmlformats.org", "purl.org"):
            continue
        norm = f"{parsed.scheme.lower()}://{host}{parsed.path.rstrip('/')}"
        if parsed.query:
            norm += f"?{parsed.query}"
        if norm in seen_norm:
            continue
        seen_norm.add(norm)
        cleaned.append(url)
        if len(cleaned) >= max_urls:
            break
    return cleaned


def _extract_html_title_and_meta(html: str) -> tuple[str, list[str]]:
    """Extract page title, meta/OpenGraph summaries, and JSON-LD snippets (crucial for JS SPAs!)."""
    if not html or "<" not in html:
        return "", []
    soup = BeautifulSoup(html, "html.parser")
    title = ""
    if soup.title and soup.title.string:
        title = " ".join(soup.title.string.split())[:160]

    meta_lines: list[str] = []
    for attr_name in ("description", "og:title", "og:description", "twitter:description", "keywords"):
        tag = soup.find("meta", attrs={"name": attr_name}) or soup.find("meta", attrs={"property": attr_name})
        if tag and tag.get("content"):
            val = " ".join(str(tag["content"]).split()).strip()
            if val and val not in meta_lines:
                if attr_name == "og:title" and not title:
                    title = val[:160]
                else:
                    meta_lines.append(f"{attr_name}: {val[:320]}")

    # Extract JSON-LD structured profile / app metadata if present
    for script in soup.find_all("script", attrs={"type": "application/ld+json"})[:3]:
        txt = (script.string or "").strip()
        if txt and len(txt) < 2500:
            compact = " ".join(txt.split())
            meta_lines.append(f"Structured Metadata: {compact[:600]}")

    return title, meta_lines


def extract_clean_page_text(
    html_or_text: str,
    *,
    query: str = "",
    max_chars: int = _MAX_SCRAPED_CHARS,
) -> str:
    """
    Extract clean, query-focused readable text from an HTML page:
    - Strips navigation, footers, scripts, styles, forms, and SVG boilerplate
    - Preserves pricing/feature table rows cleanly (`col1 | col2 | col3`)
    - Prioritizes the lead summary + paragraphs with highest query/numeric density
    """
    if not html_or_text or not html_or_text.strip():
        return ""

    raw = html_or_text.strip()
    if "<" not in raw or ">" not in raw:
        return " ".join(raw.split())[:max_chars]

    soup = BeautifulSoup(raw, "html.parser")
    for tag in soup(
        [
            "script",
            "style",
            "noscript",
            "svg",
            "iframe",
            "canvas",
            "form",
            "nav",
            "footer",
            "aside",
            "button",
        ]
    ):
        tag.decompose()

    # Format HTML tables into readable pipe-delimited lines so pricing tables stay intact!
    for table in soup.find_all("table"):
        rows_text: list[str] = []
        for tr in table.find_all("tr")[:25]:
            cells = [" ".join(c.get_text(" ", strip=True).split()) for c in tr.find_all(["th", "td"])]
            cells = [c for c in cells if c]
            if cells:
                rows_text.append(" | ".join(cells))
        if rows_text:
            table.replace_with(soup.new_string("\n" + "\n".join(rows_text) + "\n"))

    root = soup.find("main") or soup.find("article") or soup.body or soup
    raw_lines = [
        " ".join(line.split())
        for line in root.get_text(separator="\n").splitlines()
    ]
    # Deduplicate repetitive nav/cookie lines while preserving order
    blocks: list[str] = []
    seen_lower: set[str] = set()
    for line in raw_lines:
        if len(line) < 25:
            continue
        low = line.lower()
        if any(
            noise in low
            for noise in (
                "accept all cookies",
                "cookie preferences",
                "privacy policy",
                "all rights reserved",
                "subscribe to our newsletter",
                "enable javascript",
            )
        ):
            continue
        if low in seen_lower:
            continue
        seen_lower.add(low)
        blocks.append(line)

    if not blocks:
        flat = " ".join(root.get_text(" ", strip=True).split())
        return flat[:max_chars]

    # If the whole clean page fits comfortably, keep it in reading order!
    joined = "\n".join(blocks)
    if len(joined) <= max_chars:
        return joined

    # Otherwise keep lead context + top query-relevant / data-rich blocks (pricing, specs)
    q_words = set(_WORD_RE.findall(query.lower()))
    scored: list[tuple[int, float, str]] = []
    for idx, blk in enumerate(blocks):
        b_words = set(_WORD_RE.findall(blk.lower()))
        overlap = len(q_words & b_words) / max(1, len(q_words)) if q_words else 0.0
        # Slight bonus for currency/pricing/numeric lines & table rows
        has_numbers = bool(re.search(r"[\$€£₹]\s*\d|\d+\s*(?:/mo|per month|%|users|credits)", blk, re.I))
        has_table = " | " in blk
        lead_bonus = 0.25 if idx < 3 else 0.0
        score = overlap + (0.22 if has_numbers else 0.0) + (0.15 if has_table else 0.0) + lead_bonus
        scored.append((idx, score, blk))

    scored.sort(key=lambda item: item[1], reverse=True)
    chosen: list[tuple[int, str]] = []
    total_len = 0
    for idx, _, blk in scored:
        if total_len + len(blk) + 1 > max_chars:
            if not chosen:
                chosen.append((idx, blk[:max_chars]))
            continue
        chosen.append((idx, blk))
        total_len += len(blk) + 1
        if total_len >= max_chars - 80:
            break

    chosen.sort(key=lambda item: item[0])
    return "\n".join(blk for _, blk in chosen)


def sanitize_web_result(raw: dict[str, Any], rank: int) -> dict[str, Any] | None:
    """
    Normalize a raw Tavily/DuckDuckGo/custom hit, enforce safe HTTP(S) URLs,
    and neutralize any indirect prompt-injection directives embedded on the web!
    """
    raw_url = str(raw.get("url") or raw.get("href") or "").strip()
    if not _is_safe_http_url(raw_url):
        return None

    raw_title = " ".join(str(raw.get("title") or "").split())
    raw_snippet = " ".join(
        str(raw.get("content") or raw.get("body") or raw.get("snippet") or "").split()
    )
    raw_full = str(raw.get("full_text") or "").strip()
    if not raw_snippet and not raw_title and not raw_full:
        return None

    title_scan = scan_prompt_injection(raw_title or _extract_domain(raw_url), neutralize=True)
    snippet_scan = scan_prompt_injection(raw_snippet or raw_title, neutralize=True)
    full_scan = (
        scan_prompt_injection(raw_full, neutralize=True)
        if raw_full
        else None
    )
    neutralized = (
        (not title_scan.is_safe)
        or (not snippet_scan.is_safe)
        or (full_scan is not None and not full_scan.is_safe)
    )

    raw_score = raw.get("score")
    if isinstance(raw_score, (int, float)) and 0.0 < float(raw_score) <= 1.0:
        score = float(raw_score)
    else:
        # Smooth rank-decay score in [0.62, 0.92] so web chunks cleanly pass min_relevance_score
        score = max(0.55, 0.92 - (rank * 0.06))

    snippet_clean = snippet_scan.sanitized_text[:900]
    context_clean = (
        full_scan.sanitized_text[:_MAX_SCRAPED_CHARS]
        if full_scan and len(full_scan.sanitized_text) > len(snippet_clean)
        else snippet_clean
    )

    return {
        "title": title_scan.sanitized_text[:180],
        "url": raw_url,
        "domain": _extract_domain(raw_url),
        "snippet": snippet_clean,
        "full_text": context_clean,
        "scraped": bool(raw.get("scraped")),
        "score": round(score, 4),
        "injection_neutralized": neutralized,
    }


def _to_retrieved_chunk(item: dict[str, Any], rank: int) -> RetrievedChunk:
    """Convert a sanitized (and optionally scraped) web hit into a unified `RetrievedChunk`."""
    url = str(item["url"])
    digest = hashlib.sha256(f"{url}:{rank}".encode()).hexdigest()[:12]
    chunk_id = f"web_{digest}"
    snippet = str(item["snippet"])
    full_text = str(item.get("full_text") or snippet)
    score = float(item.get("score", max(0.55, 0.92 - rank * 0.06)))
    methods = ["web_search", "web_scrape"] if item.get("scraped") else ["web_search"]

    return RetrievedChunk(
        chunk_id=chunk_id,
        parent_id=chunk_id,
        doc_id="web",
        document_name=str(item.get("domain") or _extract_domain(url)),
        page_number=0,
        section_title=str(item.get("title") or "Web Result"),
        text=snippet,
        context_text=full_text,
        rrf_score=score,
        final_score=score,
        retrieval_methods=methods,
        crag_grade="relevant",
        source_type="web",
        source_url=url,
    )


class WebSearchService:
    """
    Opt-in live web search + parallel page scraping client for CRAG fallback,
    hybrid Document+Web comparison, and explicit web search routing.

    Backend priority:
    1. `custom`     : Explicit async `fetcher` callback (unit tests / custom enterprise search)
    2. `mock`       : Deterministic offline results when `app_env == "test"` or `force_mock=True`
    3. `tavily`     : Tavily AI Search API when `TAVILY_API_KEY` is configured
    4. `duckduckgo` : Free zero-API-key DuckDuckGo (`ddgs`) search out of the box
    """

    def __init__(
        self,
        *,
        settings: Settings,
        redis_store: RedisCacheStore,
        force_mock: bool = False,
        fetcher: RawWebFetcher | None = None,
        page_fetcher: RawPageFetcher | None = None,
    ) -> None:
        self._settings = settings
        self._redis = redis_store
        self._force_mock = force_mock
        self._custom_fetcher = fetcher
        self._custom_page_fetcher = page_fetcher

    @property
    def backend_name(self) -> str:
        if self._custom_fetcher is not None:
            return "custom"
        if self._force_mock or self._settings.app_env == "test":
            return "mock"
        if (self._settings.tavily_api_key or "").strip():
            return "tavily"
        return "duckduckgo"

    async def search(
        self,
        query: str,
        *,
        max_results: int | None = None,
        scrape_pages: bool | None = None,
    ) -> tuple[list[RetrievedChunk], dict[str, Any]]:
        """
        Execute a cached, prompt-injection-sanitized web search — optionally
        enriching the top result URLs by scraping full page text in parallel.
        Fails open to `([], diag)` on network errors so web outages never crash chat!
        """
        cleaned_query = " ".join(query.strip().split())
        limit = max(1, min(10, max_results or self._settings.web_search_max_results))
        should_scrape = (
            self._settings.enable_web_scraping if scrape_pages is None else scrape_pages
        )
        # Never perform live outbound HTTP scraping in offline mock mode unless a custom page_fetcher is supplied
        if self.backend_name in ("mock", "custom") and self._custom_page_fetcher is None:
            should_scrape = False

        if not cleaned_query:
            return [], {
                "backend": self.backend_name,
                "query": "",
                "result_count": 0,
                "scraped_count": 0,
                "cache_hit": False,
                "neutralized_count": 0,
                "domains": [],
            }

        scrape_tag = f"s{self._settings.web_scrape_top_n}" if should_scrape else "s0"
        cache_key = f"{self.backend_name}:{limit}:{scrape_tag}:{cleaned_query}"
        cached_items = await self._redis.get_web_results(cache_key)
        if cached_items is not None:
            chunks = [_to_retrieved_chunk(item, i) for i, item in enumerate(cached_items[:limit])]
            return chunks, {
                "backend": self.backend_name,
                "query": cleaned_query,
                "result_count": len(chunks),
                "scraped_count": sum(1 for item in cached_items[:limit] if item.get("scraped")),
                "cache_hit": True,
                "neutralized_count": sum(
                    1 for item in cached_items[:limit] if item.get("injection_neutralized")
                ),
                "domains": [c.document_name for c in chunks],
            }

        raw_hits: list[dict[str, Any]] = []
        error_msg: str | None = None

        try:
            if self._custom_fetcher is not None:
                raw_hits = await self._custom_fetcher(cleaned_query, limit)
            elif self.backend_name == "mock":
                raw_hits = self._mock_search(cleaned_query, limit)
            elif self.backend_name == "tavily":
                raw_hits = await self._tavily_search(cleaned_query, limit)
            else:
                raw_hits = await self._duckduckgo_search(cleaned_query, limit)
        except Exception as exc:
            error_msg = str(exc)
            logger.warning(
                "web_search_failed_gracefully",
                backend=self.backend_name,
                query=cleaned_query[:120],
                error=error_msg,
            )

        sanitized_items: list[dict[str, Any]] = []
        seen_urls: set[str] = set()
        for raw in raw_hits:
            if not isinstance(raw, dict):
                continue
            cleaned = sanitize_web_result(raw, len(sanitized_items))
            if cleaned is None or cleaned["url"] in seen_urls:
                continue
            seen_urls.add(cleaned["url"])
            sanitized_items.append(cleaned)
            if len(sanitized_items) >= limit:
                break

        scraped_count = 0
        if should_scrape and sanitized_items and self._settings.web_scrape_top_n > 0:
            scraped_count = await self._enrich_with_page_scraping(
                items=sanitized_items,
                query=cleaned_query,
                top_n=self._settings.web_scrape_top_n,
            )

        if sanitized_items:
            await self._redis.set_web_results(
                cache_key,
                sanitized_items,
                ttl_seconds=self._settings.web_search_cache_ttl_seconds,
            )

        chunks = [_to_retrieved_chunk(item, i) for i, item in enumerate(sanitized_items)]
        diag: dict[str, Any] = {
            "backend": self.backend_name,
            "query": cleaned_query,
            "result_count": len(chunks),
            "scraped_count": scraped_count,
            "cache_hit": False,
            "neutralized_count": sum(
                1 for item in sanitized_items if item.get("injection_neutralized")
            ),
            "domains": [c.document_name for c in chunks],
        }
        if error_msg:
            diag["error"] = error_msg
        return chunks, diag

    async def search_many(
        self,
        queries: list[str],
        *,
        max_results: int | None = None,
        scrape_pages: bool | None = None,
    ) -> tuple[list[RetrievedChunk], dict[str, Any]]:
        """
        Execute 1-2 focused web queries concurrently, deduplicate by URL,
        and return merged web chunks + combined diagnostics.
        """
        cleaned_queries = [q.strip() for q in queries if q and q.strip()]
        deduped_queries = list(dict.fromkeys(cleaned_queries))[:2]
        if not deduped_queries:
            return await self.search("", max_results=max_results, scrape_pages=scrape_pages)
        if len(deduped_queries) == 1:
            return await self.search(
                deduped_queries[0], max_results=max_results, scrape_pages=scrape_pages
            )

        limit = max(1, min(10, max_results or self._settings.web_search_max_results))
        per_q = max(3, (limit + 1) // len(deduped_queries) + 1)
        if self.backend_name == "duckduckgo":
            # Run sequentially to avoid triggering concurrent burst rate limits
            results: list[tuple[list[RetrievedChunk], dict[str, Any]]] = []
            for q in deduped_queries:
                results.append(await self.search(q, max_results=per_q, scrape_pages=scrape_pages))
        else:
            results = list(
                await asyncio.gather(
                    *(
                        self.search(q, max_results=per_q, scrape_pages=scrape_pages)
                        for q in deduped_queries
                    )
                )
            )

        merged: list[RetrievedChunk] = []
        seen_urls: set[str] = set()
        total_scraped = 0
        total_neutralized = 0
        any_cache_hit = False

        # Round-robin interleave so every sub-query's top hits appear cleanly
        max_len = max((len(chunks) for chunks, _ in results), default=0)
        for i in range(max_len):
            for chunks, _ in results:
                if i < len(chunks):
                    c = chunks[i]
                    url = c.source_url or c.chunk_id
                    if url not in seen_urls:
                        seen_urls.add(url)
                        merged.append(c)
                        if "web_scrape" in c.retrieval_methods:
                            total_scraped += 1
                    if len(merged) >= limit:
                        break
            if len(merged) >= limit:
                break

        for _, d in results:
            total_neutralized += int(d.get("neutralized_count", 0))
            if d.get("cache_hit"):
                any_cache_hit = True

        return merged, {
            "backend": self.backend_name,
            "query": " | ".join(deduped_queries),
            "queries": deduped_queries,
            "result_count": len(merged),
            "scraped_count": total_scraped,
            "cache_hit": any_cache_hit,
            "neutralized_count": total_neutralized,
            "domains": [c.document_name for c in merged],
        }

    async def _enrich_with_page_scraping(
        self,
        *,
        items: list[dict[str, Any]],
        query: str,
        top_n: int,
    ) -> int:
        """Concurrently fetch & extract clean text from the top-N search URLs."""
        targets = items[:top_n]
        scraped_ok = 0

        async def _scrape_one(item: dict[str, Any]) -> bool:
            url = str(item["url"])
            try:
                if self._custom_page_fetcher is not None:
                    # Enforce basic SSRF guard even with custom fetcher (skipping DNS lookup)
                    if not is_ssrf_safe_url(url, resolve_dns=False):
                        return False
                    html = await self._custom_page_fetcher(url)
                else:
                    html = await self._fetch_page_html(url)
                if not html:
                    return False

                extracted = extract_clean_page_text(
                    html, query=query, max_chars=_MAX_SCRAPED_CHARS
                )
                if len(extracted) < 120:
                    return False

                scan = scan_prompt_injection(extracted, neutralize=True)
                clean_body = scan.sanitized_text[:_MAX_SCRAPED_CHARS]
                if not scan.is_safe:
                    item["injection_neutralized"] = True

                # Combine original search snippet + scraped page excerpt so neither is lost
                snippet = str(item.get("snippet") or "")
                if snippet and snippet[:100].lower() not in clean_body.lower():
                    combined = f"{snippet}\n\n[Extracted Page Details]\n{clean_body}"
                else:
                    combined = clean_body
                item["full_text"] = combined[:_MAX_SCRAPED_CHARS]
                item["scraped"] = True
                return True
            except Exception as exc:
                logger.debug("web_page_scrape_skipped", url=url[:120], error=str(exc))
                return False

        outcomes = await asyncio.gather(*(_scrape_one(it) for it in targets))
        scraped_ok = sum(1 for ok in outcomes if ok)
        return scraped_ok

    async def _fetch_page_html(self, url: str) -> str | None:
        """Fetch a public web page safely with SSRF checks, redirect validation, and byte cap."""
        timeout = httpx.Timeout(self._settings.web_scrape_timeout_seconds)
        current_url = url
        async with httpx.AsyncClient(
            timeout=timeout,
            headers=_SCRAPE_HEADERS,
            follow_redirects=False,
        ) as client:
            for _ in range(3):
                safe = await asyncio.to_thread(is_ssrf_safe_url, current_url, resolve_dns=True)
                if not safe:
                    logger.warning("ssrf_blocked_web_scrape", url=current_url[:120])
                    return None

                async with client.stream("GET", current_url) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308):
                        loc = resp.headers.get("location")
                        if not loc:
                            return None
                        current_url = urljoin(current_url, loc)
                        continue
                    if resp.status_code != 200:
                        return None

                    ctype = (resp.headers.get("content-type") or "").lower()
                    if ctype and not any(
                        t in ctype for t in ("text/html", "application/xhtml", "text/plain")
                    ):
                        return None

                    chunks: list[bytes] = []
                    total = 0
                    async for part in resp.aiter_bytes():
                        chunks.append(part)
                        total += len(part)
                        if total >= _MAX_SCRAPE_BYTES:
                            break
                    raw_bytes = b"".join(chunks)
                    encoding = resp.encoding or "utf-8"
                    return raw_bytes.decode(encoding, errors="ignore")
        return None

    async def _scrape_github_url(self, url: str) -> dict[str, Any] | None:
        """
        Rich structured scraper for GitHub profile or repository URLs using
        GitHub's public REST API (with optional GITHUB_TOKEN for higher limits).
        """
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "DocChat-AI-LinkScraper/2.0",
        }
        if (self._settings.github_token or "").strip():
            headers["Authorization"] = f"Bearer {self._settings.github_token.strip()}"

        timeout = httpx.Timeout(8.0)
        profile_m = _GITHUB_PROFILE_RE.match(url.strip())
        if profile_m:
            username = profile_m.group(1)
            if username.lower() in {"features", "explore", "topics", "pricing", "about", "login", "orgs"}:
                return None
            async with httpx.AsyncClient(timeout=timeout, headers=headers) as client:
                u_resp = await client.get(f"https://api.github.com/users/{username}")
                if u_resp.status_code != 200:
                    return None
                u = u_resp.json()
                r_resp = await client.get(
                    f"https://api.github.com/users/{username}/repos",
                    params={"sort": "updated", "per_page": 8},
                )
                repos = r_resp.json() if r_resp.status_code == 200 and isinstance(r_resp.json(), list) else []

            lines = [
                f"GitHub Profile: {u.get('name') or username} (@{username})",
                f"Bio: {u.get('bio') or 'Not specified'}",
                f"Location: {u.get('location') or 'N/A'} | Company: {u.get('company') or 'N/A'}",
                f"Blog/Website: {u.get('blog') or 'N/A'}",
                f"Public Repos: {u.get('public_repos', 0)} | Followers: {u.get('followers', 0)} | Following: {u.get('following', 0)}",
            ]
            if repos:
                lines.append("\nTop / Recent Public Repositories:")
                for repo in repos[:8]:
                    if not isinstance(repo, dict):
                        continue
                    r_name = repo.get("name", "")
                    r_lang = repo.get("language") or "Unknown"
                    r_stars = repo.get("stargazers_count", 0)
                    r_desc = (repo.get("description") or "No description").strip()
                    r_home = (repo.get("homepage") or "").strip()
                    r_url = repo.get("html_url", "")
                    extra = f" | Live Demo: {r_home}" if r_home else ""
                    lines.append(f"- {r_name} ({r_lang}, ★{r_stars}): {r_desc}{extra} [{r_url}]")

            body = "\n".join(lines)
            return {
                "title": f"GitHub Profile — {u.get('name') or username} (@{username})",
                "url": url,
                "content": body[:900],
                "full_text": body[:_MAX_SCRAPED_CHARS],
                "scraped": True,
                "score": 0.94,
            }

        repo_m = _GITHUB_REPO_RE.match(url.strip())
        if repo_m:
            owner, repo_name = repo_m.group(1), repo_m.group(2).removesuffix(".git")
            if owner.lower() in {"features", "explore", "topics", "pricing", "about", "login", "orgs"}:
                return None
            async with httpx.AsyncClient(timeout=timeout, headers=headers) as client:
                r_resp = await client.get(f"https://api.github.com/repos/{owner}/{repo_name}")
                if r_resp.status_code != 200:
                    return None
                r = r_resp.json()
                readme_text = ""
                rm_resp = await client.get(
                    f"https://api.github.com/repos/{owner}/{repo_name}/readme",
                    headers={**headers, "Accept": "application/vnd.github.raw+json"},
                )
                if rm_resp.status_code == 200:
                    readme_text = rm_resp.text.strip()[:2200]

            topics = ", ".join(r.get("topics") or [])
            lines = [
                f"GitHub Repository: {owner}/{repo_name}",
                f"Description: {r.get('description') or 'No description'}",
                f"Primary Language: {r.get('language') or 'N/A'} | Stars: {r.get('stargazers_count', 0)} | Forks: {r.get('forks_count', 0)}",
                f"Live Deployment / Homepage: {r.get('homepage') or 'None'}",
            ]
            if topics:
                lines.append(f"Topics: {topics}")
            if readme_text:
                lines.append(f"\nREADME Excerpt:\n{readme_text}")
            body = "\n".join(lines)
            return {
                "title": f"GitHub Repo — {owner}/{repo_name}",
                "url": url,
                "content": body[:900],
                "full_text": body[:_MAX_SCRAPED_CHARS],
                "scraped": True,
                "score": 0.95,
            }
        return None

    async def scrape_urls(
        self,
        urls: list[str],
        *,
        query: str = "",
        max_urls: int = 6,
    ) -> tuple[list[RetrievedChunk], dict[str, Any]]:
        """
        Directly visit & scrape a list of URLs (e.g., portfolio links, deployed apps,
        GitHub profiles/repos, LinkedIn/social URLs extracted from a resume or chat message).
        - SSRF-protected on every hop & cached in Redis (15 min TTL)
        - Automatically uses GitHub REST API for github.com profile/repo links
        - Extracts SPA metadata (OpenGraph / JSON-LD / meta description) when JS-heavy
        - Falls back to targeted web search for login-walled social profiles (e.g. LinkedIn)
        - Neutralizes any indirect prompt-injection patterns before returning chunks
        """
        deduped = list(dict.fromkeys(u.strip() for u in urls if _is_safe_http_url(u)))[:max_urls]
        if not deduped:
            return [], {
                "backend": "direct_scrape",
                "urls_requested": 0,
                "scraped_count": 0,
                "failed_urls": [],
                "domains": [],
                "cache_hit": False,
                "neutralized_count": 0,
            }

        cache_sig = hashlib.sha256(
            ("|".join(deduped) + f"::{query[:80]}").encode()
        ).hexdigest()[:16]
        cache_key = f"direct_scrape:{cache_sig}"
        cached_items = await self._redis.get_web_results(cache_key)
        if cached_items is not None:
            chunks = [_to_retrieved_chunk(item, i) for i, item in enumerate(cached_items)]
            return chunks, {
                "backend": "direct_scrape",
                "urls_requested": len(deduped),
                "scraped_count": len(chunks),
                "failed_urls": [],
                "domains": [c.document_name for c in chunks],
                "cache_hit": True,
                "neutralized_count": sum(1 for it in cached_items if it.get("injection_neutralized")),
            }

        sem = asyncio.Semaphore(4)
        failed_urls: list[str] = []

        async def _visit_one(url: str, rank: int) -> dict[str, Any] | None:
            async with sem:
                try:
                    # 1. Special rich handler for GitHub profiles & repos (when live)
                    if (
                        self._custom_page_fetcher is None
                        and self.backend_name != "mock"
                        and "github.com" in _extract_domain(url)
                    ):
                        gh_item = await self._scrape_github_url(url)
                        if gh_item is not None:
                            return sanitize_web_result(gh_item, rank)

                    # 2. Direct SSRF-checked HTTP fetch (or custom test fetcher)
                    html: str | None = None
                    if self._custom_page_fetcher is not None:
                        if not is_ssrf_safe_url(url, resolve_dns=False):
                            failed_urls.append(url)
                            return None
                        html = await self._custom_page_fetcher(url)
                    elif self.backend_name == "mock":
                        if not is_ssrf_safe_url(url, resolve_dns=False):
                            failed_urls.append(url)
                            return None
                        dom = _extract_domain(url)
                        html = (
                            f"<html><head><title>{dom} — Live Project Page</title>"
                            f"<meta name='description' content='Live scraped content from {url}'></head>"
                            f"<body><main><h1>{dom}</h1>"
                            f"<p>Verified live webpage data scraped from {url}. "
                            f"Contains deployed application details, projects, and profile information.</p>"
                            f"</main></body></html>"
                        )
                    else:
                        html = await self._fetch_page_html(url)

                    if html:
                        title, meta_lines = _extract_html_title_and_meta(html)
                        body_text = extract_clean_page_text(
                            html, query=query, max_chars=_MAX_SCRAPED_CHARS
                        )
                        parts: list[str] = []
                        if meta_lines:
                            parts.append("[Page Metadata]\n" + "\n".join(meta_lines))
                        if body_text:
                            parts.append("[Live Scraped Page Content]\n" + body_text)
                        combined = "\n\n".join(parts).strip()
                        if len(combined) >= 40:
                            return sanitize_web_result(
                                {
                                    "title": title or f"Live Page — {_extract_domain(url)}",
                                    "url": url,
                                    "content": combined[:900],
                                    "full_text": combined[:_MAX_SCRAPED_CHARS],
                                    "scraped": True,
                                    "score": max(0.70, 0.95 - rank * 0.04),
                                },
                                rank,
                            )

                    # 3. Graceful fallback for JS/login-walled social profiles (e.g. LinkedIn 999):
                    #    Query search engine for public indexed info on that exact URL/profile!
                    if self.backend_name not in ("mock", "custom"):
                        search_chunks, _ = await self.search(
                            f'"{url}"', max_results=2, scrape_pages=False
                        )
                        if not search_chunks:
                            parsed = urlparse(url)
                            slug = f"{_extract_domain(url)} {parsed.path.replace('/', ' ').strip()}"
                            search_chunks, _ = await self.search(
                                slug, max_results=2, scrape_pages=False
                            )
                        if search_chunks:
                            top = search_chunks[0]
                            return sanitize_web_result(
                                {
                                    "title": f"{top.section_title} (via public web index)",
                                    "url": url,
                                    "content": top.text,
                                    "full_text": (
                                        f"Note: Direct access to {url} was restricted (e.g., login wall), "
                                        f"so publicly indexed profile data was retrieved:\n{top.context_text or top.text}"
                                    ),
                                    "scraped": True,
                                    "score": 0.80,
                                },
                                rank,
                            )

                    failed_urls.append(url)
                    return None
                except Exception as exc:
                    logger.debug("direct_url_scrape_failed", url=url[:120], error=str(exc))
                    failed_urls.append(url)
                    return None

        visited = await asyncio.gather(*(_visit_one(u, i) for i, u in enumerate(deduped)))
        sanitized_items = [item for item in visited if item is not None]

        if sanitized_items:
            await self._redis.set_web_results(
                cache_key,
                sanitized_items,
                ttl_seconds=self._settings.web_search_cache_ttl_seconds,
            )

        chunks = [_to_retrieved_chunk(item, i) for i, item in enumerate(sanitized_items)]
        return chunks, {
            "backend": "direct_scrape",
            "urls_requested": len(deduped),
            "scraped_count": len(chunks),
            "failed_urls": failed_urls,
            "domains": [c.document_name for c in chunks],
            "cache_hit": False,
            "neutralized_count": sum(1 for it in sanitized_items if it.get("injection_neutralized")),
        }

    async def _tavily_search(self, query: str, max_results: int) -> list[dict[str, Any]]:
        """Query Tavily AI Search API (purpose-built clean snippets for LLM RAG)."""
        payload = {
            "api_key": self._settings.tavily_api_key,
            "query": query,
            "search_depth": "advanced",
            "max_results": max_results,
            "include_answer": False,
            "include_raw_content": False,
        }
        async with httpx.AsyncClient(timeout=12.0) as client:
            resp = await client.post("https://api.tavily.com/search", json=payload)
            resp.raise_for_status()
            data = resp.json()
        results = data.get("results", [])
        return results if isinstance(results, list) else []

    async def _duckduckgo_search(self, query: str, max_results: int) -> list[dict[str, Any]]:
        """Run free zero-API-key multi-engine search (`ddgs`) with automatic backend fallback."""

        def _sync_ddgs() -> list[dict[str, Any]]:
            from ddgs import DDGS

            last_exc: Exception | None = None
            for engine in ("auto", "brave", "yahoo"):
                try:
                    with DDGS() as ddgs:
                        results = list(ddgs.text(query, max_results=max_results, backend=engine) or [])
                        if results:
                            return results
                except Exception as exc:
                    last_exc = exc
                    continue
            if last_exc is not None:
                raise last_exc
            return []

        return await asyncio.wait_for(asyncio.to_thread(_sync_ddgs), timeout=18.0)

    @staticmethod
    def _mock_search(query: str, max_results: int) -> list[dict[str, Any]]:
        """Deterministic offline web hits used in `app_env='test'` (never touches network)."""
        slug = hashlib.sha256(query.lower().encode()).hexdigest()[:8]
        samples = [
            {
                "title": f"Live Web Reference: {query[:80]}",
                "url": f"https://docs.example.org/reference/{slug}",
                "content": (
                    f"According to current public documentation regarding {query}, "
                    "modern production architectures combine local knowledge bases with "
                    "live web verification so external facts remain accurate and auditable."
                ),
                "score": 0.91,
            },
            {
                "title": f"Engineering Overview & Benchmarks — {query[:60]}",
                "url": f"https://research.example.com/articles/{slug}",
                "content": (
                    f"Independent technical analysis for '{query}' highlights verified "
                    "external metrics, pricing tiers ($199/mo to $399/mo), and real-time operational "
                    "guidance sourced from public engineering publications."
                ),
                "score": 0.84,
            },
            {
                "title": f"Community Specification Notes ({slug})",
                "url": f"https://wiki.example.net/topics/{slug}",
                "content": (
                    f"Supplemental web reference summarizing key definitions, competitor "
                    f"comparisons, and recent updates related to {query}."
                ),
                "score": 0.77,
            },
        ]
        return samples[:max_results]
