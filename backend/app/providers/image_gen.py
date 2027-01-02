"""
===============================================================================
2-TIER AI VISUAL & IMAGE GENERATOR (Gemini Native Image + OpenAI + Editorial SVG)
===============================================================================
Enables ChatGPT-style inline educational illustrations, architecture visuals,
concept infographics, and visual study aids inside DocChat AI:

Tier 1 (Raster AI Image Generation):
  - Google Gemini (`gemini-2.5-flash-image` / `gemini-2.0-flash-exp-image-generation`
    via `google-genai` `response_modalities=["TEXT", "IMAGE"]`, plus `imagen-3.0-generate-002`
    fallback) when `GEMINI_API_KEY` is configured.
  - OpenAI Images API (`gpt-image-1` / `dall-e-3`) when `OPENAI_API_KEY` is configured.
  - Generated PNG/JPEG/WEBP images are persisted safely under `data/generated_media/`
    and served over `/api/v1/media/generated/{filename}` (works seamlessly behind
    Nginx/Caddy AND embeds cleanly in PDF downloads!).

Tier 2 (Bespoke Sanitized Illustrated SVG Infographic Fallback):
  - When running on Groq/Ollama/Mock or if raster image quotas are exhausted,
    synthesizes a crisp, editorial illustrated SVG diagram (strictly sanitized
    of scripts, event handlers, and foreignObject) so visual requests NEVER fail!
===============================================================================
"""

from __future__ import annotations

import base64
import html as html_lib
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx
from google import genai
from google.genai import types

from app.core.config import Settings
from app.core.logging import get_logger
from app.providers.base import LLMProvider

logger = get_logger(__name__)

_SVG_BLOCK_RE = re.compile(r"<svg\b[^>]*>.*?</svg>", re.IGNORECASE | re.DOTALL)
_SVG_DANGEROUS_TAG_RE = re.compile(
    r"<\s*(?:script|foreignObject|iframe|object|embed|link|meta)\b[^>]*>.*?<\s*/\s*(?:script|foreignObject|iframe|object|embed|link|meta)\s*>",
    re.IGNORECASE | re.DOTALL,
)
_SVG_SELF_CLOSING_DANGEROUS_RE = re.compile(
    r"<\s*(?:script|foreignObject|iframe|object|embed|link|meta)\b[^>]*/\s*>",
    re.IGNORECASE,
)
_SVG_EVENT_ATTR_RE = re.compile(r"\s+on[a-z]+\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s>]+)", re.IGNORECASE)
_SVG_JS_URI_RE = re.compile(r"(?:href|xlink:href)\s*=\s*[\"']\s*javascript:[^\"']*[\"']", re.IGNORECASE)

_GEMINI_IMAGE_MODELS = (
    "gemini-2.5-flash-image",
    "gemini-2.0-flash-exp-image-generation",
)


@dataclass
class GeneratedVisual:
    """Result of generating an inline visual illustration or concept graphic."""

    kind: Literal["image", "svg"]
    caption: str
    provider: str
    image_url: str | None = None
    filename: str | None = None
    svg_markup: str | None = None

    def to_markdown(self) -> str:
        safe_cap = self.caption.replace("[", "(").replace("]", ")").replace("\n", " ").strip()[:140]
        if self.kind == "image" and self.image_url:
            return f"![{safe_cap}]({self.image_url})"
        if self.kind == "svg" and self.svg_markup:
            return f"```svg\n{self.svg_markup}\n```"
        return ""


def sanitize_svg(raw_svg: str) -> str | None:
    """Extract and strictly sanitize an `<svg>...</svg>` element for safe inline rendering."""
    match = _SVG_BLOCK_RE.search(raw_svg or "")
    if not match:
        return None
    svg = match.group(0)
    svg = _SVG_DANGEROUS_TAG_RE.sub("", svg)
    svg = _SVG_SELF_CLOSING_DANGEROUS_RE.sub("", svg)
    svg = _SVG_EVENT_ATTR_RE.sub("", svg)
    svg = _SVG_JS_URI_RE.sub("", svg)
    # Ensure xmlns and viewBox exist so SVG scales cleanly everywhere
    if "xmlns=" not in svg[:200]:
        svg = svg.replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg"', 1)
    if "viewBox=" not in svg[:250] and "viewbox=" not in svg[:250].lower():
        svg = svg.replace("<svg", '<svg viewBox="0 0 840 440"', 1)
    return svg.strip()


def _build_fallback_svg(prompt: str, context_hint: str = "") -> str:
    """Deterministic editorial illustrated SVG visual card when offline/mock."""
    clean_title = html_lib.escape(" ".join(prompt.split())[:66])
    raw_points = [
        p.strip(" -•*:")
        for p in re.split(r"[,;\n•]+", context_hint or prompt)
        if len(p.strip(" -•*:")) >= 4
    ]
    nodes = raw_points[:3] if len(raw_points) >= 2 else [
        "Core Concept & Foundations",
        "Key Mechanism & Workflow",
        "Practical Application",
    ]
    escaped_nodes = [html_lib.escape(n[:34]) for n in nodes]
    while len(escaped_nodes) < 3:
        escaped_nodes.append("Key Takeaway")

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 360" width="840" height="360">
  <defs>
    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#FFFDF9"/>
      <stop offset="100%" stop-color="#F5F1E8"/>
    </linearGradient>
    <linearGradient id="accentBar" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#D8431F"/>
      <stop offset="100%" stop-color="#F25C38"/>
    </linearGradient>
  </defs>
  <rect width="840" height="360" rx="18" fill="url(#bgGrad)" stroke="#E2DACD" stroke-width="1.5"/>
  <rect x="0" y="0" width="840" height="6" rx="3" fill="url(#accentBar)"/>
  <text x="36" y="46" font-family="Inter, system-ui, sans-serif" font-size="11" font-weight="700" letter-spacing="2" fill="#D8431F">DOCCHAT AI · VISUAL EXPLAINER</text>
  <text x="36" y="78" font-family="Plus Jakarta Sans, Inter, sans-serif" font-size="22" font-weight="700" fill="#171412">{clean_title}</text>
  <line x1="36" y1="98" x2="804" y2="98" stroke="#E2DACD" stroke-width="1"/>
  <g transform="translate(36, 128)">
    <rect width="232" height="168" rx="14" fill="#FFFFFF" stroke="#E2DACD" stroke-width="1.5"/>
    <circle cx="32" cy="34" r="14" fill="#FDF1EE" stroke="#D8431F" stroke-width="1.5"/>
    <text x="32" y="39" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="13" font-weight="700" fill="#D8431F">01</text>
    <text x="20" y="84" font-family="Inter, sans-serif" font-size="14" font-weight="700" fill="#171412">Foundation</text>
    <text x="20" y="112" font-family="Inter, sans-serif" font-size="12" fill="#524B44">{escaped_nodes[0]}</text>
  </g>
  <path d="M 276 212 L 296 212" stroke="#D8431F" stroke-width="2.5" stroke-linecap="round"/>
  <polygon points="296,206 306,212 296,218" fill="#D8431F"/>
  <g transform="translate(308, 128)">
    <rect width="232" height="168" rx="14" fill="#FFFFFF" stroke="#D8431F" stroke-width="1.8"/>
    <circle cx="32" cy="34" r="14" fill="#D8431F"/>
    <text x="32" y="39" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="13" font-weight="700" fill="#FFFFFF">02</text>
    <text x="20" y="84" font-family="Inter, sans-serif" font-size="14" font-weight="700" fill="#171412">Core Process</text>
    <text x="20" y="112" font-family="Inter, sans-serif" font-size="12" fill="#524B44">{escaped_nodes[1]}</text>
  </g>
  <path d="M 548 212 L 568 212" stroke="#1E4FD6" stroke-width="2.5" stroke-linecap="round"/>
  <polygon points="568,206 578,212 568,218" fill="#1E4FD6"/>
  <g transform="translate(580, 128)">
    <rect width="224" height="168" rx="14" fill="#FFFFFF" stroke="#E2DACD" stroke-width="1.5"/>
    <circle cx="32" cy="34" r="14" fill="#EEF3FE" stroke="#1E4FD6" stroke-width="1.5"/>
    <text x="32" y="39" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="13" font-weight="700" fill="#1E4FD6">03</text>
    <text x="20" y="84" font-family="Inter, sans-serif" font-size="14" font-weight="700" fill="#171412">Outcome</text>
    <text x="20" y="112" font-family="Inter, sans-serif" font-size="12" fill="#524B44">{escaped_nodes[2]}</text>
  </g>
  <text x="36" y="334" font-family="Inter, sans-serif" font-size="11" fill="#7D746B">Grounded visual concept card · Exportable to SVG &amp; PDF</text>
</svg>"""


class VisualImageGenerator:
    """Generates AI illustrations (Gemini / OpenAI) with automatic editorial SVG fallback."""

    def __init__(self, *, settings: Settings, llm: LLMProvider) -> None:
        self._settings = settings
        self._llm = llm
        self._media_dir: Path = settings.generated_media_dir

    def _save_image_bytes(self, data: bytes, mime_type: str) -> tuple[str, str]:
        ext_map = {
            "image/png": "png",
            "image/jpeg": "jpg",
            "image/jpg": "jpg",
            "image/webp": "webp",
        }
        ext = ext_map.get(mime_type.lower().split(";")[0].strip(), "png")
        filename = f"vis_{uuid.uuid4().hex[:16]}.{ext}"
        target = self._media_dir / filename
        target.write_bytes(data)
        return filename, f"/api/v1/media/generated/{filename}"

    async def _try_gemini_image(self, prompt: str) -> tuple[bytes, str, str] | None:
        api_key = (self._settings.gemini_api_key or "").strip()
        if not api_key or self._settings.app_env == "test":
            return None

        client = genai.Client(api_key=api_key)
        styled_prompt = (
            f"Create a crisp, clean, high-clarity educational illustration for: {prompt}. "
            "Use an editorial modern textbook / infographic visual style on a clean warm ivory background, "
            "clear visual hierarchy, legible minimal labels, high contrast, zero watermarks."
        )

        # 1. Try native Gemini Flash Image generation (`generate_content` with IMAGE modality)
        for model_name in _GEMINI_IMAGE_MODELS:
            try:
                resp = await client.aio.models.generate_content(
                    model=model_name,
                    contents=styled_prompt,
                    config=types.GenerateContentConfig(
                        response_modalities=["TEXT", "IMAGE"],
                    ),
                )
                candidates = getattr(resp, "candidates", None) or []
                for cand in candidates:
                    content = getattr(cand, "content", None)
                    parts = getattr(content, "parts", None) or []
                    for part in parts:
                        inline = getattr(part, "inline_data", None)
                        if inline and getattr(inline, "data", None):
                            raw = inline.data
                            if isinstance(raw, str):
                                raw = base64.b64decode(raw)
                            mime = getattr(inline, "mime_type", None) or "image/png"
                            if isinstance(raw, (bytes, bytearray)) and len(raw) > 512:
                                return bytes(raw), mime, f"gemini:{model_name}"
            except Exception as exc:
                logger.debug("gemini_image_model_unavailable", model=model_name, error=str(exc)[:180])

        # 2. Fallback to Gemini Imagen 3
        try:
            img_resp = await client.aio.models.generate_images(
                model="imagen-3.0-generate-002",
                prompt=styled_prompt,
                config=types.GenerateImagesConfig(
                    number_of_images=1,
                    aspect_ratio="16:9",
                ),
            )
            images = getattr(img_resp, "generated_images", None) or []
            if images:
                img_obj = getattr(images[0], "image", None)
                img_bytes = getattr(img_obj, "image_bytes", None)
                if img_bytes and len(img_bytes) > 512:
                    return bytes(img_bytes), "image/png", "gemini:imagen-3"
        except Exception as exc:
            logger.debug("gemini_imagen_unavailable", error=str(exc)[:180])

        return None

    async def _try_openai_image(self, prompt: str) -> tuple[bytes, str, str] | None:
        api_key = (self._settings.openai_api_key or "").strip()
        if not api_key or self._settings.app_env == "test":
            return None

        base = (self._settings.openai_base_url or "https://api.openai.com/v1").rstrip("/")
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        for model in ("gpt-image-1", "dall-e-3"):
            try:
                payload: dict = {
                    "model": model,
                    "prompt": f"Clean editorial educational diagram illustration: {prompt}",
                    "n": 1,
                    "size": "1024x1024",
                }
                if model == "dall-e-3":
                    payload["response_format"] = "b64_json"
                async with httpx.AsyncClient(timeout=30.0) as client:
                    resp = await client.post(f"{base}/images/generations", headers=headers, json=payload)
                    if resp.status_code != 200:
                        continue
                    data = resp.json().get("data") or []
                    if data and data[0].get("b64_json"):
                        raw = base64.b64decode(data[0]["b64_json"])
                        return raw, "image/png", f"openai:{model}"
            except Exception as exc:
                logger.debug("openai_image_unavailable", model=model, error=str(exc)[:160])
        return None

    async def _generate_editorial_svg(self, prompt: str, context_hint: str = "") -> str:
        """Synthesize a crisp, illustrated custom SVG infographic via the primary LLM."""
        if self._llm.provider_name == "mock":
            return _build_fallback_svg(prompt, context_hint)

        svg_prompt = (
            "Design a crisp, visually rich, publication-grade educational SVG infographic "
            "explaining the topic below.\n\n"
            f"TOPIC / VISUAL BRIEF: {prompt}\n"
            + (f"GROUNDED CONTEXT: {context_hint[:600]}\n" if context_hint else "")
            + "\nSTRICT SVG DESIGN RULES:\n"
            "1. Output ONLY a single valid `<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 840 440\">...</svg>` element.\n"
            "2. Use an editorial Warm Ivory (`#FFFDF9` / `#F5F1E8`) background, Espresso dark text (`#171412`), "
            "Electric Vermilion (`#D8431F`) primary accents, Deep Cobalt (`#1E4FD6`) secondary accents, and Botanical Jade (`#127A52`) highlights.\n"
            "3. Include clear visual hierarchy: header title, structured cards/boxes/shapes, directional arrows, icons or mini-charts, and short readable labels (never overlapping text!).\n"
            "4. NEVER include `<script>`, `<foreignObject>`, inline event handlers (`onclick`, `onload`), or external image URLs.\n"
            "5. Ensure every text label fits comfortably inside its box with generous padding."
        )
        try:
            resp = await self._llm.generate(
                svg_prompt,
                system_prompt="You are an expert technical illustrator who produces clean, valid SVG diagrams.",
                temperature=0.25,
                max_tokens=2200,
            )
            cleaned = sanitize_svg(resp.content)
            if cleaned and len(cleaned) > 200:
                return cleaned
        except Exception as exc:
            logger.debug("llm_svg_generation_fallback", error=str(exc)[:160])

        return _build_fallback_svg(prompt, context_hint)

    async def generate_visual(
        self,
        prompt: str,
        *,
        context_hint: str = "",
        prefer_raster: bool = True,
    ) -> GeneratedVisual:
        """Generate a raster AI image (Gemini/OpenAI) with automatic editorial SVG fallback."""
        clean_prompt = " ".join(prompt.strip().split())[:420]
        caption = clean_prompt[:110]

        if prefer_raster:
            raster = await self._try_gemini_image(clean_prompt)
            if raster is None:
                raster = await self._try_openai_image(clean_prompt)
            if raster is not None:
                raw_bytes, mime, provider_tag = raster
                filename, url = self._save_image_bytes(raw_bytes, mime)
                logger.info(
                    "ai_visual_image_generated",
                    provider=provider_tag,
                    filename=filename,
                    bytes=len(raw_bytes),
                )
                return GeneratedVisual(
                    kind="image",
                    caption=caption,
                    provider=provider_tag,
                    image_url=url,
                    filename=filename,
                )

        svg_markup = await self._generate_editorial_svg(clean_prompt, context_hint=context_hint)
        logger.info("ai_visual_svg_generated", prompt=clean_prompt[:80])
        return GeneratedVisual(
            kind="svg",
            caption=caption,
            provider="svg_studio",
            svg_markup=svg_markup,
        )
