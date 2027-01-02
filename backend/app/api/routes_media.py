"""
===============================================================================
GENERATED VISUAL MEDIA API ROUTES (AI Illustrations & On-Demand Visuals)
===============================================================================
Serves AI-generated PNG/JPEG/WEBP illustrations created during chat or on demand
with strict filename validation (zero path traversal) and immutable caching.
===============================================================================
"""

from __future__ import annotations

import re

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.api.deps import ServiceContainer, get_container
from app.core.auth import get_current_user_or_none
from app.models.schemas import UserRecord

router = APIRouter(prefix="/api/v1/media", tags=["Media"])

_SAFE_MEDIA_FILENAME_RE = re.compile(r"^[a-zA-Z0-9_-]{6,80}\.(png|jpg|jpeg|webp)$")
_MEDIA_TYPES = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
}


class GenerateVisualRequest(BaseModel):
    prompt: str = Field(..., min_length=3, max_length=500)
    context_hint: str = Field(default="", max_length=1000)


class GenerateVisualResponse(BaseModel):
    kind: str
    caption: str
    provider: str
    image_url: str | None = None
    svg_markup: str | None = None
    markdown: str


@router.get("/generated/{filename}")
async def get_generated_media(
    filename: str,
    container: ServiceContainer = Depends(get_container),  # noqa: B008
):
    """Serve a previously generated AI illustration safely by validated filename."""
    match = _SAFE_MEDIA_FILENAME_RE.match(filename)
    if not match:
        raise HTTPException(status_code=400, detail="Invalid media filename.")

    media_dir = container.settings.generated_media_dir.resolve()
    target = (media_dir / filename).resolve()

    if target.parent != media_dir or not target.is_file():
        raise HTTPException(status_code=404, detail="Generated image not found.")

    ext = match.group(1).lower()
    return FileResponse(
        path=target,
        media_type=_MEDIA_TYPES.get(ext, "image/png"),
        headers={"Cache-Control": "public, max-age=86400"},
    )


@router.post("/generate-image", response_model=GenerateVisualResponse)
async def generate_visual_endpoint(
    payload: GenerateVisualRequest,
    container: ServiceContainer = Depends(get_container),  # noqa: B008
    _user: UserRecord | None = Depends(get_current_user_or_none),  # noqa: B008
) -> GenerateVisualResponse:
    """Generate an educational AI image (or editorial SVG fallback) on demand."""
    visual = await container.image_generator.generate_visual(
        payload.prompt,
        context_hint=payload.context_hint,
    )
    return GenerateVisualResponse(
        kind=visual.kind,
        caption=visual.caption,
        provider=visual.provider,
        image_url=visual.image_url,
        svg_markup=visual.svg_markup,
        markdown=visual.to_markdown(),
    )
