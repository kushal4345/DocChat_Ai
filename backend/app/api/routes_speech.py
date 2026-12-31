"""
===============================================================================
SPEECH ROUTES — SARVAM AI STT (Saaras) & TTS (Bulbul)
===============================================================================
Endpoints:
- GET  /api/speech/status -> Available voices, languages & configuration state
- POST /api/speech/stt    -> Multipart audio upload -> transcribed text
- POST /api/speech/tts    -> Text JSON payload -> WAV speech audio bytes
===============================================================================
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile, status
from pydantic import BaseModel, Field

from app.api.deps import ServiceContainer, get_container
from app.core.auth import get_current_user_or_none
from app.models.schemas import UserRecord

router = APIRouter(prefix="/api/speech", tags=["Speech (Sarvam STT & TTS)"])


class STTResponse(BaseModel):
    transcript: str
    language_code: str
    language_probability: float | None = None
    backend: str = "sarvam"


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=8000)
    language_code: str | None = Field(default="auto")
    speaker: str | None = Field(default=None)
    pace: float = Field(default=1.0, ge=0.5, le=2.0)


@router.get("/status")
async def speech_status(
    container: ServiceContainer = Depends(get_container),  # noqa: B008
    _current_user: UserRecord | None = Depends(get_current_user_or_none),  # noqa: B008
) -> dict[str, Any]:
    """Return configured Sarvam STT/TTS capability status, speakers, and languages."""
    return container.speech.status_payload()


@router.post("/stt", response_model=STTResponse)
async def speech_to_text(
    file: UploadFile = File(...),  # noqa: B008
    language_code: str | None = Form(default="unknown"),
    container: ServiceContainer = Depends(get_container),  # noqa: B008
    _current_user: UserRecord | None = Depends(get_current_user_or_none),  # noqa: B008
) -> STTResponse:
    """Transcribe a recorded voice clip using Sarvam AI Saaras STT."""
    audio_bytes = await file.read()
    try:
        result = await container.speech.transcribe(
            audio_bytes=audio_bytes,
            filename=file.filename or "recording.wav",
            content_type=file.content_type or "audio/wav",
            language_code=language_code,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc

    return STTResponse(
        transcript=result.transcript,
        language_code=result.language_code,
        language_probability=result.language_probability,
        backend=result.backend,
    )


@router.post("/tts")
async def text_to_speech(
    request: TTSRequest,
    container: ServiceContainer = Depends(get_container),  # noqa: B008
    _current_user: UserRecord | None = Depends(get_current_user_or_none),  # noqa: B008
) -> Response:
    """Synthesize spoken WAV audio from chat message text using Sarvam AI Bulbul TTS."""
    try:
        result = await container.speech.synthesize(
            text=request.text,
            language_code=request.language_code,
            speaker=request.speaker,
            pace=request.pace,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc

    return Response(
        content=result.audio_bytes,
        media_type=result.content_type,
        headers={
            "Cache-Control": "private, max-age=300",
            "X-Speech-Language": result.language_code,
            "X-Speech-Speaker": result.speaker,
            "X-Speech-Backend": result.backend,
        },
    )
