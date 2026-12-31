"""
===============================================================================
SARVAM AI SPEECH SERVICE (Saaras STT + Bulbul TTS)
===============================================================================
Production Speech Integration for DocChat AI:
- **Speech-to-Text (STT)**: `POST https://api.sarvam.ai/speech-to-text`
  Uses Sarvam `saaras:v4` with automatic language detection (`language_code="unknown"`)
  supporting English + 11 Indian languages & code-mixed speech (e.g. Hinglish).
- **Text-to-Speech (TTS)**: `POST https://api.sarvam.ai/text-to-speech`
  Uses Sarvam `bulbul:v3` with automatic Markdown stripping (citations `[1]`,
  tables, bold markers, URLs -> clean natural spoken prose), automatic Indian
  script detection (`hi-IN`, `ta-IN`, `te-IN`, `bn-IN`, `gu-IN`, `kn-IN`,
  `ml-IN`, `pa-IN`, `od-IN`, `en-IN`), long-text sentence chunking, and
  seamless WAV audio concatenation!
- **Offline Test Support**: Deterministic mock audio & transcript in
  `app_env == "test"` (or custom injected async handlers) so pytest runs
  100% offline with zero network calls.
===============================================================================
"""

from __future__ import annotations

import base64
import io
import math
import re
import struct
import wave
from dataclasses import dataclass
from typing import Any

import httpx

from app.core.config import Settings
from app.core.logging import get_logger

logger = get_logger(__name__)

MAX_TTS_CHUNK_CHARS = 1800
MAX_TTS_TOTAL_CHARS = 6000
MAX_AUDIO_UPLOAD_BYTES = 15 * 1024 * 1024

SUPPORTED_TTS_LANGUAGES: dict[str, str] = {
    "auto": "Auto-detect",
    "en-IN": "English (India)",
    "hi-IN": "Hindi",
    "bn-IN": "Bengali",
    "ta-IN": "Tamil",
    "te-IN": "Telugu",
    "mr-IN": "Marathi",
    "gu-IN": "Gujarati",
    "kn-IN": "Kannada",
    "ml-IN": "Malayalam",
    "pa-IN": "Punjabi",
    "od-IN": "Odia",
}

SUPPORTED_TTS_SPEAKERS: list[dict[str, str]] = [
    {"id": "shubh", "label": "Shubh", "gender": "male"},
    {"id": "priya", "label": "Priya", "gender": "female"},
    {"id": "ritu", "label": "Ritu", "gender": "female"},
    {"id": "rahul", "label": "Rahul", "gender": "male"},
    {"id": "rohan", "label": "Rohan", "gender": "male"},
    {"id": "neha", "label": "Neha", "gender": "female"},
]

_VALID_SPEAKER_IDS = {s["id"] for s in SUPPORTED_TTS_SPEAKERS}

_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_CITATION_RE = re.compile(r"\s*\[\d+\]")
_URL_RE = re.compile(r"https?://\S+")
_TABLE_SEP_RE = re.compile(r"^\s*\|?(\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$", re.MULTILINE)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+")


def clean_text_for_speech(text: str) -> str:
    """
    Strip Markdown formatting, inline `[1]` citation brackets, code blocks,
    and table borders so TTS reads answers aloud like a natural human voice.
    """
    if not text:
        return ""
    s = _CODE_BLOCK_RE.sub(" (code snippet omitted) ", text)
    s = _MD_LINK_RE.sub(r"\1", s)
    s = _INLINE_CODE_RE.sub(r"\1", s)
    s = _CITATION_RE.sub("", s)
    s = _URL_RE.sub("", s)
    s = _TABLE_SEP_RE.sub("", s)

    spoken_lines: list[str] = []
    for raw_line in s.splitlines():
        ln = raw_line.strip()
        if not ln:
            continue
        # Remove Markdown heading hashes, blockquotes, and bullet prefixes
        ln = re.sub(r"^#{1,6}\s+", "", ln)
        ln = re.sub(r"^>\s*", "", ln)
        ln = re.sub(r"^[-*•]\s+", "", ln)
        # Turn Markdown table rows into readable comma-separated clauses
        if "|" in ln:
            cells = [c.strip() for c in ln.strip("|").split("|") if c.strip()]
            ln = ", ".join(cells)
        # Remove bold/italic asterisks & underscores
        ln = ln.replace("**", "").replace("__", "")
        ln = re.sub(r"(?<!\w)\*([^*]+)\*(?!\w)", r"\1", ln)
        ln = " ".join(ln.split())
        if ln:
            if ln[-1] not in ".!?।,:;":
                ln += "."
            spoken_lines.append(ln)

    cleaned = " ".join(spoken_lines)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned[:MAX_TTS_TOTAL_CHARS]


def detect_sarvam_language(text: str, default_lang: str = "en-IN") -> str:
    """
    Detect Indian Unicode script ranges in `text` so Sarvam Bulbul speaks Hindi,
    Tamil, Telugu, Bengali, Gujarati, Kannada, Malayalam, Punjabi, or Odia
    answers in the matching native language automatically!
    """
    script_counts: dict[str, int] = {
        "hi-IN": 0,
        "bn-IN": 0,
        "pa-IN": 0,
        "gu-IN": 0,
        "od-IN": 0,
        "ta-IN": 0,
        "te-IN": 0,
        "kn-IN": 0,
        "ml-IN": 0,
    }
    for ch in text:
        cp = ord(ch)
        if 0x0900 <= cp <= 0x097F:
            script_counts["hi-IN"] += 1
        elif 0x0980 <= cp <= 0x09FF:
            script_counts["bn-IN"] += 1
        elif 0x0A00 <= cp <= 0x0A7F:
            script_counts["pa-IN"] += 1
        elif 0x0A80 <= cp <= 0x0AFF:
            script_counts["gu-IN"] += 1
        elif 0x0B00 <= cp <= 0x0B7F:
            script_counts["od-IN"] += 1
        elif 0x0B80 <= cp <= 0x0BFF:
            script_counts["ta-IN"] += 1
        elif 0x0C00 <= cp <= 0x0C7F:
            script_counts["te-IN"] += 1
        elif 0x0C80 <= cp <= 0x0CFF:
            script_counts["kn-IN"] += 1
        elif 0x0D00 <= cp <= 0x0D7F:
            script_counts["ml-IN"] += 1

    best_lang, best_count = max(script_counts.items(), key=lambda kv: kv[1])
    if best_count >= 5:
        return best_lang
    return default_lang if default_lang in SUPPORTED_TTS_LANGUAGES and default_lang != "auto" else "en-IN"


def split_tts_chunks(text: str, max_chars: int = MAX_TTS_CHUNK_CHARS) -> list[str]:
    """Split cleaned text at sentence boundaries under Sarvam's character limit."""
    if len(text) <= max_chars:
        return [text] if text else []

    sentences = _SENT_SPLIT_RE.split(text)
    chunks: list[str] = []
    current = ""
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            for i in range(0, len(sent), max_chars):
                chunks.append(sent[i : i + max_chars].strip())
            continue
        candidate = f"{current} {sent}".strip() if current else sent
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sent
    if current:
        chunks.append(current)
    return chunks


def concat_wav_bytes(wav_blobs: list[bytes]) -> bytes:
    """Concatenate one or more PCM WAV byte blobs seamlessly into a single WAV file."""
    valid = [b for b in wav_blobs if b]
    if not valid:
        return b""
    if len(valid) == 1:
        return valid[0]

    frames: list[bytes] = []
    params = None
    for blob in valid:
        with wave.open(io.BytesIO(blob), "rb") as wf:
            if params is None:
                params = wf.getparams()
            frames.append(wf.readframes(wf.getnframes()))

    if params is None:
        return valid[0]

    out = io.BytesIO()
    with wave.open(out, "wb") as wf:
        wf.setnchannels(params.nchannels)
        wf.setsampwidth(params.sampwidth)
        wf.setframerate(params.framerate)
        wf.writeframes(b"".join(frames))
    return out.getvalue()


def _generate_mock_wav(duration_seconds: float = 0.25) -> bytes:
    """Generate a tiny valid 16kHz mono PCM WAV for deterministic offline tests."""
    sample_rate = 16000
    num_samples = int(sample_rate * duration_seconds)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        data = b"".join(
            struct.pack("<h", int(400 * math.sin(2 * math.pi * 440 * i / sample_rate)))
            for i in range(num_samples)
        )
        wf.writeframes(data)
    return buf.getvalue()


@dataclass
class STTResult:
    """Structured Speech-to-Text output."""

    transcript: str
    language_code: str
    language_probability: float | None = None
    backend: str = "sarvam"


@dataclass
class TTSResult:
    """Structured Text-to-Speech output."""

    audio_bytes: bytes
    content_type: str
    language_code: str
    speaker: str
    backend: str = "sarvam"


class SarvamSpeechService:
    """Async Sarvam AI Speech-to-Text (Saaras) & Text-to-Speech (Bulbul) client."""

    def __init__(self, settings: Settings, *, force_mock: bool = False) -> None:
        self._settings = settings
        self._force_mock = force_mock

    @property
    def is_mock(self) -> bool:
        return self._force_mock or self._settings.app_env == "test"

    @property
    def is_configured(self) -> bool:
        return self.is_mock or bool((self._settings.sarvam_api_key or "").strip())

    @property
    def backend_name(self) -> str:
        if self.is_mock:
            return "mock"
        return "sarvam" if self.is_configured else "unconfigured"

    def status_payload(self) -> dict[str, Any]:
        return {
            "enabled": self.is_configured,
            "backend": self.backend_name,
            "stt_model": self._settings.sarvam_stt_model,
            "tts_model": self._settings.sarvam_tts_model,
            "default_speaker": self._settings.sarvam_tts_default_speaker,
            "default_language": self._settings.sarvam_tts_default_language,
            "speakers": SUPPORTED_TTS_SPEAKERS,
            "languages": [
                {"code": code, "label": label}
                for code, label in SUPPORTED_TTS_LANGUAGES.items()
            ],
        }

    async def transcribe(
        self,
        *,
        audio_bytes: bytes,
        filename: str = "recording.wav",
        content_type: str = "audio/wav",
        language_code: str | None = None,
    ) -> STTResult:
        """Transcribe recorded speech via Sarvam Saaras STT."""
        if not audio_bytes:
            raise ValueError("Audio file is empty.")
        if len(audio_bytes) > MAX_AUDIO_UPLOAD_BYTES:
            raise ValueError("Audio recording exceeds the 15 MB limit.")

        if self.is_mock:
            return STTResult(
                transcript="Summarize the main highlights from my uploaded documents.",
                language_code=(
                    language_code
                    if language_code and language_code not in ("auto", "unknown")
                    else "en-IN"
                ),
                language_probability=0.99,
                backend="mock",
            )

        api_key = (self._settings.sarvam_api_key or "").strip()
        if not api_key:
            raise RuntimeError(
                "Sarvam AI speech is not configured. Set SARVAM_API_KEY in .env."
            )

        lang_param = (
            "unknown"
            if not language_code or language_code in ("auto", "unknown")
            else language_code
        )
        url = f"{self._settings.sarvam_base_url.rstrip('/')}/speech-to-text"
        headers = {"api-subscription-key": api_key}
        form_data = {
            "model": self._settings.sarvam_stt_model,
            "language_code": lang_param,
            "mode": "transcribe",
        }
        files = {
            "file": (filename or "recording.wav", audio_bytes, content_type or "audio/wav")
        }

        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(url, headers=headers, data=form_data, files=files)
            if resp.status_code != 200:
                logger.warning(
                    "sarvam_stt_error",
                    status=resp.status_code,
                    detail=resp.text[:300],
                )
                raise RuntimeError(
                    f"Sarvam STT failed ({resp.status_code}): {resp.text[:220]}"
                )
            payload = resp.json()

        transcript = str(payload.get("transcript") or "").strip()
        detected_lang = str(payload.get("language_code") or "en-IN")
        prob_raw = payload.get("language_probability")
        prob = float(prob_raw) if isinstance(prob_raw, (int, float)) else None
        return STTResult(
            transcript=transcript,
            language_code=detected_lang,
            language_probability=prob,
            backend="sarvam",
        )

    async def synthesize(
        self,
        *,
        text: str,
        language_code: str | None = None,
        speaker: str | None = None,
        pace: float = 1.0,
    ) -> TTSResult:
        """Convert assistant/user text into natural WAV speech via Sarvam Bulbul TTS."""
        cleaned = clean_text_for_speech(text)
        if not cleaned:
            raise ValueError("No speakable text found in message.")

        resolved_lang = (
            detect_sarvam_language(cleaned, self._settings.sarvam_tts_default_language)
            if not language_code or language_code == "auto"
            else (
                language_code
                if language_code in SUPPORTED_TTS_LANGUAGES
                else self._settings.sarvam_tts_default_language
            )
        )
        chosen_speaker = (speaker or self._settings.sarvam_tts_default_speaker).strip().lower()
        if chosen_speaker not in _VALID_SPEAKER_IDS:
            chosen_speaker = self._settings.sarvam_tts_default_speaker

        clamped_pace = max(0.5, min(2.0, float(pace)))

        if self.is_mock:
            return TTSResult(
                audio_bytes=_generate_mock_wav(0.2),
                content_type="audio/wav",
                language_code=resolved_lang,
                speaker=chosen_speaker,
                backend="mock",
            )

        api_key = (self._settings.sarvam_api_key or "").strip()
        if not api_key:
            raise RuntimeError(
                "Sarvam AI speech is not configured. Set SARVAM_API_KEY in .env."
            )

        chunks = split_tts_chunks(cleaned, max_chars=MAX_TTS_CHUNK_CHARS)
        url = f"{self._settings.sarvam_base_url.rstrip('/')}/text-to-speech"
        headers = {
            "api-subscription-key": api_key,
            "Content-Type": "application/json",
        }

        wav_parts: list[bytes] = []
        async with httpx.AsyncClient(timeout=30.0) as client:
            for chunk in chunks:
                body: dict[str, Any] = {
                    "text": chunk,
                    "target_language_code": resolved_lang,
                    "speaker": chosen_speaker,
                    "model": self._settings.sarvam_tts_model,
                    "pace": clamped_pace,
                }
                resp = await client.post(url, headers=headers, json=body)
                if resp.status_code != 200:
                    # Fallback to default verified speaker if a persona was rejected
                    if chosen_speaker != self._settings.sarvam_tts_default_speaker:
                        body["speaker"] = self._settings.sarvam_tts_default_speaker
                        chosen_speaker = self._settings.sarvam_tts_default_speaker
                        resp = await client.post(url, headers=headers, json=body)
                if resp.status_code != 200:
                    logger.warning(
                        "sarvam_tts_error",
                        status=resp.status_code,
                        detail=resp.text[:300],
                    )
                    raise RuntimeError(
                        f"Sarvam TTS failed ({resp.status_code}): {resp.text[:220]}"
                    )
                data = resp.json()
                audios = data.get("audios") or []
                if not audios:
                    raise RuntimeError("Sarvam TTS returned no audio payload.")
                wav_parts.append(base64.b64decode(audios[0]))

        combined_wav = concat_wav_bytes(wav_parts)
        return TTSResult(
            audio_bytes=combined_wav,
            content_type="audio/wav",
            language_code=resolved_lang,
            speaker=chosen_speaker,
            backend="sarvam",
        )
