"""
===============================================================================
OFFLINE TESTS FOR MULTIMODAL IMAGES & SARVAM AI SPEECH (STT + TTS)
===============================================================================
Covers:
1. Sarvam Speech helpers: Markdown stripping for natural TTS, Indian script
   auto-detection (Hindi, Tamil, Telugu, English), sentence chunking & WAV
   concatenation.
2. `/api/speech/status`, `/api/speech/stt` (WAV upload), and `/api/speech/tts`
   (returns valid `RIFF...WAVE` audio).
3. Multimodal Chat (`/api/chat` with base64 PNG image — both image-only with
   empty text AND image combined with uploaded documents!).
4. Multimodal Document Ingestion (`POST /api/documents/upload` with a `.png`
   image -> Vision OCR extraction -> indexed & searchable!).
===============================================================================
"""

from __future__ import annotations

import base64
import io
import wave

import pytest

from app.providers.sarvam_speech import (
    _generate_mock_wav,
    clean_text_for_speech,
    concat_wav_bytes,
    detect_sarvam_language,
    split_tts_chunks,
)

# Valid 1x1 transparent PNG bytes
_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)


def test_speech_text_cleaning_script_detection_and_wav_concat() -> None:
    md = (
        "### Pricing Comparison\n\n"
        "- **NERV Project**: ₹494 per student [1]\n"
        "- **Interviewer.AI**: $199/mo [2] [3]\n\n"
        "| Plan | Cost |\n"
        "| --- | --- |\n"
        "| Starter | $199/mo |\n"
    )
    spoken = clean_text_for_speech(md)
    assert "###" not in spoken
    assert "**" not in spoken
    assert "[1]" not in spoken
    assert "---" not in spoken
    assert "NERV Project" in spoken
    assert "Starter, $199/mo" in spoken

    # Automatic Indian script language detection
    assert detect_sarvam_language("Hello, welcome to DocChat AI.") == "en-IN"
    assert detect_sarvam_language("नमस्ते, डॉकचैट एआई में आपका स्वागत है।") == "hi-IN"
    assert detect_sarvam_language("வணக்கம், இது தமிழ் உரை.") == "ta-IN"

    # Chunk splitting respects boundary limit
    long_text = " ".join(f"Sentence number {i} explains multimodal retrieval cleanly." for i in range(60))
    chunks = split_tts_chunks(long_text, max_chars=400)
    assert len(chunks) >= 3
    assert all(len(c) <= 400 for c in chunks)

    # WAV concatenation produces a single valid playable WAV of combined frame length
    w1 = _generate_mock_wav(0.1)
    w2 = _generate_mock_wav(0.15)
    combined = concat_wav_bytes([w1, w2])
    assert combined[:4] == b"RIFF"
    with wave.open(io.BytesIO(combined), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 16000
        assert wf.getnframes() == int(16000 * 0.25)


@pytest.mark.asyncio
async def test_speech_api_endpoints_status_stt_and_tts(api_client) -> None:
    # 1. Status endpoint
    status_resp = await api_client.get("/api/speech/status")
    assert status_resp.status_code == 200
    status_data = status_resp.json()
    assert status_data["enabled"] is True
    assert status_data["backend"] == "mock"
    assert len(status_data["speakers"]) >= 4

    # 2. STT endpoint with WAV upload
    wav_bytes = _generate_mock_wav(0.2)
    stt_resp = await api_client.post(
        "/api/speech/stt",
        files={"file": ("voice.wav", wav_bytes, "audio/wav")},
        data={"language_code": "unknown"},
    )
    assert stt_resp.status_code == 200
    stt_data = stt_resp.json()
    assert len(stt_data["transcript"]) > 5
    assert stt_data["language_code"] == "en-IN"

    # 3. TTS endpoint returns valid audio/wav bytes
    tts_resp = await api_client.post(
        "/api/speech/tts",
        json={
            "text": "Based on **your document** [1], the cost is ₹494.",
            "language_code": "auto",
            "speaker": "priya",
        },
    )
    assert tts_resp.status_code == 200
    assert tts_resp.headers["content-type"].startswith("audio/wav")
    assert tts_resp.headers["x-speech-speaker"] == "priya"
    assert tts_resp.content[:4] == b"RIFF"


@pytest.mark.asyncio
async def test_multimodal_chat_with_image_and_image_document_upload(api_client) -> None:
    img_b64 = base64.b64encode(_TINY_PNG).decode("ascii")

    # 1. Multimodal Chat with image-only (empty text query allowed when image attached!)
    chat_img_only = await api_client.post(
        "/api/chat",
        json={
            "query": "",
            "session_id": "mm_img_only",
            "images": [
                {
                    "filename": "pricing_chart.png",
                    "mime_type": "image/png",
                    "data_base64": f"data:image/png;base64,{img_b64}",
                }
            ],
        },
    )
    assert chat_img_only.status_code == 200
    body = chat_img_only.json()
    assert "pricing_chart.png" in body["answer"]

    # 2. Upload a PNG image directly into the Documents library (Vision OCR indexing!)
    upload_resp = await api_client.post(
        "/api/documents/upload",
        files={"file": ("architecture_diagram.png", _TINY_PNG, "image/png")},
        data={"chunking_strategy": "parent_child", "contextual_enrichment": "true"},
    )
    assert upload_resp.status_code == 200
    uploaded = upload_resp.json()
    assert uploaded["document"]["file_type"] == "png"
    assert uploaded["document"]["child_chunk_count"] >= 1

    # 3. Multimodal Chat combining an attached image + indexed document library!
    chat_combo = await api_client.post(
        "/api/chat",
        json={
            "query": "Compare this diagram with my uploaded visual document",
            "session_id": "mm_combo",
            "config": {"reranker_backend": "lexical"},
            "images": [
                {
                    "filename": "competitor_ui.png",
                    "mime_type": "image/png",
                    "data_base64": img_b64,
                }
            ],
        },
    )
    assert chat_combo.status_code == 200
    combo_data = chat_combo.json()
    assert "competitor_ui.png" in combo_data["answer"]
    assert len(combo_data["citations"]) >= 1
