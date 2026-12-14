"""Giọng đọc tự nhiên tiếng Việt cho chế độ trò chuyện bằng giọng nói (Gemini TTS).

App gửi từng đoạn câu trả lời lên /api/tts, server trả về WAV (PCM 16-bit mono 24 kHz).
Chi phí tính theo token thật Gemini báo về (chữ vào, âm thanh ra) qua UsageMeter.
"""
from __future__ import annotations

import io
import os
import re
import wave
from typing import Any, Dict, List, Optional, Tuple

TTS_MODEL = os.getenv("TTS_MODEL", "gemini-3.8-flash-lite-tts")
TTS_VOICE = os.getenv("TTS_VOICE", "Kore")
# Giọng app được phép chọn (giọng tiếng Việt nghe rõ khi thử)
ALLOWED_VOICES = {"Kore", "Charon", "Leda", "Aoede"}
TTS_SAMPLE_RATE = 24000
TTS_MAX_CHARS = int(os.getenv("TTS_MAX_CHARS", "600"))  # mỗi request /api/tts
TTS_CHUNK_CHARS = 400  # cỡ đoạn app nên gửi để phát đoạn đầu sớm

# Không gắn lời dặn giọng đọc trước nội dung: model TTS bản lite đọc luôn lời dặn đó
# (âm thanh dài gấp ~3 lần, tốn gấp ~3 tiền). Chỉ gửi đúng chữ cần đọc.

_client = None


def _get_client():
    global _client
    if _client is None:
        from google import genai

        _client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))
    return _client


def clean_for_speech(text: str) -> str:
    """Bỏ markdown, link, emoji để giọng đọc không đọc ký hiệu."""
    s = str(text or "")
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", s)  # ảnh markdown
    s = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", s)  # link -> chữ
    s = re.sub(r"https?://\S+", " ", s)
    s = re.sub(r"`{1,3}[^`]*`{1,3}", " ", s)
    # Ghi chú không cần đọc: dòng "Lưu ý / Ghi chú / Nguồn ...", phần trong ngoặc
    s = re.sub(r"^\s*[*_>]*\s*(?:lưu ý|ghi chú|chú thích|nguồn(?: tham khảo)?)\b.*$", "", s, flags=re.M | re.I)
    s = re.sub(r"\s*\([^()]*\)", "", s)
    s = re.sub(r"\s*\[[^\[\]]*\]", "", s)
    s = re.sub(r"^\s{0,3}#{1,6}\s*", "", s, flags=re.M)  # tiêu đề
    s = re.sub(r"^\s*(?:[-*•+]|\d+[.)])\s+", "", s, flags=re.M)  # gạch đầu dòng
    s = re.sub(r"[*_~>|#]", "", s)
    s = re.sub(r"[\U0001F000-\U0001FAFF☀-➿️]", "", s)  # emoji
    s = re.sub(r"\s*\n+\s*", ". ", s)
    s = re.sub(r"\.\s*\.", ".", s)
    s = re.sub(r"\s{2,}", " ", s)
    return s.strip(" .") + ("." if s.strip(" .") else "")


def split_for_speech(text: str, max_chars: int = TTS_CHUNK_CHARS) -> List[str]:
    """Cắt theo câu thành các đoạn <= max_chars (đoạn đầu ngắn để phát sớm)."""
    clean = clean_for_speech(text)
    if not clean:
        return []
    sentences = [x.strip() for x in re.split(r"(?<=[.!?…])\s+", clean) if x.strip()]
    chunks: List[str] = []
    cur = ""
    first_limit = min(max_chars, 180)
    for sent in sentences:
        limit = first_limit if not chunks else max_chars
        while len(sent) > max_chars:  # câu quá dài: cắt ở dấu phẩy / khoảng trắng
            cut = sent.rfind(",", 0, max_chars)
            cut = cut if cut > 40 else sent.rfind(" ", 0, max_chars)
            cut = cut if cut > 0 else max_chars
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(sent[: cut + 1].strip())
            sent = sent[cut + 1 :].strip()
        if cur and len(cur) + 1 + len(sent) > limit:
            chunks.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        chunks.append(cur)
    return chunks


def pcm_to_wav(pcm: bytes, sample_rate: int = TTS_SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


def _usage_dict(resp: Any) -> Dict[str, Any]:
    um = getattr(resp, "usage_metadata", None)
    if not um:
        return {}
    return {
        "model": TTS_MODEL,
        "input_tokens": int(getattr(um, "prompt_token_count", 0) or 0),
        "output_tokens": int(
            (getattr(um, "candidates_token_count", 0) or 0)
            or (getattr(um, "total_token_count", 0) or 0) - (getattr(um, "prompt_token_count", 0) or 0)
        ),
    }


def synthesize(text: str, voice: Optional[str] = None) -> Tuple[bytes, Dict[str, Any]]:
    """Tạo giọng đọc cho một đoạn chữ. Trả (wav_bytes, usage)."""
    from google.genai import types

    speech = clean_for_speech(text)
    if not speech:
        raise ValueError("empty text")
    resp = _get_client().models.generate_content(
        model=TTS_MODEL,
        contents=speech,
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice or TTS_VOICE)
                )
            ),
        ),
    )
    pcm = b""
    for cand in resp.candidates or []:
        for part in (cand.content.parts if cand.content else []) or []:
            data = getattr(getattr(part, "inline_data", None), "data", None)
            if data:
                pcm += data
    if not pcm:
        raise RuntimeError("TTS returned no audio")
    usage = _usage_dict(resp)
    if not usage.get("output_tokens"):
        # Gemini tính 25 token / giây âm thanh
        usage = {
            "model": TTS_MODEL,
            "input_tokens": usage.get("input_tokens") or max(1, len(speech) // 4),
            "output_tokens": round(len(pcm) / 2 / TTS_SAMPLE_RATE * 25),
            "estimated": True,
        }
    return pcm_to_wav(pcm), usage
