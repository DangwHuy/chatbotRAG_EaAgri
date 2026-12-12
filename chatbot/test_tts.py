"""Kiểm tra giọng đọc: làm sạch chữ, cắt đoạn, giá TTS, chế độ giọng nói."""
import unittest
from unittest import mock

import pricing
import tts
import api_server as srv


class TtsTextTests(unittest.TestCase):
    def test_clean_markdown(self):
        out = tts.clean_for_speech("### Nguyên nhân\n- **Thiếu đạm** 🌱\n- Thối rễ [xem](https://x.vn)")
        self.assertNotIn("*", out)
        self.assertNotIn("#", out)
        self.assertNotIn("http", out)
        self.assertNotIn("🌱", out)
        self.assertIn("Thiếu đạm", out)
        self.assertIn("Thối rễ xem", out)

    def test_split_first_chunk_short(self):
        text = " ".join(f"Câu số {i} nói về cách chăm sóc cây cà phê trong mùa khô." for i in range(20))
        chunks = tts.split_for_speech(text)
        self.assertGreater(len(chunks), 2)
        self.assertLessEqual(len(chunks[0]), 180)
        self.assertTrue(all(len(c) <= tts.TTS_CHUNK_CHARS for c in chunks))
        self.assertEqual(" ".join(chunks).replace("  ", " "), tts.clean_for_speech(text))

    def test_pcm_to_wav_header(self):
        wav = tts.pcm_to_wav(b"\x00\x00" * 24000)
        self.assertTrue(wav.startswith(b"RIFF"))
        self.assertEqual(len(wav), 44 + 48000)


class TtsPricingTests(unittest.TestCase):
    def test_price_before_2027(self):
        with mock.patch.object(pricing, "_today_iso", return_value="2026-12-12"):
            self.assertEqual(pricing.model_price("gemini-3.8-flash-lite-tts"), (0.50, 6.00))
            # 30 giây âm thanh = 750 token -> 0,0045 USD = 117 đ -> 2,34 credits
            self.assertEqual(pricing.to_credits(pricing.usd_to_vnd(
                pricing.cost_usd("gemini-3.8-flash-lite-tts", 0, 750))), 2.34)

    def test_price_from_2027(self):
        with mock.patch.object(pricing, "_today_iso", return_value="2027-01-01"):
            self.assertEqual(pricing.model_price("gemini-3.8-flash-lite-tts"), (1.00, 12.00))
            self.assertEqual(pricing.model_price("gemini-2.5-flash"), (0.30, 2.50))


class VoiceModeTests(unittest.TestCase):
    def test_payload_flag(self):
        req = srv.normalize_chat_payload({"question": "Lá vàng", "voice_mode": True})
        self.assertTrue(req["voice_mode"])
        self.assertFalse(srv.normalize_chat_payload({"question": "Lá vàng"})["voice_mode"])


if __name__ == "__main__":
    unittest.main()
