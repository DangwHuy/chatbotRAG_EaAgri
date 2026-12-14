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


class DeepSeekPricingTests(unittest.TestCase):
    def setUp(self):
        import datetime as dt
        self.dt = dt
        self.offpeak = dt.datetime(2026, 12, 12, 15, 45, tzinfo=dt.timezone.utc)  # thứ 7
        self.peak = dt.datetime(2026, 12, 14, 2, 0, tzinfo=dt.timezone.utc)  # thứ 2, 9h VN
        self.evening = dt.datetime(2026, 12, 14, 12, 0, tzinfo=dt.timezone.utc)  # thứ 2, 19h VN

    def test_peak_windows(self):
        self.assertFalse(pricing.is_deepseek_peak(self.offpeak))
        self.assertTrue(pricing.is_deepseek_peak(self.peak))
        self.assertFalse(pricing.is_deepseek_peak(self.evening))
        self.assertTrue(pricing.is_deepseek_peak(self.dt.datetime(2026, 12, 14, 9, 59, tzinfo=self.dt.timezone.utc)))
        self.assertFalse(pricing.is_deepseek_peak(self.dt.datetime(2026, 12, 14, 4, 0, tzinfo=self.dt.timezone.utc)))

    def test_flash_prices(self):
        self.assertEqual(pricing.model_price("deepseek-flash", self.offpeak), (0.15, 0.60))
        self.assertEqual(pricing.model_price("deepseek-flash", self.peak), (0.30, 1.20))
        self.assertEqual(pricing.model_price("deepseek-chat", self.peak), (0.30, 1.20))
        # Gemini không có giờ cao điểm
        self.assertEqual(pricing.model_price("gemini-2.5-flash", self.peak), (0.30, 2.50))

    def test_real_ledger_example(self):
        # Câu 1,55 cr ngày 12/12: 7.217 vào / 1.209 ra
        off = pricing.cost_usd("deepseek-flash", 7217, 1209, now=self.offpeak)
        peak = pricing.cost_usd("deepseek-flash", 7217, 1209, now=self.peak)
        self.assertAlmostEqual(off, (7217 * 0.15 + 1209 * 0.60) / 1e6)
        self.assertAlmostEqual(peak, off * 2)

    def test_cache_hit_cheaper(self):
        full = pricing.cost_usd("deepseek-flash", 7000, 1000, now=self.offpeak)
        cached = pricing.cost_usd("deepseek-flash", 7000, 1000, cached_tokens=5000, now=self.offpeak)
        self.assertAlmostEqual(cached, (2000 * 0.15 + 5000 * 0.003 + 1000 * 0.60) / 1e6)
        self.assertLess(cached, full)
        # Gemini: không có giá lưu đệm riêng -> tính đủ
        self.assertEqual(
            pricing.cost_usd("gemini-2.5-flash", 1000, 100, cached_tokens=800),
            pricing.cost_usd("gemini-2.5-flash", 1000, 100),
        )

    def test_meter_reads_deepseek_cache(self):
        meter = pricing.UsageMeter(endpoint="/t")
        meter.add_from_usage("answer", "deepseek-flash",
                             {"input_tokens": 7000, "output_tokens": 1000, "cache_read_tokens": 5000})
        self.assertEqual(meter.calls[0].cached_tokens, 5000)
        self.assertEqual(meter.to_ledger()["calls"][0]["cached"], 5000)


class SpeechNotesTests(unittest.TestCase):
    def test_notes_and_brackets_removed(self):
        text = ("Bà con phun Metalaxyl (tên thương mại Ridomil) cho gốc. [Nguồn: Cục BVTV]\n"
                "Lưu ý: đeo khẩu trang khi phun.\n*Ghi chú: liều theo nhãn.*\nNguồn tham khảo: tài liệu A")
        out = tts.clean_for_speech(text)
        self.assertEqual(out, "Bà con phun Metalaxyl cho gốc.")


class FadeTests(unittest.TestCase):
    def test_fade_in_out_edges_quiet(self):
        from array import array
        pcm = array("h", [20000] * 1000).tobytes()
        out = array("h")
        out.frombytes(tts._fade(pcm, fade_in=True, fade_out=True))
        self.assertEqual(out[0], 0)
        self.assertEqual(out[-1], 0)
        self.assertEqual(out[500], 20000)
        self.assertEqual(len(out), 1000)


class TailArtifactTests(unittest.TestCase):
    def _pcm(self, levels):
        from array import array
        a = array("h")
        for lv in levels:  # mỗi mức = 10 ms sóng vuông biên độ lv
            a.extend([lv if i % 2 else -lv for i in range(240)])
        return a.tobytes()

    def test_trailing_burst_after_silence_is_cut(self):
        speech = [6000] * 50 + [300, 100, 50]
        pcm = self._pcm(speech + [17000, 17000, 26000])
        out = tts._trim_tail_artifact(pcm)
        self.assertEqual(len(out), len(self._pcm(speech)))

    def test_burst_starting_mid_window_is_cut(self):
        from array import array
        speech = self._pcm([6000] * 50 + [100, 80])
        a = array("h", [50] * 120 + [20000] * 120)  # nửa im, nửa nhiễu
        pcm = speech + a.tobytes() + self._pcm([18000, 26000])
        self.assertEqual(tts._trim_tail_artifact(pcm), speech)

    def test_loud_speech_to_the_end_is_kept(self):
        pcm = self._pcm([9000] * 80)
        self.assertEqual(tts._trim_tail_artifact(pcm), pcm)
