"""Unit test cho pricing.py và phần logic thuần của billing.py (không cần Firestore).

Chạy: python -m unittest test_billing -v
"""

import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import billing
import pricing
from pricing import UsageMeter


class PricingTests(unittest.TestCase):
    def test_model_price_prefix_match(self):
        self.assertEqual(pricing.model_price("models/gemini-2.5-flash"), (0.30, 2.50))
        self.assertEqual(pricing.model_price("gemini-2.5-flash-lite"), (0.10, 0.40))
        # Giá gốc (thấp điểm); giờ cao điểm DeepSeek x2 kiểm tra ở test_tts.DeepSeekPricingTests
        self.assertEqual(pricing._base_model_price("deepseek-chat"), (0.15, 0.60))
        self.assertEqual(pricing._base_model_price("deepseek-flash"), (0.15, 0.60))
        self.assertEqual(pricing._base_model_price("deepseek-v4-pro"), (0.66, 1.98))
        self.assertEqual(pricing.model_price("mystery-model"), pricing.FALLBACK_PRICE_USD_PER_M)

    def test_to_credits_is_fractional_by_cost(self):
        self.assertEqual(pricing.to_credits(0), 0)
        self.assertEqual(pricing.to_credits(5.8), 0.12)     # câu rất ngắn
        self.assertEqual(pricing.to_credits(26.95), 0.54)   # câu thường
        self.assertEqual(pricing.to_credits(50), 1.0)
        self.assertEqual(pricing.to_credits(50.01), 1.01)   # làm tròn lên ở mức 0,01
        self.assertEqual(pricing.to_credits(137.2), 2.75)

    def test_longer_answer_costs_more_credits(self):
        short, long_ = UsageMeter(), UsageMeter()
        short.add("answer", "gemini-2.5-flash", 1200, 150)
        long_.add("answer", "gemini-2.5-flash", 1200, 1500)
        self.assertLess(short.credits, long_.credits)
        self.assertLess(short.credits, 1)

    def test_typical_text_question_is_about_two_credits(self):
        m = UsageMeter(endpoint="/api/chat")
        m.add("intent", "gemini-2.5-flash", 500, 10)
        m.add("embedding", "gemini-embedding", 40, 0, estimated=True)
        m.add("answer", "gemini-2.5-flash", 6000, 500)
        # ~$0.0033 * 26000 ≈ 86đ -> ~1,73 credits (lẻ, không làm tròn theo lượt)
        self.assertAlmostEqual(m.credits, pricing.to_credits(m.total_cost_vnd))
        self.assertTrue(1.5 < m.credits < 2)
        self.assertEqual(m.main_model, "gemini-2.5-flash")
        self.assertTrue(m.llm_called)

    def test_image_question_includes_surcharge(self):
        m = UsageMeter(endpoint="/api/chat-with-images", images=3)
        m.add("answer", "gemini-2.5-flash", 9000, 900)
        expected_vnd = pricing.usd_to_vnd(pricing.cost_usd("gemini-2.5-flash", 9000, 900)) + 3 * pricing.IMAGE_SURCHARGE_VND
        self.assertAlmostEqual(m.total_cost_vnd, expected_vnd)
        self.assertEqual(m.credits, pricing.to_credits(expected_vnd))

    def test_fallback_estimate_when_no_usage(self):
        m = UsageMeter()
        m.add_from_usage("answer", "deepseek-chat", None, fallback_input="a" * 400, fallback_output="b" * 40)
        self.assertEqual((m.input_tokens, m.output_tokens), (100, 10))
        self.assertTrue(m.estimated)

    def test_empty_meter_costs_nothing(self):
        self.assertEqual(UsageMeter().credits, 0)


class StreamMeteringTests(unittest.TestCase):
    """_iter_llm_stream_chunks phải cộng usage của các chunk, kể cả khi client ngắt."""

    @classmethod
    def setUpClass(cls):
        try:
            import api_server  # noqa: F401
        except Exception as exc:  # thiếu thư viện nặng thì bỏ qua nhóm test này
            raise unittest.SkipTest(f"Không import được api_server: {exc}")
        cls.api = api_server

    class FakeLLM:
        model = "gemini-2.5-flash"

        def stream(self, messages):
            yield SimpleNamespace(content="Xin ", usage_metadata={"input_tokens": 5000, "output_tokens": 2})
            yield SimpleNamespace(content="chào", usage_metadata={"input_tokens": 0, "output_tokens": 3})
            yield SimpleNamespace(content="", usage_metadata={"input_tokens": 0, "output_tokens": 95})

    def test_sums_chunk_usage(self):
        meter = UsageMeter()
        text = "".join(self.api._iter_llm_stream_chunks(self.FakeLLM(), [], meter))
        self.assertEqual(text, "Xin chào")
        self.assertEqual((meter.input_tokens, meter.output_tokens), (5000, 100))
        self.assertFalse(meter.estimated)

    def test_records_partial_usage_on_disconnect(self):
        meter = UsageMeter()
        gen = self.api._iter_llm_stream_chunks(self.FakeLLM(), [], meter)
        next(gen)
        gen.close()
        self.assertEqual(len(meter.calls), 1)
        self.assertEqual(meter.input_tokens, 5000)


class WalletLogicTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 12, tzinfo=timezone.utc)
        self.wallet = billing.new_wallet("expert", now=self.now)

    def test_new_wallet_has_plan_credits(self):
        self.assertEqual(self.wallet["planCredits"], 240)
        self.assertEqual(self.wallet["periodEnd"], datetime(2027, 1, 12, tzinfo=timezone.utc))

    def test_reserve_settle_charges_plan_first_then_topup(self):
        self.wallet["planCredits"] = 2
        self.wallet["topupCredits"] = 10
        held = billing.apply_reserve(self.wallet, "r1", 4, now_ts=0)
        self.assertEqual(held, 4)
        self.assertEqual(billing.balance(self.wallet), 8)
        split = billing.apply_settle(self.wallet, "r1", 2.37)
        self.assertEqual(split, {"charged": 2.37, "fromPlan": 2, "fromTopup": 0.37})
        self.assertEqual((self.wallet["planCredits"], self.wallet["topupCredits"]), (0, 9.63))
        self.assertEqual(billing.held_total(self.wallet), 0)

    def test_many_small_charges_have_no_float_drift(self):
        self.wallet["planCredits"] = 30
        for i in range(100):
            billing.apply_reserve(self.wallet, f"r{i}", 3, now_ts=0)
            billing.apply_settle(self.wallet, f"r{i}", 0.13)
        self.assertEqual(self.wallet["planCredits"], 17.0)

    def test_insufficient_credits_blocks(self):
        self.wallet["planCredits"] = 0
        with self.assertRaises(billing.InsufficientCredits):
            billing.apply_reserve(self.wallet, "r1", 4, now_ts=0)

    def test_overdraft_is_capped(self):
        self.wallet["planCredits"] = 1
        billing.apply_reserve(self.wallet, "r1", 4, now_ts=0)
        split = billing.apply_settle(self.wallet, "r1", 50)
        self.assertEqual(split["charged"], 1 + pricing.MAX_OVERDRAFT_CREDITS)
        self.assertEqual(self.wallet["planCredits"], -pricing.MAX_OVERDRAFT_CREDITS)

    def test_concurrent_holds_cannot_overspend(self):
        self.wallet["planCredits"] = 5
        billing.apply_reserve(self.wallet, "r1", 4, now_ts=0)
        billing.apply_reserve(self.wallet, "r2", 4, now_ts=0)  # chỉ còn 1 -> giữ 1
        self.assertEqual(billing.balance(self.wallet), 0)
        with self.assertRaises(billing.InsufficientCredits):
            billing.apply_reserve(self.wallet, "r3", 4, now_ts=0)

    def test_stale_holds_expire(self):
        billing.apply_reserve(self.wallet, "r1", 4, now_ts=0)
        billing.expire_stale_holds(self.wallet, now_ts=billing.HOLD_TTL_SECONDS + 1)
        self.assertEqual(billing.held_total(self.wallet), 0)

    def test_monthly_renewal_resets_plan_keeps_topup(self):
        self.wallet["planCredits"] = 12
        self.wallet["topupCredits"] = 40
        later = self.now + timedelta(days=75)
        self.assertTrue(billing.apply_renewal(self.wallet, now=later))
        self.assertEqual(self.wallet["planCredits"], 240)
        self.assertEqual(self.wallet["topupCredits"], 40)
        self.assertLessEqual(self.wallet["periodStart"], later)
        self.assertGreater(self.wallet["periodEnd"], later)

    def test_no_renewal_mid_period(self):
        self.wallet["planCredits"] = 12
        self.assertFalse(billing.apply_renewal(self.wallet, now=self.now + timedelta(days=10)))
        self.assertEqual(self.wallet["planCredits"], 12)

    def _sub(self, tier, start_days=0, end_days=30):
        return {
            "membership_tier": tier,
            "subscription_start_date": self.now + timedelta(days=start_days),
            "subscription_end_date": self.now + timedelta(days=end_days),
        }

    def test_plan_sync_upgrade_grants_full_credits(self):
        w = billing.new_wallet("free", now=self.now)
        billing.apply_plan_sync(w, {}, now=self.now)
        w["planCredits"] = 3
        w["topupCredits"] = 50
        self.assertTrue(billing.apply_plan_sync(w, self._sub("PRO"), now=self.now))
        self.assertEqual((w["planId"], w["planCredits"], w["topupCredits"]), ("farm", 750, 50))
        # Cùng gói, cùng ngày bắt đầu -> không cấp lại
        w["planCredits"] = 10
        self.assertFalse(billing.apply_plan_sync(w, self._sub("PRO"), now=self.now + timedelta(days=3)))
        self.assertEqual(w["planCredits"], 10)
        # Mua lại (ngày bắt đầu mới) -> cấp lại
        self.assertTrue(billing.apply_plan_sync(w, self._sub("PRO", start_days=20, end_days=50), now=self.now + timedelta(days=20)))
        self.assertEqual(w["planCredits"], 750)

    def test_expired_paid_plan_falls_back_to_free(self):
        w = billing.new_wallet("free", now=self.now)
        billing.apply_plan_sync(w, self._sub("EXPERT"), now=self.now)
        self.assertEqual(w["planId"], "expert")
        billing.apply_plan_sync(w, self._sub("EXPERT"), now=self.now + timedelta(days=31))
        self.assertEqual((w["planId"], w["planCredits"]), ("free", 15))

    def test_enterprise_is_not_charged(self):
        w = billing.new_wallet("free", now=self.now)
        billing.apply_plan_sync(w, self._sub("ENTERPRISE"), now=self.now)
        self.assertEqual(billing.apply_reserve(w, "r1", 4, now_ts=0), 0)
        self.assertEqual(billing.apply_settle(w, "r1", 7)["charged"], 0)
        self.assertTrue(billing.public_wallet(w)["unlimited"])

    def test_fixed_credits_meter(self):
        m = UsageMeter(images=2, fixed_credits=1)
        m.add("detection", "yolo-internal", 0, 0)
        self.assertEqual(m.credits, 1)

    def test_topup_grant(self):
        billing.apply_grant_topup(self.wallet, 100)
        self.assertEqual(self.wallet["topupCredits"], 100)

    def test_uid_from_auth(self):
        self.assertEqual(billing.uid_from_auth({"uid": "abc"}), "abc")
        self.assertIsNone(billing.uid_from_auth({"type": "api_key", "user": "trusted_client"}))
        self.assertIsNone(billing.uid_from_auth({"type": "disabled"}))


if __name__ == "__main__":
    unittest.main()
