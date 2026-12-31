"""Dữ liệu vườn theo tài khoản đăng nhập, quyết toán ngay khi client ngắt, không lộ lỗi kỹ thuật."""
import asyncio
import json
import unittest
from unittest import mock

from fastapi import HTTPException

import api_server as srv

ME = {"uid": "toi"}


class TrustedUserTests(unittest.TestCase):
    def test_firebase_user_cannot_pick_other_user(self):
        self.assertEqual(srv._trusted_user_id(ME, "nguoi-khac"), "toi")
        self.assertEqual(srv._trusted_user_id(ME, None), "toi")

    def test_internal_server_can_choose_user(self):
        self.assertEqual(srv._trusted_user_id({"type": "api_key"}, " a "), "a")
        self.assertEqual(srv._trusted_user_id(None, "a"), "")

    def test_text_chat_reads_own_farm(self):
        retriever = mock.Mock(**{"invoke.return_value": []})
        with mock.patch.object(srv, "llms", {"gemini": mock.Mock()}), \
                mock.patch.object(srv, "retrievers", {"standard": retriever}), \
                mock.patch.object(srv, "analyze_user_intent", return_value="FARM_INFO"), \
                mock.patch.object(srv, "get_farm_context", return_value="") as farm:
            srv._prepare_text_chat_state(
                {"question": "Tôi có bao nhiêu vườn?", "userId": "nguoi-khac"}, None, ME)
        self.assertEqual(farm.call_args.args[0], "toi")

    def test_image_chat_reads_own_farm(self):
        with mock.patch.object(srv, "llms", {"gemini": mock.Mock()}), \
                mock.patch.object(srv, "retrievers", {}), \
                mock.patch.object(srv, "_call_yolo_predict", return_value={}), \
                mock.patch.object(srv, "get_farm_context", return_value="") as farm:
            try:
                srv._prepare_image_chat_state(
                    [("a.jpg", b"x", "image/jpeg")], "bệnh gì", "[]", "gemini",
                    "nguoi-khac", "nguoi-khac", None, ME)
            except Exception:
                pass  # chỉ cần biết đã đọc vườn của ai
        self.assertEqual(farm.call_args.args[0], "toi")


class PublicErrorTests(unittest.TestCase):
    def test_hides_technical_detail(self):
        self.assertEqual(srv._public_error(RuntimeError("http://noi-bo key")), srv.GENERIC_AI_ERROR)
        self.assertEqual(srv._public_error(HTTPException(500, "x")), srv.GENERIC_AI_ERROR)
        self.assertEqual(srv._public_error(HTTPException(400, "Thiếu ảnh")), "Thiếu ảnh")


class DisconnectBillingTests(unittest.TestCase):
    def _run(self, disconnect_after, spec, chunks=50):
        """Gọi /api/chat-stream qua ASGI, ngắt client sau [disconnect_after] khúc dữ liệu."""
        def fake_stream(llm, messages, meter):
            for i in range(chunks):
                yield f"chữ{i} "

        sent = []

        async def go():
            resp = await srv.chat_stream_endpoint({"question": "x"}, ME)
            gone = asyncio.Event()

            async def receive():
                await gone.wait()
                return {"type": "http.disconnect"}

            async def send(msg):
                if msg["type"] == "http.response.body" and msg.get("body"):
                    sent.append(json.loads(msg["body"]))
                    if len(sent) == disconnect_after:
                        gone.set()
                        if spec == "2.4":
                            raise OSError("client gone")
                        await asyncio.sleep(0.05)

            try:
                await resp({"type": "http", "asgi": {"spec_version": spec}}, receive, send)
            except Exception:
                pass

        done = mock.Mock()
        done.model_dump.return_value = {"answer": "ok"}
        with mock.patch.object(srv, "llms", {"gemini": 1}), \
                mock.patch.object(srv, "retrievers", {"standard": 1}), \
                mock.patch.object(srv, "_billing_reserve", return_value={"uid": "toi", "request_id": "r"}), \
                mock.patch.object(srv, "_prepare_text_chat_state", return_value={"selected_llm": 1, "messages": []}), \
                mock.patch.object(srv, "_build_text_chat_response", return_value=done), \
                mock.patch.object(srv, "_iter_llm_stream_chunks", fake_stream), \
                mock.patch.object(srv.billing, "finish", return_value=None) as finish, \
                mock.patch.object(srv.billing, "refund") as refund:
            asyncio.run(go())
            return finish.call_count, refund.call_count, sent

    def test_settles_once_when_client_leaves(self):
        for spec in ("2.3", "2.4"):
            finish, refund, sent = self._run(4, spec)
            self.assertEqual((finish, refund), (1, 0), spec)
            self.assertLess(len(sent), 50, spec)

    def test_normal_answer_is_billed_once(self):
        finish, refund, sent = self._run(10_000, "2.3", chunks=3)
        self.assertEqual((finish, refund), (1, 0))
        self.assertEqual(sent[-1]["type"], "done")


if __name__ == "__main__":
    unittest.main()
