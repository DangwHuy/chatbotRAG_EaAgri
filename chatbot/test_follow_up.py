"""Kiểm tra phần hỏi lại: chỉ lấy câu hỏi AI chủ động đặt, lựa chọn khớp câu hỏi."""
import unittest

import api_server as srv


class FollowUpTests(unittest.TestCase):
    def test_generic_closing_question_is_ignored(self):
        answer = (
            "Sầu riêng cần tưới đủ nước mùa khô.\n\n"
            "Bà con cần hỗ trợ thêm thông tin về kỹ thuật chăm sóc hay phòng trừ sâu bệnh nào trên cây sầu riêng không?"
        )
        self.assertEqual(srv.extract_follow_up_questions(answer), [])

    def test_explicit_section_with_options(self):
        answer = (
            "Có thể là bệnh thán thư.\n\n**Cần hỏi thêm:**\n"
            "- Vết bệnh xuất hiện chủ yếu ở đâu? [Lá non / Lá già / Thân cành / Trái]\n"
            "- Bà con đã phun thuốc gì chưa? [Chưa phun / Thuốc gốc đồng / Thuốc khác]\n"
        )
        qs = srv.extract_follow_up_questions(answer)
        self.assertEqual(len(qs), 2)
        opts = srv.build_follow_up_options(qs)
        self.assertEqual(opts[0]["question"], "Vết bệnh xuất hiện chủ yếu ở đâu?")
        self.assertEqual(opts[0]["options"], ["Lá non", "Lá già", "Thân cành", "Trái"])
        self.assertEqual(opts[1]["options"], ["Chưa phun", "Thuốc gốc đồng", "Thuốc khác"])
        self.assertNotIn("Cần hỏi thêm", srv.finalize_answer(answer, qs))

    def test_generic_question_inside_section_dropped(self):
        answer = "Ok.\n\nCần hỏi thêm:\n- Bà con cần hỗ trợ thêm gì không?\n"
        self.assertEqual(srv.extract_follow_up_questions(answer), [])


if __name__ == "__main__":
    unittest.main()
