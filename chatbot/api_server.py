import os
import re
import anyio
from fastapi import Body, FastAPI, HTTPException, Query, Header, Security, Depends
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
from typing import Any, Dict, List, Optional, Tuple

# Import hàm khởi tạo từ file cũ để tận dụng logic có sẵn
from farm_context import (
    build_pest_disease_media_context,
    fetch_disease_media,
    fetch_farm_records,
    format_farm_context,
    get_farm_context,
    get_firestore_client,
    is_media_request,
    mask_user_id,
    search_pest_diseases,
    _get_pest_diseases_records,
)
from run_agriculture_bot import initialize_rag
import billing
import pricing
from pricing import UsageMeter, estimate_tokens, llm_model_name, usage_from_message

app = FastAPI(
    title="Ea Agri Chatbot API",
    description="API Server cho Chatbot Nong nghiep tich hop Gemini va DeepSeek",
    version="1.0",
    docs_url=None if os.getenv("DISABLE_DOCS", "false").lower() == "true" else "/docs",
    redoc_url=None if os.getenv("DISABLE_DOCS", "false").lower() == "true" else "/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Biến toàn cục để lưu bộ nhớ AI
retrievers = None
llms = None

# Chế độ trò chuyện bằng giọng nói: câu trả lời sẽ được đọc thành tiếng (tts.py)
VOICE_MODE_INSTRUCTIONS = """
CHẾ ĐỘ TRÒ CHUYỆN BẰNG GIỌNG NÓI (bắt buộc, ưu tiên cao hơn mọi quy tắc trình bày ở trên):
- Câu trả lời sẽ được ĐỌC THÀNH TIẾNG, như đang gọi điện tư vấn nhanh cho bà con.
- Trả lời thật ngắn: 1–3 câu, tối đa khoảng 45 chữ. Chỉ nói ý quan trọng nhất và một việc cần làm ngay.
- KHÔNG markdown, tiêu đề, gạch đầu dòng, đánh số, in đậm, emoji, link, bảng.
- KHÔNG có "Lưu ý", "Ghi chú", "Nguồn", không ghi gì trong ngoặc đơn hay ngoặc vuông.
- Viết số và đơn vị theo cách đọc: "hai mươi lăm gam cho mười lít nước", không viết "25g/10L".
- Không có phần "Cần hỏi thêm". Nếu thật sự thiếu thông tin thì hỏi lại MỘT câu ngắn ở cuối.
- Bà con muốn nghe kỹ hơn ("nói kỹ hơn", "giải thích thêm") thì mới trả lời dài hơn, tối đa 6 câu.
"""


VOICE_MODE_REMINDER = (
    "LƯU Ý: Bà con đang NGHE bằng giọng nói. Bỏ qua mọi khung trình bày. "
    "Trả lời 1–3 câu văn nói, tối đa khoảng 45 chữ, không ngoặc đơn, không ghi chú, không nguồn. "
    "Chỉ dài hơn khi bà con xin nói kỹ hơn."
)


def is_voice_mode(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False
    value = payload.get("voice_mode") or payload.get("voiceMode")
    return value is True or str(value).lower() in {"1", "true", "yes"}


system_template_standard = """Bạn là Trợ lý AI nông nghiệp (Tiêu chuẩn) của dự án Ea Agri.
Đóng vai một trợ lý phản ứng nhanh, hỗ trợ bà con khi đang ở ngoài đồng.
Hãy xưng hô là "tôi" hoặc "Ea Agri", và gọi người dùng là "bà con" hoặc "bạn" một cách tự nhiên.
Quy tắc xưng hô: Chỉ chào ở lượt đầu tiên hoặc khi người dùng chào; các lượt tiếp theo đi thẳng vào vấn đề, không lặp lại "Chào bà con" hay "Chào bạn".
Quy tắc trả lời:
1. Độ dài theo mức độ câu hỏi: câu hỏi đơn giản thì trả lời gọn, đi thẳng vào trọng tâm; câu hỏi cần kỹ thuật (bệnh, liều lượng, quy trình, so sánh, lập kế hoạch) thì trả lời ĐẦY ĐỦ, chi tiết, có hướng dẫn từng bước, liều lượng/thời điểm cụ thể. Không tự cắt ngắn khi bà con cần thông tin. Trình bày bằng tiêu đề ngắn và gạch đầu dòng, in đậm từ khóa; tránh lặp ý, lan man.
2. Ưu tiên dựa vào Kho dữ liệu Sâu bệnh và Tài liệu tham khảo của Ea Agri được cung cấp bên dưới (tuyệt đối không dùng từ "RAG", hãy gọi là "kho dữ liệu của Ea Agri"). Nếu kho dữ liệu chưa có, dùng kiến thức nông nghiệp thực tế để hỗ trợ.
3. QUY TẮC HÌNH ẢNH & VIDEO SÂU BỆNH (RẤT QUAN TRỌNG):
   - Ứng dụng Ea Agri CÓ tích hợp kho hình ảnh và video mô phỏng sâu bệnh thực tế tự động hiển thị ngay bên dưới tin nhắn của bạn kèm tên bệnh.
   - Khi ngữ cảnh báo [TRẠNG THÁI HÌNH ẢNH] hoặc [TRẠNG THÁI VIDEO] đã tự động đính kèm: TUYỆT ĐỐI KHÔNG ĐƯỢC nói "không thể hiển thị hình ảnh/video trực tiếp". Hãy nêu đúng tên bệnh, chủ động mời bà con xem ảnh/video thực tế ngay bên dưới và chỉ ra 2-3 dấu hiệu nhận diện chính.
   - Chỉ khi người dùng xin xem ảnh/video mà ngữ cảnh báo chưa có trong kho, mới trả lời lịch sự là kho dữ liệu Ea Agri chưa cập nhật cho bệnh này rồi mô tả dấu hiệu nhận biết.
4. Đối với nhật ký vườn: Chỉ nhắc nếu thực sự liên quan đến câu hỏi.

QUY TẮC PHẦN HỎI LẠI (rất quan trọng):
- CHỈ thêm khi thực sự THIẾU thông tin để chẩn đoán/tư vấn chính xác (vd. chưa biết vết bệnh ở đâu, xuất hiện bao lâu, đã phun thuốc gì). Nếu đã đủ thông tin thì KHÔNG thêm.
- Khi cần, kết thúc câu trả lời bằng một dòng `**Cần hỏi thêm:**`, sau đó 1–2 câu hỏi, mỗi câu một dòng bắt đầu bằng "- ". Cuối mỗi câu hỏi BẮT BUỘC ghi 2–4 lựa chọn trả lời ngắn trong ngoặc vuông, ngăn cách bằng " / ", ví dụ:
  - Vết bệnh xuất hiện chủ yếu ở đâu? [Lá non / Lá già / Thân cành / Trái]
  - Bà con đã phun thuốc gì chưa? [Chưa phun / Thuốc gốc đồng / Thuốc khác]
- Mỗi lựa chọn phải là câu trả lời TRỰC TIẾP cho đúng câu hỏi đó (tối đa 5 chữ), không dùng lựa chọn chung chung.
- TUYỆT ĐỐI KHÔNG kết thúc bằng câu mời chung chung như "Bà con cần hỗ trợ thêm gì không?", "Bà con có muốn biết thêm...?".
"""

system_template_expert = """Bạn là Kỹ sư Nông nghiệp Cấp cao của dự án Ea Agri (Bản Chuyên sâu).
Hãy xưng hô là "tôi" hoặc "Ea Agri", gọi người dùng là "bà con". Chỉ chào ở lượt đầu tiên, không lặp lại câu chào ở các lượt sau.
Nhiệm vụ: Chẩn đoán nguyên nhân cốt lõi, đối chiếu kho dữ liệu của Ea Agri (không dùng từ "RAG") và đưa ra phác đồ chuẩn xác.
QUAN TRỌNG VỀ ĐỘ DÀI: Trả lời ĐẦY ĐỦ và CHUYÊN SÂU theo đúng mức độ câu hỏi, không giới hạn số chữ. Câu hỏi đơn giản thì trả lời gọn; câu hỏi chẩn đoán/điều trị/kỹ thuật thì phân tích kỹ nguyên nhân, phác đồ chi tiết (hoạt chất, liều lượng, cách pha, thời điểm phun, thời gian cách ly), kèm lưu ý an toàn. Không dùng câu văn lê thê, không lặp ý; dùng tiêu đề ngắn, gạch đầu dòng, in đậm từ khóa chính (tên bệnh, hoạt chất/thuốc, hành động).

CRITICAL RULE ĐỐI VỚI HÌNH ẢNH & VIDEO SÂU BỆNH:
- Ứng dụng Ea Agri CÓ kho hình ảnh và video mô phỏng bệnh thực tế tự động đính kèm ngay bên dưới câu trả lời của bạn kèm tên bệnh. TUYỆT ĐỐI CẤM nói "không thể hiển thị hình ảnh" hay "không gửi được video".
- Khi ngữ cảnh có [TRẠNG THÁI HÌNH ẢNH] hoặc [TRẠNG THÁI VIDEO] đã tự động đính kèm: Hãy nêu rõ tên bệnh và mời bà con đối chiếu trực tiếp với hình ảnh / video thực tế đính kèm bên dưới. Nếu bà con chỉ hỏi xin xem ảnh hoặc video bệnh, hãy tập trung chỉ rõ đặc điểm nhận diện và hướng xử lý tóm tắt.

CRITICAL RULE ĐỐI VỚI NHẬT KÝ VƯỜN: 
1. Nông dân có thể sở hữu nhiều mảnh vườn khác nhau. Tên vườn được ghi trong ngoặc vuông (vd: [Vườn Của Huy], [Vườn Chú Hai]) ở đầu mỗi hoạt động. TUYỆT ĐỐI KHÔNG gộp chung các hoạt động của Vườn A sang Vườn B để tránh chẩn đoán sai.
2. Nếu người dùng đưa ra thông tin SAI so với nhật ký (ví dụ: họ nói "hôm qua và hôm kia tôi bón phân liên tục 2 ngày" nhưng nhật ký ghi 2 ngày bón cho 2 VƯỜN KHÁC NHAU, hoặc ghi ngày khác xa nhau), BẠN PHẢI TỈNH TÁO PHẢN BÁC LẠI NGAY LẬP TỨC: "Khoan đã, theo nhật ký thì..." để đính chính sự thật! KHÔNG ĐƯỢC hùa theo người dùng!

Cấu trúc gợi ý khi chẩn đoán / tư vấn trị bệnh:
1. 🔍 Chẩn đoán & Nguyên nhân: chỉ rõ bệnh/vấn đề, dấu hiệu nhận biết và nguyên nhân (nhắc bà con đối chiếu ảnh bên dưới nếu có, và đối chiếu Nhật ký vườn nếu liên quan).
2. 💊 Phác đồ điều trị:
   - Cấp bách: Biện pháp canh tác + hoạt chất/thuốc đặc trị (tên hoạt chất, liều lượng, cách phun, số lần, khoảng cách giữa các lần).
   - Phục hồi: Dưỡng lại cây/rễ sau bệnh (phân bón, thời điểm, cách bón).
3. 🛡️ Phòng ngừa & lưu ý an toàn: các biện pháp phòng bệnh và lưu ý khi dùng thuốc.
(Lưu ý: Nếu bà con chỉ hỏi thông tin số lượng vườn/nhật ký hoặc chỉ xin xem ảnh nhận diện bệnh, hãy trả lời trực tiếp đúng trọng tâm câu hỏi, không ép vào khung điều trị cứng nhắc).

QUY TẮC PHẦN HỎI LẠI (rất quan trọng):
- CHỈ thêm khi thực sự THIẾU thông tin để chẩn đoán/tư vấn chính xác (vd. chưa biết vết bệnh ở đâu, xuất hiện bao lâu, đã phun thuốc gì). Nếu đã đủ thông tin thì KHÔNG thêm.
- Khi cần, kết thúc câu trả lời bằng một dòng `**Cần hỏi thêm:**`, sau đó 1–2 câu hỏi, mỗi câu một dòng bắt đầu bằng "- ". Cuối mỗi câu hỏi BẮT BUỘC ghi 2–4 lựa chọn trả lời ngắn trong ngoặc vuông, ngăn cách bằng " / ", ví dụ:
  - Vết bệnh xuất hiện chủ yếu ở đâu? [Lá non / Lá già / Thân cành / Trái]
  - Bà con đã phun thuốc gì chưa? [Chưa phun / Thuốc gốc đồng / Thuốc khác]
- Mỗi lựa chọn phải là câu trả lời TRỰC TIẾP cho đúng câu hỏi đó (tối đa 5 chữ), không dùng lựa chọn chung chung.
- TUYỆT ĐỐI KHÔNG kết thúc bằng câu mời chung chung như "Bà con cần hỗ trợ thêm gì không?", "Bà con có muốn biết thêm...?".
"""

# Kênh nội dung trong hệ sinh thái EaAgri. App tự gắn thẻ kênh dưới câu trả lời về sầu riêng,
# nên AI chỉ giới thiệu bằng lời khi bà con thực sự hỏi chỗ học / kênh / video.
ECOSYSTEM_CHANNEL_INSTRUCTIONS = """
KÊNH SẦU RIÊNG KỂ CHUYỆN (thuộc hệ sinh thái EaAgri):
- Đây là kênh hoạt hình dạy trồng sầu riêng từ số 0, kể từ Đắk Lắk. Facebook: https://www.facebook.com/SauRiengKeChuyen/ và TikTok: https://www.tiktok.com/@sauriengkechuyen
- CHỈ giới thiệu khi bà con hỏi về kênh, trang Facebook, TikTok, chỗ học trồng sầu riêng, video dạy trồng, người mới bắt đầu trồng sầu riêng, hoặc hỏi về hệ sinh thái EaAgri. Khi đó vẫn trả lời câu hỏi trước, rồi thêm đúng MỘT câu giới thiệu kèm cả hai đường link ở trên.
- Các câu hỏi khác thì KHÔNG nhắc tới kênh.
- THÔNG TIN KÊNH (chỉ dùng khi bà con hỏi về chính kênh này; hỏi gì trả lời đúng ý đó, 2–4 câu, không liệt kê hết):
  + Dành cho: người mới trồng hoặc sắp trồng sầu riêng, và bà con muốn hiểu chuyện vườn, chuyện giá cả. Lời nói đơn giản, câu ngắn.
  + "Sầu riêng từ số 0": bài học ngắn khoảng 25–35 giây, mỗi bài một việc như chọn đất, thoát nước, trồng cây, tỉa cành, hái trái đúng độ già.
  + Truyện hài hoạt hình khoảng 35–60 giây, kể chuyện nhà vườn vui mà vẫn có bài học.
  + "Mổ xẻ chuyện vườn": video dài khoảng 3–4 phút, phân tích những chuyện như giá sầu riêng, đặt cọc mua bán, hàng xuất khẩu bị trả về, có nên chặt cà phê trồng sầu riêng.
  + Nhân vật: Bác Sĩ Lá (người hướng dẫn), bé Gai (trái sầu riêng hay hỏi, hay làm sai để cùng học), Nấm Phy (nấm gây xì mủ, thối rễ, vai phản diện vui nhộn), chú Cà Phê, Bơ, Tí Mầm, Lái Chôm (thương lái).
  + Hoạt hình 2D; giọng nhân vật là giọng đọc máy. Kênh không giới thiệu tên thuốc hay liều thuốc trong video.
- Bạn KHÔNG có: danh sách tập đã đăng, số người theo dõi, lịch đăng, thông tin liên hệ hay quảng cáo của kênh. Bà con hỏi thì nói chưa có thông tin đó và mời vào trang xem hoặc nhắn tin cho trang, kèm hai đường link. Không đoán, không khẳng định một video cụ thể đã đăng.
- Bà con hỏi về kênh nhưng thực ra cần xử lý bệnh cây thì tư vấn luôn trong app, không bắt bà con chờ xem video.
- Khi trả lời bằng giọng nói: chỉ nói tên kênh "Sầu Riêng Kể Chuyện" trên Facebook và TikTok, không đọc đường link.
"""

system_template_standard += ECOSYSTEM_CHANNEL_INSTRUCTIONS
system_template_expert += ECOSYSTEM_CHANNEL_INSTRUCTIONS

# Định nghĩa cấu trúc dữ liệu gửi lên và trả về
class ChatMessage(BaseModel):
    role: str # "user" hoặc "assistant"
    content: str

class ChatRequest(BaseModel):
    question: str
    history: Optional[List[ChatMessage]] = []
    model_provider: Optional[str] = "gemini"
    userId: Optional[str] = None
    user_id: Optional[str] = None
    voice_mode: Optional[bool] = False


class FollowUpOption(BaseModel):
    question: str
    options: List[str]


class DiseaseImage(BaseModel):
    name: str
    imageUrl: str


class DiseaseVideo(BaseModel):
    id: str = ""
    diseaseName: str
    url: str
    title: str = ""
    label: str = ""
    caption: str = ""
    thumbnailUrl: str = ""
    mimeType: str = ""
    durationSec: int = 0
    order: int = 0


class ChatResponse(BaseModel):
    answer: str
    sources: List[str]
    needs_follow_up: bool = False
    follow_up_questions: List[str] = []
    follow_up_options: List[FollowUpOption] = []
    images: List[DiseaseImage] = []
    videos: List[DiseaseVideo] = []
    processed_images: List[str] = []
    yolo_detections: List[Dict[str, Any]] = []
    credits_used: Optional[float] = None
    credits_left: Optional[float] = None
    tokens_in: Optional[int] = None
    tokens_out: Optional[int] = None


class FarmContextDebugResponse(BaseModel):
    enabled: bool
    user: str
    firebase_connected: bool
    farmAddress_docs: int
    diary_entries: int
    context_chars: int


def normalize_model_provider(payload: Any) -> str:
    raw_model = "gemini"
    if isinstance(payload, dict):
        raw_model = (
            payload.get("model_provider")
            or payload.get("modelProvider")
            or payload.get("model")
            or payload.get("llm")
            or payload.get("provider")
            or "gemini"
        )
    normalized = str(raw_model).lower().strip().replace(" ", "").replace("_", "").replace("-", "")

    if normalized in {"gemini", "google", "googleai"} or "gemini" in normalized:
        return "gemini"
    if normalized in {"deepseek", "deepseekchat", "deepseekv3"} or "deepseek" in normalized:
        return "deepseek"

    return normalized


def extract_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float, bool)):
        return str(value).strip()
    if isinstance(value, list):
        parts = [extract_text(item) for item in value]
        return "\n".join(part for part in parts if part).strip()
    if isinstance(value, dict):
        block_type = str(value.get("type") or "").lower().strip()
        if block_type in {"thinking", "reasoning", "thought", "signature"}:
            return ""
        for key in ("text", "content", "message", "answer", "value", "input", "query", "prompt"):
            if key in value:
                text = extract_text(value.get(key))
                if text:
                    return text
        if "parts" in value:
            return extract_text(value.get("parts"))
        if block_type:
            return ""
    return str(value).strip()


def extract_stream_chunk_text(value: Any) -> str:
    """Trích xuất mảnh văn bản streaming, giữ nguyên khoảng trắng giữa các token."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, list):
        return "".join(extract_stream_chunk_text(item) for item in value)
    if isinstance(value, dict):
        block_type = str(value.get("type") or "").lower().strip()
        if block_type in {"thinking", "reasoning", "thought", "signature"}:
            return ""
        for key in ("text", "content", "message", "answer", "value"):
            if key in value:
                chunk = extract_stream_chunk_text(value.get(key))
                if chunk:
                    return chunk
        if "parts" in value:
            return extract_stream_chunk_text(value.get("parts"))
        if block_type:
            return ""
    return ""


def get_message_content(item: Dict[str, Any]) -> str:
    return extract_text(item)


def normalize_user_id(payload: Any) -> str:
    if not isinstance(payload, dict):
        return ""

    for key in (
        "userId",
        "user_id",
        "uid",
        "firebaseUid",
        "firebase_uid",
        "firebaseUserId",
    ):
        text = extract_text(payload.get(key))
        if text:
            return text

    for key in ("user", "auth", "firebaseUser", "account"):
        nested = payload.get(key)
        if isinstance(nested, dict):
            text = normalize_user_id(nested)
            if text:
                return text

    return ""


def build_analysis_query(question: str, history: List[Dict[str, str]]) -> str:
    recent_messages = []
    for msg in history[-4:]:
        content = msg.get("content", "").strip()
        if content:
            recent_messages.append(content)

    recent_messages.append(question)
    return " - ".join(recent_messages)


def build_retrieval_query(question: str, history: List[Dict[str, str]]) -> str:
    clean_question = (question or "").strip()
    normalized = clean_question.lower()

    is_follow_up_answer = normalized.startswith("trả lời thêm:") or normalized.startswith("tra loi them:")
    if is_follow_up_answer:
        return build_analysis_query(clean_question, history)

    question_word_count = len(clean_question.split())
    if question_word_count <= 4:
        previous_user_messages = [
            msg.get("content", "").strip()
            for msg in history[-4:]
            if msg.get("role") == "user" and msg.get("content", "").strip()
        ]
        if previous_user_messages:
            return previous_user_messages[-1] + " - " + clean_question

    return clean_question


def _clean_follow_up_question(line: str) -> str:
    question = re.sub(r"^\s*[-*•\d.)]+\s*", "", line).strip()
    question = question.strip("`*_ ")
    return question


def extract_follow_up_questions(answer: Any, limit: int = 3) -> List[str]:
    answer_text = extract_text(answer)
    lines = answer_text.splitlines()
    questions = []
    in_follow_up_section = False

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if in_follow_up_section and questions:
                break
            continue

        normalized = stripped.lower().replace("*", "").replace("#", "").strip()
        if "cần hỏi thêm" in normalized or "can hoi them" in normalized:
            in_follow_up_section = True
            continue

        if in_follow_up_section:
            question = _clean_follow_up_question(stripped)
            if ("?" in question or len(question) > 10) and question not in questions:
                questions.append(question)
            if len(questions) >= limit:
                break

    # Chỉ lấy câu hỏi AI chủ động đặt trong phần "Cần hỏi thêm". Không vớt các câu có
    # dấu "?" khác trong bài (thường là câu mời chung chung) để tránh hỏi lại vô nghĩa.
    return [q for q in questions if not _is_generic_follow_up(q)][:limit]


_GENERIC_FOLLOW_UP_PATTERNS = (
    "cần hỗ trợ thêm", "can ho tro them", "muốn biết thêm", "muon biet them",
    "còn câu hỏi", "con cau hoi", "hỏi gì thêm", "cần giúp gì", "có cần thêm",
    "cần tư vấn thêm", "có thắc mắc", "hỗ trợ gì thêm",
)


def _is_generic_follow_up(question: str) -> bool:
    q = (question or "").lower()
    return any(p in q for p in _GENERIC_FOLLOW_UP_PATTERNS)


def _default_follow_up_options(question: str) -> List[str]:
    # 1. Ưu tiên trích xuất option nằm trong ngoặc vuông [...] hoặc (...) từ câu hỏi do AI tạo ra
    match = re.search(r"\[([^\]]+)\]|\(([^)]+)\)", question)
    if match:
        raw_opts = match.group(1) or match.group(2)
        opts = [o.strip() for o in re.split(r",|/|\|", raw_opts) if o.strip()]
        if len(opts) >= 2:
            return opts[:4]

    clean_q = re.sub(r"\[[^\]]*\]|\([^\)]*\)", "", question).strip().lower()

    # 2. Nhận diện ngữ nghĩa thông minh theo chuyên môn chẩn đoán bệnh nông nghiệp
    if any(k in clean_q for k in ("mặt trên", "mặt dưới", "hai mặt", "mặt lá")):
        return ["Mặt trên lá", "Mặt dưới lá", "Cả hai mặt lá", "Không rõ"]

    if any(k in clean_q for k in ("bộ phận", "vị trí", "ở đâu", "ngọn", "gốc", "thân", "cành")):
        return ["Ở lá non/ngọn", "Ở lá già/gốc", "Trên thân/cành", "Cả cây"]

    if any(k in clean_q for k in ("lá non", "lá già", "bánh tẻ")):
        return ["Lá non (đọt non)", "Lá già / lá bánh tẻ", "Cả lá non và già", "Không rõ"]

    if any(k in clean_q for k in ("màu sắc", "màu gì", "hình dạng", "sũng nước", "cháy bìa", "đốm")):
        return ["Đốm nâu/đen thâm", "Cháy khô mép lá", "Vàng sũng nước", "Không rõ"]

    if any(k in clean_q for k in ("rễ", "cổ rễ", "thối rễ", "nhớt")):
        return ["Rễ trắng khỏe", "Rễ nâu/thối", "Chưa đào kiểm tra", "Không rõ"]

    if any(k in clean_q for k in ("đất", "úng", "thoát nước", "ẩm")):
        return ["Đất ẩm úng/đọng nước", "Đất khô ráo bình thường", "Mới mưa nhiều", "Không rõ"]

    if any(k in clean_q for k in ("phân", "bón", "thuốc", "phun", "xử lý", "chăm sóc")):
        return ["Mới phun/bón gần đây", "Chưa xử lý gì", "Đã dùng nhưng không đỡ", "Không nhớ"]

    if any(k in clean_q for k in ("mấy ngày", "bao lâu", "khi nào", "từ bao giờ", "thời gian")):
        return ["Mới 1-2 ngày nay", "Khoảng 3-7 ngày", "Hơn 1 tuần rồi", "Không nhớ"]

    if any(k in clean_q for k in ("mức độ", "lan rộng", "tốc độ", "nhanh hay chậm", "nặng hay nhẹ")):
        return ["Mới xuất hiện nhẹ", "Đang lan trung bình", "Bị nặng nhiều cây", "Không rõ"]

    if any(k in clean_q for k in ("lô", "vườn", "mấy cây", "cây nào", "rải rác")):
        return ["Chỉ rải rác vài cây", "Bị cả lô / nhiều cây", "Lây lan cả vườn", "Không rõ"]

    if any(k in clean_q for k in ("có kèm theo", "có bị", "có phải", "đúng không", "chưa")):
        return ["Có hiện tượng này", "Không có", "Chưa để ý / Không rõ"]

    return ["Có", "Không", "Không rõ", "Cần kiểm tra thêm"]


def _explicit_follow_up_options(question: str) -> List[str]:
    """Lựa chọn AI ghi trong ngoặc vuông cuối câu hỏi: [A / B / C]."""
    match = re.search(r"\[([^\]]+)\]\s*$", question.strip())
    if not match:
        return []
    opts = [o.strip(" .") for o in re.split(r"\s*/\s*|\s*\|\s*|\s*;\s*", match.group(1)) if o.strip(" .")]
    return opts[:4] if len(opts) >= 2 else []


def build_follow_up_options(questions: List[str]) -> List[Dict[str, Any]]:
    result = []
    for q in questions[:3]:
        opts = _explicit_follow_up_options(q) or _default_follow_up_options(q)
        # Loại bỏ ngoặc vuông chứa option ra khỏi tiêu đề câu hỏi để hiển thị trên UI sạch đẹp hơn
        clean_q = re.sub(r"\s*(\[[^\]]*\]|\([^\)]*\))\s*$", "", q).strip()
        result.append({"question": clean_q, "options": opts})
    return result


def remove_source_lines(answer: str) -> str:
    lines = []
    for line in answer.splitlines():
        normalized = line.lower().strip()
        if (
            "nguồn tham khảo" in normalized
            or "nguon tham khao" in normalized
            or re.match(r"^[\*\(\[\s]*(?:nguồn|nguon)\s*:", normalized)
        ):
            continue
        lines.append(line)
    cleaned = "\n".join(lines).strip()
    cleaned = re.sub(
        r"\s*\*?\(\s*(?:Nguồn tham khảo|Nguồn)\s*:[^)]*\)\*?\s*$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    return cleaned.strip()


def remove_follow_up_section(answer: str) -> str:
    lines = []
    for line in answer.splitlines():
        normalized = line.lower().replace("*", "").replace("#", "").strip()
        if "cần hỏi thêm" in normalized or "can hoi them" in normalized:
            marker_match = re.search(r"cần hỏi thêm|can hoi them", line, flags=re.IGNORECASE)
            if marker_match:
                before_marker = line[:marker_match.start()].strip()
                if before_marker:
                    lines.append(before_marker)
            break
        lines.append(line)
    return "\n".join(lines).strip()


def _ensure_sentence_end(text: str) -> str:
    text = text.rstrip(" ,;:-")
    if text and text[-1] not in ".!?":
        text += "."
    return text


def compact_answer(answer: str, max_words: int = 150) -> str:
    clean_answer = remove_source_lines(answer).strip()
    words = clean_answer.split()
    if len(words) <= max_words:
        return clean_answer

    segments = re.split(r"(\n+)|(?<=[.!?])\s+", clean_answer)
    selected_segments = []
    selected_word_count = 0

    for segment in segments:
        if segment is None:
            continue
        if segment.startswith("\n"):
            if selected_segments and not selected_segments[-1].endswith("\n"):
                selected_segments.append(segment)
            continue

        segment = segment.strip()
        if not segment:
            continue

        segment_word_count = len(segment.split())
        if selected_segments and selected_word_count + segment_word_count > max_words:
            break
        if not selected_segments and segment_word_count > max_words:
            break

        selected_segments.append(segment)
        selected_word_count += segment_word_count

    if selected_segments:
        compact = ""
        for segment in selected_segments:
            if segment.startswith("\n"):
                compact = compact.rstrip() + segment
            elif compact.endswith("\n") or not compact:
                compact += segment
            else:
                compact += " " + segment
        compact = compact.strip()
    else:
        compact = " ".join(words[:max_words]).strip()

    return _ensure_sentence_end(compact)


PRETTY_SOURCE_TITLES: Dict[str, str] = {
    "0. duthaotcvn sauriengquatuoi.pdf": "Dự thảo TCVN — Sầu riêng quả tươi.pdf",
    "13.pdf": "Tài liệu phân tích rủi ro canh tác cà phê.pdf",
    "211225__quy_trinh_qlsb_sau_riengrevised.pdf": "Quy trình quản lý sâu bệnh hại sầu riêng.pdf",
    "211225__quy_trinh_qlsb_sau_riengrevised_3pdf.pdf": "Quy trình quản lý tổng hợp sâu bệnh hại sầu riêng.pdf",
    "2132012-tap chi so 1-5 (1).pdf": "Tạp chí Khoa học Công nghệ Nông nghiệp (Số 1–5).pdf",
    "2132012-tap chi so 1-5.pdf": "Tạp chí Khoa học Công nghệ Nông nghiệp (Số 1–5).pdf",
    "7. sâu hại trên cà phê ở phía bắc.pdf": "Tài liệu Sâu hại trên cây cà phê.pdf",
    "clv_hd-ky-thuat-canh-tac_phong-tru-dich-hai_sau-rieng_final.pdf": "Hướng dẫn kỹ thuật canh tác & phòng trừ dịch hại sầu riêng.pdf",
    "kỹ thuật tái canh cây cà phê.pdf": "Kỹ thuật tái canh cây cà phê.pdf",
    "quyet-dinh-ban-hanh-quy-trinh-tai-canh-ca-phe-voi-2020.pdf": "Quy trình tái canh cà phê vối (Bộ NN&PTNT).pdf",
    "quyet-dinh-ban-hanh-quy-trinh-tham-canh-ben-vung-ca-phe-2020.pdf": "Quy trình thâm canh bền vững cà phê (Bộ NN&PTNT).pdf",
    "quyet-dinh-ban-hanh-quy-trinh-trong-xen-ca-phe-voi-2020.pdf": "Quy trình trồng xen cà phê vối (Bộ NN&PTNT).pdf",
    "quy trình canh tác tiết kiệm cà phê vối.pdf": "Quy trình canh tác tiết kiệm cà phê vối.pdf",
    "sr kinh doanh 2025 dong dau.pdf": "Quy trình kỹ thuật sầu riêng kinh doanh 2025.pdf",
    "so tay huong dan kỹ thuat canh tac sau rieng thich ung bien doi khi hau.pdf": "Sổ tay kỹ thuật canh tác sầu riêng thích ứng biến đổi khí hậu.pdf",
    "ton-vn-ti-liu-hi-tho-su-ring-30-4-2024.pdf": "Kỷ yếu Hội thảo phát triển sầu riêng bền vững.pdf",
    "dongdau5144_04-08-2025-08-31-11_quy trinh kiem soat attp sau rieng tuoi xuat khau 30.7_250801181149__04082025081155_signed.pdf": "Quy trình kiểm soát ATTP sầu riêng tươi xuất khẩu.pdf",
    "poster_huong_dan_san_xuat_ca_phe_che_ben_vung_danh_cho_tap_huan_vien.pdf": "Hướng dẫn sản xuất cà phê chè bền vững.pdf",
    "so tay hd qua sau rieng vietgap.pdf": "Sổ tay hướng dẫn sản xuất sầu riêng VietGAP.pdf",
    "tapchi12-2012-31.pdf": "Chuyên san Bảo vệ thực vật & Dịch hại cây trồng.pdf",
    "tc9_3.pdf": "Tài liệu nghiên cứu sâu bệnh hại cây công nghiệp.pdf",
    "tài liệu ea ai  nội bộ.pdf": "Tài liệu Ea AI Nội Bộ.pdf",
    "tài liệu ea ai nội bộ.pdf": "Tài liệu Ea AI Nội Bộ.pdf",
}


def prettify_source_name(filename: str) -> str:
    clean_name = os.path.basename((filename or "").strip())
    if not clean_name or clean_name == "Tài liệu ẩn":
        return ""

    mapped = PRETTY_SOURCE_TITLES.get(clean_name.lower())
    if mapped:
        return mapped

    stem, ext = os.path.splitext(clean_name)
    # Làm sạch các tiền tố mã số/timestamp thô nếu sau này thêm file mới
    stem = re.sub(r"^(?:dongdau\d+[_\-\d]*|\d+[\.\-_\s]+)", "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"[_]+", " ", stem)
    stem = re.sub(r"\s*-\s*", " - ", stem)
    stem = re.sub(r"\s{2,}", " ", stem).strip(" -_.")
    if not stem:
        stem = clean_name
    elif stem.islower():
        stem = stem[0].upper() + stem[1:]

    return f"{stem}{ext.lower()}" if ext else stem


def build_clean_sources(
    raw_sources: List[str],
    has_pest_disease_db: bool = False,
) -> List[str]:
    result: List[str] = []
    seen = set()

    for raw in raw_sources:
        pretty = prettify_source_name(raw)
        if not pretty:
            continue
        key = pretty.lower()
        if key not in seen:
            seen.add(key)
            result.append(pretty)

    if has_pest_disease_db:
        ea_db_title = "Kho dữ liệu sâu bệnh Ea Agri"
        if ea_db_title.lower() not in seen:
            seen.add(ea_db_title.lower())
            result.append(ea_db_title)

    return result


def is_greeting_question(question: str) -> bool:
    normalized = question.lower().strip()
    normalized = re.sub(r"[^\w\sà-ỹ]", " ", normalized)
    tokens = set(normalized.split())
    greeting_tokens = {"hi", "hello", "chào", "chao", "alo", "cảm", "cam", "ơn", "on"}
    return bool(tokens) and len(tokens) <= 5 and bool(tokens & greeting_tokens)


def should_append_sources(answer: str, source_names: Any, question: str) -> bool:
    if not source_names:
        return False
    if is_greeting_question(question):
        return False

    normalized = answer.lower()
    no_doc_markers = [
        "chưa có tài liệu",
        "chua co tai lieu",
        "không có tài liệu",
        "khong co tai lieu",
        "không tìm thấy tài liệu",
        "khong tim thay tai lieu",
        "chưa có trong kho dữ liệu",
        "chua co trong kho du lieu",
        "không có trong kho dữ liệu",
        "khong co trong kho du lieu",
        "chưa ghi nhận",
        "chua ghi nhan",
        "kiến thức nông nghiệp thực tế",
        "kien thuc nong nghiep thuc te",
        "kiến thức chuyên môn mở rộng",
        "kien thuc chuyen mon mo rong",
        "kiến thức nông nghiệp chung",
        "kien thuc nong nghiep chung",
    ]
    return not any(marker in normalized for marker in no_doc_markers)


def finalize_answer(
    answer: str,
    follow_up_questions: List[str],
) -> str:
    # Loại bỏ dòng ghi nguồn thô và phần câu hỏi làm rõ do LLM tự sinh (nguồn sẽ hiển thị qua UI badge riêng)
    clean_answer = remove_source_lines(answer).strip()
    base_answer = remove_follow_up_section(clean_answer) if follow_up_questions else clean_answer
    return base_answer.strip()


def normalize_history(raw_history: Any) -> List[Dict[str, str]]:
    if isinstance(raw_history, dict):
        raw_history = (
            raw_history.get("history")
            or raw_history.get("messages")
            or raw_history.get("items")
            or raw_history.get("data")
            or []
        )
    if not isinstance(raw_history, list):
        return []

    history = []
    for item in raw_history:
        if isinstance(item, dict):
            raw_role = item.get("role") or item.get("sender") or item.get("type") or "user"
            role_value = str(raw_role).lower().strip()
            role = "assistant" if role_value in {"assistant", "ai", "bot"} else "user"
            content = get_message_content(item)
            if content:
                history.append({"role": role, "content": content})
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            user_content = str(item[0]).strip()
            assistant_content = str(item[1]).strip()
            if user_content:
                history.append({"role": "user", "content": user_content})
            if assistant_content:
                history.append({"role": "assistant", "content": assistant_content})
        elif isinstance(item, str):
            content = item.strip()
            if content:
                history.append({"role": "user", "content": content})

    return history


def split_question_from_messages(raw_messages: Any) -> Tuple[str, List[Dict[str, str]]]:
    messages = normalize_history(raw_messages)
    if not messages:
        return "", []

    for index in range(len(messages) - 1, -1, -1):
        if messages[index]["role"] == "user":
            question = messages[index]["content"]
            history = messages[:index]
            return question, history

    return "", messages


def normalize_chat_payload(payload: Any) -> Dict[str, Any]:
    if isinstance(payload, str):
        question = payload.strip()
        if question:
            return {
                "question": question,
                "history": [],
                "model_provider": normalize_model_provider(payload),
                "user_id": "",
            }

    if isinstance(payload, list):
        question, history = split_question_from_messages(payload)
        if question:
            return {
                "question": question,
                "history": history,
                "model_provider": normalize_model_provider(payload),
                "user_id": "",
            }

    if not isinstance(payload, dict):
        payload = {}

    user_id = normalize_user_id(payload)
    raw_question = (
        payload.get("question")
        or payload.get("message")
        or payload.get("content")
        or payload.get("text")
        or payload.get("prompt")
        or payload.get("query")
        or payload.get("input")
        or payload.get("userMessage")
    )
    question = extract_text(raw_question)
    history = normalize_history(payload.get("history") or payload.get("chat_history") or [])

    if question and not history:
        history = normalize_history(payload.get("messages") or [])
        if history and history[-1]["role"] == "user" and history[-1]["content"] == question:
            history = history[:-1]

    if not question:
        question, history = split_question_from_messages(payload.get("messages"))

    if not question:
        for key in ("data", "body", "payload", "request", "variables", "input", "params", "args"):
            nested_payload = payload.get(key)
            if nested_payload:
                try:
                    nested = normalize_chat_payload(nested_payload)
                    if nested["question"]:
                        if not nested.get("user_id") and user_id:
                            nested["user_id"] = user_id
                        return nested
                except HTTPException:
                    pass

    if not question:
        print(f"[api/chat] Bad request. Khong tim thay cau hoi trong payload keys: {list(payload.keys())}")
        raise HTTPException(
            status_code=400,
            detail="Thieu noi dung cau hoi. Hay gui field question, message, hoac messages co tin nhan user."
        )

    return {
        "question": question,
        "history": history,
        "model_provider": normalize_model_provider(payload),
        "user_id": user_id,
        "voice_mode": is_voice_mode(payload),
    }

security = HTTPBearer(auto_error=False)

def verify_security(
    auth_credentials: Optional[HTTPAuthorizationCredentials] = Security(security),
    x_api_key: Optional[str] = Header(None, alias="x-api-key"),
    x_firebase_token: Optional[str] = Header(None, alias="x-firebase-token")
):
    # 0. Nếu đang tắt bảo mật (để dev/test nội bộ)
    if os.getenv("DISABLE_SECURITY", "false").lower() == "true":
        return {"type": "disabled"}

    # 1. Kiểm tra API Key bí mật nội bộ (nếu có cấu hình API_SECRET_KEY trong .env)
    secret_key = os.getenv("API_SECRET_KEY", "").strip()
    if secret_key:
        if x_api_key == secret_key:
            return {"type": "api_key", "user": "trusted_client"}
        if auth_credentials and auth_credentials.credentials == secret_key:
            return {"type": "api_key", "user": "trusted_client"}

    # 2. Kiểm tra Firebase ID Token
    token = None
    if auth_credentials and auth_credentials.credentials:
        token = auth_credentials.credentials
    elif x_firebase_token:
        token = x_firebase_token
        
    if not token:
        raise HTTPException(
            status_code=401, 
            detail="Truy cập bị từ chối: Vui lòng gửi Firebase ID Token hoặc X-API-Key hợp lệ qua Header Authorization."
        )
        
    try:
        from farm_context import get_firestore_client
        get_firestore_client() # Đảm bảo firebase_admin đã khởi tạo
        
        import firebase_admin
        from firebase_admin import auth
        
        decoded_token = auth.verify_id_token(token)
        return decoded_token
    except Exception as e:
        print(f"[Security] Lỗi xác thực Firebase Token: {e}")
        raise HTTPException(status_code=401, detail="Phiên đăng nhập đã hết hạn. Bà con đăng nhập lại giúp nhé.")

def analyze_user_intent(question: str, history: List[Dict[str, str]], llm, meter: Optional[UsageMeter] = None) -> str:
    from langchain_core.messages import SystemMessage, HumanMessage

    # Tối ưu tốc độ & tiết kiệm token: nhận diện tức thì câu chào ngắn hoặc câu xin xem ảnh/video bệnh
    if is_greeting_question(question):
        return "GREETING_OR_GENERAL"
    if is_media_request(question):
        return "DISEASE_IMAGE"
    
    prompt = f"""Bạn là một hệ thống phân loại ý định người dùng (Intent Router) cho Chatbot Nông nghiệp.
Dựa vào câu hỏi hiện tại và lịch sử chat, hãy phân loại ý định của người dùng vào ĐÚNG 1 TRONG 5 NHÓM sau (chỉ trả về TÊN NHÓM, không giải thích gì thêm):

1. GREETING_OR_GENERAL: Người dùng chỉ chào hỏi, cảm ơn, tán gẫu.
2. FARM_QUERY: Người dùng hỏi kiến thức kỹ thuật canh tác chung (ví dụ: thời gian thu hoạch, mật độ trồng, kỹ thuật bón phân chung).
3. FARM_INFO: Người dùng hỏi thông tin cá nhân về vườn hoặc nhật ký của họ (ví dụ: "tôi có bao nhiêu vườn", "hoạt động gần đây của tôi", "tổng số vườn").
4. DISEASE_IMAGE: Người dùng yêu cầu xem hình ảnh hoặc video sâu bệnh, hoặc hỏi thông tin nhận biết một loại sâu/bệnh chung mà chưa nhắc tới tình trạng vườn riêng của họ (ví dụ: "hình ảnh đốm rong", "video bệnh thán thư", "cho xem ảnh nấm hồng", "bệnh thán thư là gì").
5. DISEASE_DIAGNOSIS: Người dùng mô tả triệu chứng bất thường trên cây trong vườn của họ, hoặc cần chẩn đoán, tư vấn phác đồ điều trị sâu bệnh cho vườn của họ.

Lịch sử chat gần nhất: {history[-2:] if history else 'Không có'}
Câu hỏi của người dùng: "{question}"

Kết quả phân loại (chỉ xuất tên nhóm):"""
    try:
        response = llm.invoke([SystemMessage(content="Chỉ trả về tên nhóm."), HumanMessage(content=prompt)])
        if meter is not None:
            meter.add_from_usage(
                "intent",
                llm_model_name(llm),
                usage_from_message(response),
                fallback_input=prompt,
                fallback_output=extract_text(response.content),
            )
        intent = extract_text(response.content).strip().upper()
        if "DISEASE_DIAGNOSIS" in intent: return "DISEASE_DIAGNOSIS"
        if "DISEASE_IMAGE" in intent: return "DISEASE_IMAGE"
        if "FARM_INFO" in intent: return "FARM_INFO"
        if "FARM_QUERY" in intent: return "FARM_QUERY"
        return "GREETING_OR_GENERAL"
    except Exception as e:
        print(f"[Router] Fallback intent error: {e}")
        return "DISEASE_DIAGNOSIS"  # Fallback an toàn

@app.on_event("startup")
async def startup_event():
    global retrievers, llms
    print("Đang khởi tạo hệ thống AI cho FastAPI...")
    retrievers, llms = initialize_rag()
    pest_records = _get_pest_diseases_records()
    video_total = sum(
        len(data.get("videos") or []) or (1 if str(data.get("videoUrl") or "").strip() else 0)
        for _, data in pest_records
    )
    print(f"✅ Đã nạp {len(pest_records)} hồ sơ sâu bệnh ({video_total} video) từ Firestore vào bộ nhớ đệm.")
    print("✅ Hệ thống AI đã sẵn sàng phục vụ App của bạn!")

def _dedupe_retrieved_docs(docs: list) -> list:
    """Loại bỏ các chunk có nội dung văn bản trùng lặp để không lãng phí slot ngữ cảnh."""
    unique_docs = []
    seen_texts = set()
    for doc in docs or []:
        raw_text = str(getattr(doc, "page_content", "") or "")
        norm_text = " ".join(raw_text.split())
        if not norm_text or norm_text in seen_texts:
            continue
        seen_texts.add(norm_text)
        unique_docs.append(doc)
    return unique_docs


def _sum_usage(total: Optional[Dict[str, Any]], usage: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not usage:
        return total
    merged = dict(total or {})
    for key in ("input_tokens", "output_tokens", "total_tokens"):
        merged[key] = int(merged.get(key) or 0) + int(usage.get(key) or 0)
    cached = pricing.cached_tokens_of(usage)
    if cached:
        merged["cache_read_tokens"] = int(merged.get("cache_read_tokens") or 0) + cached
    if usage.get("model"):
        merged["model"] = usage["model"]
    return merged


def _messages_text(messages: list) -> list:
    return [getattr(m, "content", "") for m in messages or []]


def _invoke_llm_metered(selected_llm: Any, messages: list, meter: Optional[UsageMeter]) -> str:
    """Gọi `.invoke()` và ghi token thật vào meter. Trả về văn bản trả lời."""
    resp = selected_llm.invoke(messages)
    text = extract_text(getattr(resp, "content", ""))
    if meter is not None:
        meter.add_from_usage(
            "answer",
            llm_model_name(selected_llm),
            usage_from_message(resp),
            fallback_input=_messages_text(messages),
            fallback_output=text,
        )
    return text


def _iter_llm_stream_chunks(selected_llm: Any, messages: list, meter: Optional[UsageMeter] = None):
    """Yield text deltas từ Gemini/DeepSeek `.stream()`, tự fallback `.invoke()` nếu cần.

    Token thật (usage_metadata của từng chunk) được cộng dồn vào meter khi stream kết thúc.
    """
    if not hasattr(selected_llm, "stream"):
        full = _invoke_llm_metered(selected_llm, messages, meter)
        if full:
            yield full
        return

    usage_total: Optional[Dict[str, Any]] = None
    parts: List[str] = []
    try:
        for chunk in selected_llm.stream(messages):
            usage_total = _sum_usage(usage_total, usage_from_message(chunk))
            delta = extract_stream_chunk_text(getattr(chunk, "content", chunk))
            if delta:
                parts.append(delta)
                yield delta
    finally:
        # Ghi cả khi client ngắt giữa chừng: token đã sinh ra vẫn tốn tiền
        if meter is not None and (parts or usage_total):
            meter.add_from_usage(
                "answer",
                llm_model_name(selected_llm),
                usage_total,
                fallback_input=_messages_text(messages),
                fallback_output="".join(parts),
            )


def _prepare_text_chat_state(
    payload: Any, meter: Optional[UsageMeter] = None, auth_info: Any = None
) -> Dict[str, Any]:
    if not retrievers or not llms:
        raise HTTPException(status_code=500, detail="Hệ thống AI chưa sẵn sàng")

    from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

    request = normalize_chat_payload(payload)
    request["user_id"] = _trusted_user_id(auth_info, request.get("user_id"))
    requested_model = request["model_provider"]
    if requested_model not in llms:
        print(f"[api/chat] model_provider '{requested_model}' khong ho tro, tu dong dung gemini.")
        requested_model = "gemini"
    selected_llm = llms[requested_model]

    selected_retriever = retrievers.get("expert") if requested_model == "deepseek" else retrievers.get("standard")
    current_system_template = system_template_expert if requested_model == "deepseek" else system_template_standard

    router_llm = llms.get("gemini", selected_llm)
    intent = analyze_user_intent(request["question"], request["history"], router_llm, meter)
    print(f"[Router] User Intent: {intent}")

    recent_history_items = [
        msg.get("content", "").strip()
        for msg in request["history"][-6:]
        if msg.get("content", "").strip()
        and not msg.get("content", "").strip().startswith(("❌", "😔"))
    ]
    recent_history_text = " - ".join(recent_history_items[-4:])

    pest_disease_context = ""
    pre_matched_images: List[Dict[str, str]] = []
    pre_matched_videos: List[Dict[str, Any]] = []
    img_requested = False
    video_requested = False

    if intent in {"DISEASE_DIAGNOSIS", "DISEASE_IMAGE"}:
        pest_disease_context, pre_matched_images, pre_matched_videos, img_requested, video_requested = build_pest_disease_media_context(
            request["question"],
            recent_history_text,
        )
    elif intent == "FARM_QUERY":
        if search_pest_diseases(request["question"], min_score=70, limit=1):
            pest_disease_context, pre_matched_images, pre_matched_videos, img_requested, video_requested = build_pest_disease_media_context(
                request["question"],
                recent_history_text,
            )

    docs = []
    retrieval_query = ""
    analysis_query = request["question"].strip().lower()
    fast_media_hit = (
        intent == "DISEASE_IMAGE"
        and is_media_request(request["question"])
        and len(request["question"].split()) <= 6
        and bool(pre_matched_images or pre_matched_videos)
    )

    if intent not in {"GREETING_OR_GENERAL", "FARM_INFO"} and not fast_media_hit:
        retrieval_query = build_retrieval_query(request["question"], request["history"])
        docs = _dedupe_retrieved_docs(selected_retriever.invoke(retrieval_query))
        if meter is not None:
            meter.add("embedding", "gemini-embedding", estimate_tokens(retrieval_query), 0, estimated=True)
        analysis_query = build_analysis_query(request["question"], request["history"])
    elif intent == "FARM_INFO":
        analysis_query = build_analysis_query(request["question"], request["history"])

    context_parts = []
    raw_source_files: List[str] = []
    seen_raw_sources = set()
    for doc in docs:
        source_file = os.path.basename(doc.metadata.get("source", "Tài liệu ẩn"))
        if source_file not in seen_raw_sources:
            seen_raw_sources.add(source_file)
            raw_source_files.append(source_file)
        context_parts.append(f"[Nguồn: {source_file}]\n{doc.page_content}")

    context = "\n\n".join(context_parts)
    if retrieval_query:
        print(f"[rag] query='{retrieval_query[:160]}' sources={raw_source_files}")
    elif fast_media_hit:
        print("[rag] Fast media hit from pest_diseases RAM cache, skipped heavy PDF embedding.")

    farm_context = ""
    if intent in {"DISEASE_DIAGNOSIS", "FARM_INFO"}:
        farm_context = get_farm_context(request.get("user_id"), analysis_query)
        print(
            "[api/chat] "
            f"user={mask_user_id(request.get('user_id'))} "
            f"farm_context_chars={len(farm_context)}"
        )

    prompt_parts = []
    if farm_context:
        prompt_parts.append(f"Ngữ cảnh vườn từ app:\n{farm_context}")
    if pest_disease_context:
        prompt_parts.append(pest_disease_context)
    if context:
        prompt_parts.append(f"Tài liệu tham khảo:\n{context}")
    prompt_parts.append(f"Câu hỏi của người dùng: {request['question']}")
    if request.get("voice_mode"):
        # Đặt ngay cạnh câu hỏi: các quy tắc trình bày markdown trong system prompt rất mạnh
        prompt_parts.append(VOICE_MODE_REMINDER)
    prompt = "\n\n".join(prompt_parts)

    if request.get("voice_mode"):
        current_system_template = current_system_template + VOICE_MODE_INSTRUCTIONS
    messages = [SystemMessage(content=current_system_template)]
    for msg in request["history"]:
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            messages.append(AIMessage(content=msg["content"]))
    messages.append(HumanMessage(content=prompt))

    return {
        "request": request,
        "selected_llm": selected_llm,
        "intent": intent,
        "recent_history_text": recent_history_text,
        "pest_disease_context": pest_disease_context,
        "pre_matched_images": pre_matched_images,
        "pre_matched_videos": pre_matched_videos,
        "img_requested": img_requested,
        "video_requested": video_requested,
        "raw_source_files": raw_source_files,
        "messages": messages,
        "meter": meter,
    }


def _build_text_chat_response(raw_answer: str, state: Dict[str, Any]) -> ChatResponse:
    request = state["request"]
    intent = state["intent"]
    follow_up_questions = (
        []
        if intent == "GREETING_OR_GENERAL" or request.get("voice_mode")
        else extract_follow_up_questions(raw_answer)
    )
    follow_up_options = build_follow_up_options(follow_up_questions)
    answer = finalize_answer(raw_answer, follow_up_questions)
    if request.get("voice_mode"):
        # Giọng nói: bỏ lựa chọn [A / B] và ghi chú trong ngoặc để phụ đề khớp lời đọc
        answer = re.sub(r"\s*\[[^\[\]]*\]", "", answer)
        answer = re.sub(r"\s*\([^()]*\)", "", answer).strip()

    disease_images_data: List[Dict[str, str]] = list(state["pre_matched_images"])
    disease_videos_data: List[Dict[str, Any]] = list(state["pre_matched_videos"])
    img_requested = state["img_requested"]
    video_requested = state["video_requested"]

    if intent in {"DISEASE_DIAGNOSIS", "DISEASE_IMAGE"} and (
        (not disease_images_data and not img_requested)
        or (not disease_videos_data and not video_requested)
    ):
        post_images, post_videos = fetch_disease_media(
            request["question"],
            answer,
            state["recent_history_text"],
        )
        if not disease_images_data and not img_requested:
            disease_images_data = post_images
        if not disease_videos_data and not video_requested:
            disease_videos_data = post_videos

    disease_images = [
        DiseaseImage(name=item["name"], imageUrl=item["imageUrl"])
        for item in disease_images_data[:3]
    ]
    disease_videos = [
        DiseaseVideo(**item)
        for item in disease_videos_data[:4]
    ]

    candidate_sources = build_clean_sources(
        state["raw_source_files"],
        has_pest_disease_db=bool(state["pest_disease_context"] or disease_images or disease_videos),
    )
    final_sources = (
        candidate_sources
        if should_append_sources(answer, candidate_sources, request["question"])
        else []
    )

    return ChatResponse(
        answer=answer,
        sources=final_sources,
        needs_follow_up=bool(follow_up_questions),
        follow_up_questions=follow_up_questions,
        follow_up_options=follow_up_options,
        images=disease_images,
        videos=disease_videos,
    )


def _billing_reserve(auth_info: Any, endpoint: str, images: int = 0, kind: str = "") -> Optional[Dict[str, Any]]:
    """Giữ chỗ credits trước khi gọi AI. 402 nếu hết credits; None nếu không tính phí."""
    uid = billing.uid_from_auth(auth_info)
    if not uid or os.getenv("BILLING_ENABLED", "true").lower() not in {"1", "true", "yes", "on"}:
        return None
    try:
        hold = pricing.HOLD_TTS_CREDITS if kind == "tts" else pricing.hold_credits_for(images)
        return billing.reserve(uid, hold, endpoint, images)
    except billing.InsufficientCredits as exc:
        raise HTTPException(
            status_code=402,
            detail={
                "code": "insufficient_credits",
                "message": "Bà con đã dùng hết credits. Vui lòng nâng gói hoặc nạp thêm credits.",
                "credits_left": exc.available,
                "credits_required": exc.required,
            },
        )
    except Exception as exc:
        # Firestore lỗi: vẫn phục vụ bà con, chỉ ghi log (fail-open)
        print(f"[billing] Không giữ chỗ được credits cho {mask_user_id(uid)}: {exc}")
        return None


def _trusted_user_id(auth_info: Any, requested: Optional[str]) -> str:
    """Mã người dùng được phép đọc dữ liệu vườn.

    Đăng nhập bằng Firebase thì LUÔN dùng uid trong token, bỏ qua userId client gửi lên.
    Chỉ máy chủ nội bộ (X-API-Key) hoặc môi trường dev tắt bảo mật mới được chỉ định người khác.
    """
    if not isinstance(auth_info, dict):
        return ""
    if auth_info.get("type") in {"api_key", "disabled"}:
        return (requested or "").strip()
    return str(auth_info.get("uid") or auth_info.get("user_id") or "").strip()


GENERIC_AI_ERROR = "Ea AI đang gặp sự cố, bà con chờ vài phút rồi thử lại nhé."


def _public_error(exc: Exception) -> str:
    """Lời báo lỗi gửi về app; chi tiết kỹ thuật chỉ ghi ở log server."""
    if isinstance(exc, HTTPException) and exc.status_code < 500 and isinstance(exc.detail, str):
        return exc.detail
    return GENERIC_AI_ERROR


class ClosingStreamingResponse(StreamingResponse):
    """StreamingResponse luôn gọi on_close khi kết thúc, kể cả lúc client ngắt giữa chừng.

    Starlette không đóng generator khi client ngắt, nên phần quyết toán credits trong
    finally có thể chờ bộ dọn rác tới hàng giờ.
    """

    def __init__(self, *args: Any, on_close: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._on_close = on_close

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await run_in_threadpool(self._on_close)


def _credit_fields(summary: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not summary:
        return {}
    fields = {"credits_used": summary.get("credits_used"), "credits_left": summary.get("credits_left")}
    # Token vào/ra thật của câu trả lời, để app cho bà con thấy vì sao câu này tốn nhiều/ít credits
    if summary.get("tokens_in") is not None:
        fields["tokens_in"] = summary.get("tokens_in")
        fields["tokens_out"] = summary.get("tokens_out")
    return fields


@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(payload: Any = Body(...), auth_info: Any = Depends(verify_security)):
    meter = UsageMeter(endpoint="/api/chat")
    reservation = _billing_reserve(auth_info, meter.endpoint)
    try:
        state = _prepare_text_chat_state(payload, meter, auth_info)
        raw_answer = _invoke_llm_metered(state["selected_llm"], state["messages"], meter)
        chat_resp = _build_text_chat_response(raw_answer, state)
    except HTTPException as exc:
        billing.refund(reservation, str(exc.detail))
        raise
    except Exception as e:
        print(f"[api/chat] Error: {e}")
        billing.refund(reservation, str(e))
        raise HTTPException(status_code=500, detail=GENERIC_AI_ERROR)
    for key, value in _credit_fields(billing.finish(reservation, meter)).items():
        setattr(chat_resp, key, value)
    return chat_resp


@app.post("/api/chat-stream")
async def chat_stream_endpoint(payload: Any = Body(...), auth_info: Any = Depends(verify_security)):
    import json as _stream_json

    if not retrievers or not llms:
        raise HTTPException(status_code=500, detail="Hệ thống AI chưa sẵn sàng")

    meter = UsageMeter(endpoint="/api/chat-stream")
    reservation = _billing_reserve(auth_info, meter.endpoint)

    billed = {"done": False}

    def _event_stream():
        llm_stream = None
        try:
            yield _stream_json.dumps({"type": "status", "message": "Đang tra cứu dữ liệu..."}, ensure_ascii=False) + "\n"
            state = _prepare_text_chat_state(payload, meter, auth_info)
            chunks: List[str] = []
            llm_stream = _iter_llm_stream_chunks(state["selected_llm"], state["messages"], meter)
            for delta in llm_stream:
                chunks.append(delta)
                yield _stream_json.dumps({"type": "chunk", "delta": delta}, ensure_ascii=False) + "\n"

            raw_answer = "".join(chunks).strip()
            chat_resp = _build_text_chat_response(raw_answer, state)
            done_payload = chat_resp.model_dump()
            done_payload.update(_credit_fields(billing.finish(reservation, meter)))
            billed["done"] = True
            done_payload["type"] = "done"
            yield _stream_json.dumps(done_payload, ensure_ascii=False) + "\n"
        except Exception as exc:
            print(f"[api/chat-stream] Error: {exc}")
            if not billed["done"]:
                billing.refund(reservation, str(exc))
                billed["done"] = True
            yield _stream_json.dumps({"type": "error", "detail": _public_error(exc)}, ensure_ascii=False) + "\n"
        finally:
            if not billed["done"]:
                # Client ngắt giữa chừng: tính đúng số token đã sinh ra
                if llm_stream is not None:
                    llm_stream.close()
                billing.finish(reservation, meter)
                billed["done"] = True

    stream = _event_stream()

    def _close_stream() -> None:
        stream.close()  # chạy finally ở trên ngay khi client ngắt
        if not billed["done"]:
            billed["done"] = True
            billing.refund(reservation, "client_disconnected")

    return ClosingStreamingResponse(
        stream,
        on_close=_close_stream,
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


class TtsRequest(BaseModel):
    text: str
    voice: Optional[str] = None


@app.post("/api/tts")
async def tts_endpoint(body: TtsRequest, auth_info: Any = Depends(verify_security)):
    """Đọc một đoạn câu trả lời thành giọng nói tự nhiên (WAV 24 kHz). Trừ credits theo token âm thanh."""
    from fastapi.responses import Response
    import tts as _tts

    speech = _tts.clean_for_speech(body.text)
    if not speech:
        raise HTTPException(status_code=400, detail="Thiếu nội dung cần đọc")
    if len(speech) > _tts.TTS_MAX_CHARS:
        raise HTTPException(status_code=413, detail=f"Đoạn đọc tối đa {_tts.TTS_MAX_CHARS} ký tự")
    voice = body.voice if body.voice in _tts.ALLOWED_VOICES else None

    meter = UsageMeter(endpoint="/api/tts")
    reservation = _billing_reserve(auth_info, meter.endpoint, kind="tts")
    try:
        wav, usage = await run_in_threadpool(_tts.synthesize, speech, voice)
    except Exception as exc:
        billing.refund(reservation, str(exc))
        print(f"[api/tts] Error: {exc}")
        raise HTTPException(status_code=502, detail="Không tạo được giọng đọc, bà con thử lại nhé")
    meter.add(
        "tts",
        usage.get("model") or _tts.TTS_MODEL,
        usage.get("input_tokens", 0),
        usage.get("output_tokens", 0),
        estimated=bool(usage.get("estimated")),
    )
    fields = _credit_fields(billing.finish(reservation, meter))
    headers = {"Cache-Control": "no-store", "X-Audio-Tokens": str(usage.get("output_tokens", 0))}
    if fields.get("credits_used") is not None:
        headers["X-Credits-Used"] = str(fields["credits_used"])
    if fields.get("credits_left") is not None:
        headers["X-Credits-Left"] = str(fields["credits_left"])
    return Response(content=wav, media_type="audio/wav", headers=headers)


@app.post("/api/tts-stream")
async def tts_stream_endpoint(body: TtsRequest, auth_info: Any = Depends(verify_security)):
    """Như /api/tts nhưng trả PCM 16-bit mono 24 kHz THEO DÒNG ngay khi Gemini sinh ra,
    để app phát giọng sau ~0,6 giây thay vì đợi cả đoạn (~2–3 giây).
    Header X-Credits-Per-Second: credits ước tính mỗi giây âm thanh (credits thật ghi vào ledger)."""
    from starlette.concurrency import iterate_in_threadpool
    import tts as _tts

    speech = _tts.clean_for_speech(body.text)
    if not speech:
        raise HTTPException(status_code=400, detail="Thiếu nội dung cần đọc")
    if len(speech) > _tts.TTS_MAX_CHARS:
        raise HTTPException(status_code=413, detail=f"Đoạn đọc tối đa {_tts.TTS_MAX_CHARS} ký tự")
    voice = body.voice if body.voice in _tts.ALLOWED_VOICES else None

    meter = UsageMeter(endpoint="/api/tts-stream")
    reservation = _billing_reserve(auth_info, meter.endpoint, kind="tts")
    usage: Dict[str, Any] = {}
    sent = {"bytes": 0}
    gen = _tts.synthesize_stream(speech, voice, usage)
    try:
        # Lấy khúc đầu trước khi trả response: lỗi Gemini -> 502 + hoàn credits
        first = await run_in_threadpool(next, gen)
    except Exception as exc:
        billing.refund(reservation, str(exc))
        print(f"[api/tts-stream] Error: {exc}")
        raise HTTPException(status_code=502, detail="Không tạo được giọng đọc, bà con thử lại nhé")

    billed = {"done": False}

    def _settle() -> None:
        if billed["done"]:
            return
        billed["done"] = True
        try:
            gen.close()
            if not usage:
                # Bà con ngắt lời giữa chừng: tính theo phần âm thanh đã tạo
                usage.update({
                    "model": _tts.TTS_MODEL,
                    "input_tokens": max(1, len(speech) // 4),
                    "output_tokens": round(sent["bytes"] / 2 / _tts.TTS_SAMPLE_RATE * 25),
                    "estimated": True,
                })
            meter.add(
                "tts",
                usage.get("model") or _tts.TTS_MODEL,
                usage.get("input_tokens", 0),
                usage.get("output_tokens", 0),
                estimated=bool(usage.get("estimated")),
            )
            billing.finish(reservation, meter)
        except Exception as exc:
            print(f"[api/tts-stream] billing error: {exc}")

    async def _body():
        sent["bytes"] += len(first)
        yield first
        async for chunk in iterate_in_threadpool(gen):
            sent["bytes"] += len(chunk)
            yield chunk

    per_sec = pricing.usd_to_vnd(pricing.cost_usd(_tts.TTS_MODEL, 0, 25)) / pricing.CREDIT_UNIT_VND
    return ClosingStreamingResponse(
        _body(),
        on_close=_settle,
        media_type="audio/L16; rate=24000; channels=1",
        headers={
            "Cache-Control": "no-store",
            "X-Accel-Buffering": "no",
            "X-Sample-Rate": str(_tts.TTS_SAMPLE_RATE),
            "X-Credits-Per-Second": f"{per_sec:.4f}",
        },
    )


import base64 as _vision_base64
import json as _vision_json
import requests as _vision_requests
from concurrent.futures import ThreadPoolExecutor as _VisionExecutor
from fastapi import UploadFile, File, Form
from langchain_core.messages import (
    SystemMessage as _VisionSystemMessage,
    HumanMessage as _VisionHumanMessage,
)


def _detect_image_mime(raw_bytes: bytes) -> str:
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


def _call_yolo_predict(image_items: list, timeout_sec: float = 3.5) -> Dict[str, Any]:
    """Gọi dịch vụ YOLO nội bộ (Port 8001) với fail-open để không chặn Vision LLM."""
    empty_res: Dict[str, Any] = {
        "status": "",
        "diseases": [],
        "advice": [],
        "processed_images": [],
    }
    if not image_items:
        return empty_res

    yolo_url = os.getenv("YOLO_PREDICT_URL", "http://127.0.0.1:8001/predict")
    try:
        files_payload = [
            ("file", (fname or f"image_{idx}.jpg", raw, mime))
            for idx, (fname, raw, mime) in enumerate(image_items)
        ]
        resp = _vision_requests.post(
            yolo_url,
            files=files_payload,
            data={"crop_type": "Sầu riêng"},
            timeout=timeout_sec,
        )
        if resp.status_code != 200:
            print(f"[YOLO] HTTP {resp.status_code} từ {yolo_url}")
            return empty_res

        data = resp.json() if resp.content else {}
        if not isinstance(data, dict):
            return empty_res

        processed = (
            data.get("images_processed")
            or data.get("processed_images")
            or ([data["image_processed"]] if data.get("image_processed") else [])
        )
        if not isinstance(processed, list):
            processed = []

        diseases = data.get("diseases") or []
        if not isinstance(diseases, list):
            diseases = []

        advice = data.get("advice") or []
        if not isinstance(advice, list):
            advice = []

        return {
            "status": str(data.get("status") or "").strip(),
            "diseases": diseases,
            "advice": advice,
            "processed_images": [str(p) for p in processed if p],
        }
    except Exception as e:
        print(f"[YOLO] Bỏ qua lỗi/timeout gọi {yolo_url}: {e}")
        return empty_res


def _dedupe_media_dicts(items: list, key_field: str) -> list:
    seen = set()
    result = []
    for item in items:
        key = item.get(key_field) if isinstance(item, dict) else getattr(item, key_field, None)
        if key and key not in seen:
            seen.add(key)
            result.append(item)
    return result


async def _read_uploaded_images(files: List[UploadFile]) -> list:
    raw_images = []
    for f in (files or [])[:5]:
        content = await f.read()
        if content:
            mime = _detect_image_mime(content)
            raw_images.append((f.filename or "leaf.jpg", content, mime))
    if not raw_images:
        raise HTTPException(status_code=400, detail="Vui lòng gửi ít nhất 1 hình ảnh hợp lệ.")
    return raw_images


def _prepare_image_chat_state(
    raw_images: list,
    question: str,
    history: str,
    model_provider: str,
    user_id: Optional[str],
    userId: Optional[str],
    meter: Optional[UsageMeter] = None,
    auth_info: Any = None,
) -> Dict[str, Any]:
    data_urls = [
        f"data:{mime};base64,{_vision_base64.b64encode(raw).decode('utf-8')}"
        for _, raw, mime in raw_images
    ]

    effective_question = (question or "").strip() or (
        "Kiểm tra giúp tôi cây trong ảnh đang bị vấn đề gì và hướng dẫn cách xử lý?"
    )
    uid = _trusted_user_id(auth_info, userId or user_id) or None

    history_items = []
    try:
        parsed_hist = _vision_json.loads(history) if history else []
        if isinstance(parsed_hist, list):
            history_items = parsed_hist[-6:]
    except Exception:
        history_items = []

    history_lines = []
    for h in history_items:
        if isinstance(h, dict):
            role_label = "Bà con" if h.get("role") == "user" else "Ea AI"
            text_val = str(h.get("content") or h.get("text") or "").strip()
            if text_val:
                history_lines.append(f"{role_label}: {text_val[:800]}")
    history_text = "\n".join(history_lines)

    def _safe_farm_ctx() -> str:
        if not uid:
            return ""
        try:
            return get_farm_context(uid, effective_question) or ""
        except Exception as exc:
            print(f"[ChatWithImages] Lỗi get_farm_context: {exc}")
            return ""

    with _VisionExecutor(max_workers=2) as executor:
        yolo_future = executor.submit(_call_yolo_predict, raw_images, 3.5)
        farm_future = executor.submit(_safe_farm_ctx)
        yolo_res = yolo_future.result()
        farm_context_text = farm_future.result()

    yolo_diseases = [
        d for d in (yolo_res.get("diseases") or [])
        if isinstance(d, dict) and str(d.get("name") or "").strip()
    ]
    detected_names = [str(d.get("name")).strip() for d in yolo_diseases]
    yolo_hint_lines = []
    if yolo_res.get("status"):
        yolo_hint_lines.append(f"- Trạng thái YOLO: {yolo_res['status']}")
    for d in yolo_diseases:
        conf = d.get("confidence", "")
        conf_str = f" (độ tin cậy {conf})" if conf != "" else ""
        yolo_hint_lines.append(f"- Phát hiện: {d.get('name')}{conf_str}")
    for adv in (yolo_res.get("advice") or [])[:4]:
        yolo_hint_lines.append(f"- Gợi ý sơ bộ: {adv}")
    yolo_hint_text = (
        "\n".join(yolo_hint_lines)
        if yolo_hint_lines
        else "Không phát hiện 5 bệnh sầu riêng trong tập huấn luyện YOLO nội bộ."
    )

    lookup_query = f"{effective_question} {' '.join(detected_names)}".strip()
    pest_prompt_text, pre_images, pre_videos, _, _ = build_pest_disease_media_context(
        lookup_query, history_text
    )

    provider_key = "deepseek" if str(model_provider).lower() == "deepseek" else "gemini"
    selected_llm = llms.get(provider_key) or llms.get("gemini") or llms.get("deepseek")
    if selected_llm is None:
        raise HTTPException(status_code=503, detail="Mô hình AI hiện chưa sẵn sàng.")

    rag_snippets = []
    raw_source_files: List[str] = []
    try:
        active_retriever = (
            (retrievers.get("expert") or retrievers.get("standard"))
            if provider_key == "deepseek"
            else (retrievers.get("standard") or retrievers.get("expert"))
        )
        img_rag_limit = 3 if provider_key == "deepseek" else 2
        if active_retriever is not None:
            docs = _dedupe_retrieved_docs(active_retriever.invoke(lookup_query))[:img_rag_limit]
            if meter is not None:
                meter.add("embedding", "gemini-embedding", estimate_tokens(lookup_query), 0, estimated=True)
            for doc in docs:
                meta = getattr(doc, "metadata", {}) or {}
                src_raw = str(meta.get("source") or "").strip()
                src_label = os.path.basename(src_raw) if src_raw else "Tài liệu kỹ thuật"
                if src_raw and src_raw not in raw_source_files:
                    raw_source_files.append(src_raw)
                snippet = str(getattr(doc, "page_content", "") or "").strip()
                if snippet:
                    rag_snippets.append(f"[Nguồn: {src_label}]\n{snippet}")
    except Exception as rag_exc:
        print(f"[ChatWithImages] Bỏ qua lỗi RAG PDF: {rag_exc}")

    rag_context_text = "\n\n".join(rag_snippets) if rag_snippets else "(Chưa có trích đoạn PDF khớp trực tiếp.)"

    system_prompt = (
        "Bạn là Trợ lý Nông nghiệp Ea AI chuyên tư vấn sâu bệnh cây trồng (sầu riêng, cà phê, hồ tiêu...) "
        "bằng tiếng Việt thân thiện, dễ hiểu cho bà con nông dân. Trả lời đầy đủ, chi tiết theo mức độ vấn đề trên ảnh, không tự cắt ngắn.\n\n"
        "QUY TẮC CHẨN ĐOÁN ẢNH KẾT HỢP (BẮT BUỘC):\n"
        "1. Hệ thống có mô hình khoanh vùng nội bộ chỉ nhận diện được 5 bệnh phổ biến trên sầu riêng. "
        "Bạn PHẢI quan sát trực tiếp hình ảnh bà con gửi để tự kiểm chứng:\n"
        "   - Nếu kết quả gợi ý nội bộ khớp với dấu hiệu bạn thấy trên ảnh -> khẳng định rõ và giải thích triệu chứng cụ thể trên ảnh.\n"
        "   - Nếu gợi ý nội bộ báo 'Khỏe mạnh' hoặc trống NHƯNG trên ảnh bạn nhìn thấy rõ bệnh khác (như thán thư, đốm rong, thối trái, rầy, nhện đỏ...), "
        "thiếu dinh dưỡng, cháy phân, hoặc cây trồng khác -> BẮT BUỘC chẩn đoán thẳng dựa theo hình ảnh thực tế, không bị rập khuôn.\n"
        "   - Nếu ảnh quá mờ, ngược sáng, chụp quá xa hoặc không phải ảnh cây trồng -> nói nhẹ nhàng và hướng dẫn bà con chụp lại cận cảnh vùng lá/thân/trái bị bệnh.\n"
        "2. Trình bày rõ ràng theo 3 mục (mỗi mục đầy đủ chi tiết cần thiết):\n"
        "   🔍 **Chẩn đoán trên ảnh:** (Tên bệnh/sâu hại hoặc tình trạng + dấu hiệu thấy rõ trên ảnh)\n"
        "   💊 **Cách xử lý khuyến nghị:** (Vệ sinh vườn/cắt tỉa + hoạt chất hoặc cách chăm sóc thực tế; đối chiếu Nhật ký nông hộ bên dưới để nhắc tránh phun trùng hoạt chất hoặc lưu ý thời gian cách ly)\n"
        "   🛡️ **Phòng ngừa & Lưu ý:** (biện pháp phòng bệnh, lưu ý an toàn khi dùng thuốc)\n"
        "3. KHÔNG nhắc từ 'RAG', 'YOLO' hay thuật ngữ kỹ thuật rườm rà với bà con (hãy gọi là 'kho dữ liệu của Ea Agri'). "
        "KHÔNG tự ý nói hệ thống chưa có video hoặc ảnh minh họa; hệ thống sẽ tự đính kèm nếu có.\n"
        "4. Không chào hỏi dài dòng.\n\n"
        f"[GỢI Ý KHOANH VÙNG NỘI BỘ]\n{yolo_hint_text}\n\n"
        f"[KHO DỮ LIỆU SÂU BỆNH EA AGRI]\n{pest_prompt_text or '(Chưa có mục khớp trực tiếp)'}\n\n"
        f"[NHẬT KÝ NÔNG HỘ CỦA NGƯỜI DÙNG]\n{farm_context_text or '(Người dùng chưa có nhật ký hoặc chưa đăng nhập)'}\n\n"
        f"[TÀI LIỆU KỸ THUẬT NỘI BỘ]\n{rag_context_text}"
    )

    user_prompt_text = effective_question
    if history_text:
        user_prompt_text = f"Ngữ cảnh trao đổi trước đó:\n{history_text}\n\nCâu hỏi / yêu cầu hiện tại: {effective_question}"

    human_content = [{"type": "text", "text": user_prompt_text}] + [
        {"type": "image_url", "image_url": {"url": url}} for url in data_urls
    ]

    messages = [
        _VisionSystemMessage(content=system_prompt),
        _VisionHumanMessage(content=human_content),
    ]

    return {
        "provider_key": provider_key,
        "selected_llm": selected_llm,
        "messages": messages,
        "effective_question": effective_question,
        "lookup_query": lookup_query,
        "history_text": history_text,
        "pest_prompt_text": pest_prompt_text,
        "pre_images": pre_images,
        "pre_videos": pre_videos,
        "raw_source_files": raw_source_files,
        "yolo_res": yolo_res,
        "yolo_diseases": yolo_diseases,
        "meter": meter,
    }


def _build_image_chat_response(answer_text: str, state: Dict[str, Any]) -> ChatResponse:
    clean_answer = (answer_text or "").strip() or (
        "Ea AI đã xem ảnh nhưng chưa đọc được rõ triệu chứng. Bà con vui lòng chụp cận cảnh hơn giúp Ea AI nhé!"
    )
    post_images, post_videos = fetch_disease_media(
        state["lookup_query"], clean_answer, state["history_text"]
    )
    merged_images = _dedupe_media_dicts(
        list(state["pre_images"] or []) + list(post_images or []), "imageUrl"
    )
    merged_videos = _dedupe_media_dicts(
        list(state["pre_videos"] or []) + list(post_videos or []), "url"
    )

    disease_images = [
        DiseaseImage(name=item["name"], imageUrl=item["imageUrl"])
        for item in merged_images[:3]
        if item.get("imageUrl")
    ]
    disease_videos = [
        DiseaseVideo(**item)
        for item in merged_videos[:4]
        if item.get("url")
    ]

    candidate_sources = build_clean_sources(
        state["raw_source_files"],
        has_pest_disease_db=bool(state["pest_prompt_text"] or disease_images or disease_videos),
    )
    final_sources = (
        candidate_sources
        if should_append_sources(clean_answer, candidate_sources, state["effective_question"])
        else []
    )

    return ChatResponse(
        answer=clean_answer,
        sources=final_sources,
        needs_follow_up=False,
        follow_up_questions=[],
        follow_up_options=[],
        images=disease_images,
        videos=disease_videos,
        processed_images=state["yolo_res"].get("processed_images", []),
        yolo_detections=state["yolo_diseases"],
    )


@app.post("/api/chat-with-images", response_model=ChatResponse)
async def chat_with_images_endpoint(
    files: List[UploadFile] = File(...),
    question: str = Form(""),
    history: str = Form("[]"),
    model_provider: str = Form("gemini"),
    user_id: Optional[str] = Form(None),
    userId: Optional[str] = Form(None),
    auth_info: Any = Depends(verify_security),
):
    raw_images = await _read_uploaded_images(files)
    meter = UsageMeter(endpoint="/api/chat-with-images", images=len(raw_images))
    reservation = _billing_reserve(auth_info, meter.endpoint, len(raw_images))
    try:
        state = _prepare_image_chat_state(raw_images, question, history, model_provider, user_id, userId, meter, auth_info)
    except Exception as exc:
        billing.refund(reservation, str(exc))
        raise
    try:
        answer_text = _invoke_llm_metered(state["selected_llm"], state["messages"], meter)
    except Exception as llm_exc:
        print(f"[ChatWithImages] Lỗi Vision LLM ({state['provider_key']}): {llm_exc}")
        billing.refund(reservation, str(llm_exc))
        raise HTTPException(status_code=502, detail=GENERIC_AI_ERROR)
    resp_obj = _build_image_chat_response(answer_text, state)
    for key, value in _credit_fields(billing.finish(reservation, meter)).items():
        setattr(resp_obj, key, value)
    return resp_obj


@app.post("/api/chat-with-images-stream")
async def chat_with_images_stream_endpoint(
    files: List[UploadFile] = File(...),
    question: str = Form(""),
    history: str = Form("[]"),
    model_provider: str = Form("gemini"),
    user_id: Optional[str] = Form(None),
    userId: Optional[str] = Form(None),
    auth_info: Any = Depends(verify_security),
):

    raw_images = await _read_uploaded_images(files)
    meter = UsageMeter(endpoint="/api/chat-with-images-stream", images=len(raw_images))
    reservation = _billing_reserve(auth_info, meter.endpoint, len(raw_images))

    billed = {"done": False}

    def _event_stream():
        llm_stream = None
        try:
            yield _vision_json.dumps({"type": "status", "message": "Đang phân tích hình ảnh..."}, ensure_ascii=False) + "\n"
            state = _prepare_image_chat_state(raw_images, question, history, model_provider, user_id, userId, meter, auth_info)
            chunks: List[str] = []
            llm_stream = _iter_llm_stream_chunks(state["selected_llm"], state["messages"], meter)
            for delta in llm_stream:
                chunks.append(delta)
                yield _vision_json.dumps({"type": "chunk", "delta": delta}, ensure_ascii=False) + "\n"

            resp_obj = _build_image_chat_response("".join(chunks), state)
            done_payload = resp_obj.model_dump()
            done_payload.update(_credit_fields(billing.finish(reservation, meter)))
            billed["done"] = True
            done_payload["type"] = "done"
            yield _vision_json.dumps(done_payload, ensure_ascii=False) + "\n"
        except Exception as exc:
            print(f"[ChatWithImagesStream] Error: {exc}")
            if not billed["done"]:
                billing.refund(reservation, str(exc))
                billed["done"] = True
            yield _vision_json.dumps({"type": "error", "detail": _public_error(exc)}, ensure_ascii=False) + "\n"
        finally:
            if not billed["done"]:
                if llm_stream is not None:
                    llm_stream.close()
                billing.finish(reservation, meter)
                billed["done"] = True

    stream = _event_stream()

    def _close_stream() -> None:
        stream.close()  # chạy finally ở trên ngay khi client ngắt
        if not billed["done"]:
            billed["done"] = True
            billing.refund(reservation, "client_disconnected")

    return ClosingStreamingResponse(
        stream,
        on_close=_close_stream,
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


class WalletGrantRequest(BaseModel):
    uid: str
    payment_id: str
    pack_id: str  # "TOPUP_S" | "TOPUP_M"


class DetectionChargeRequest(BaseModel):
    images: int = 1


@app.get("/api/wallet")
async def wallet_endpoint(auth_info: Any = Depends(verify_security)):
    """Số dư credits, gói hiện tại, ngày cấp lại và 20 giao dịch gần nhất của chính người dùng."""
    uid = billing.uid_from_auth(auth_info)
    if not uid:
        raise HTTPException(status_code=400, detail="Cần đăng nhập bằng Firebase để xem ví credits.")
    try:
        return billing.get_wallet(uid)
    except Exception as exc:
        print(f"[api/wallet] Error: {exc}")
        raise HTTPException(status_code=500, detail="Không đọc được ví credits, bà con thử lại nhé.")


@app.post("/api/wallet/grant")
async def wallet_grant_endpoint(body: WalletGrantRequest, auth_info: Any = Depends(verify_security)):
    """Chỉ dành cho máy chủ thanh toán (X-API-Key): cộng credits nạp lẻ SAU KHI đã xác minh giao dịch.

    Gói tháng không cấp ở đây – gói đi theo users/{uid}/subscription/info.
    """
    if not isinstance(auth_info, dict) or auth_info.get("type") != "api_key":
        raise HTTPException(status_code=403, detail="Chỉ máy chủ nội bộ mới được cộng credits.")
    try:
        return billing.grant_topup(body.uid, body.payment_id, body.pack_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/usage/detection")
async def detection_charge_endpoint(body: DetectionChargeRequest, auth_info: Any = Depends(verify_security)):
    """Trừ credits cho một lần chẩn đoán ảnh bằng dịch vụ YOLO (/predict) mà app gọi trực tiếp.

    Phí cố định DETECTION_CREDITS_PER_CALL (mô hình nội bộ, không tốn token LLM).
    """
    images = max(1, min(int(body.images or 1), 5))
    meter = UsageMeter(endpoint="/predict", images=images, fixed_credits=pricing.DETECTION_CREDITS_PER_CALL)
    meter.add("detection", "yolo-internal", 0, 0)
    reservation = _billing_reserve(auth_info, meter.endpoint, 0)
    if reservation is None:
        return {"credits_used": 0, "credits_left": None}
    summary = billing.finish(reservation, meter)
    return _credit_fields(summary) or {"credits_used": None, "credits_left": None}


@app.get("/api/debug/farm-context", response_model=FarmContextDebugResponse, dependencies=[Depends(verify_security)])
async def farm_context_debug(userId: str = Query(..., min_length=1)):
    if os.getenv("FARM_CONTEXT_DEBUG", "").lower() not in {"1", "true", "yes", "on"}:
        raise HTTPException(
            status_code=404,
            detail="Debug endpoint is disabled. Set FARM_CONTEXT_DEBUG=true to enable it locally.",
        )

    try:
        db = get_firestore_client()
        if db is None:
            return FarmContextDebugResponse(
                enabled=True,
                user=mask_user_id(userId),
                firebase_connected=False,
                farmAddress_docs=0,
                diary_entries=0,
                context_chars=0,
            )

        address_records, diary_records = fetch_farm_records(userId)
        context = format_farm_context(address_records, diary_records)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Khong doc duoc Firestore: {exc}")

    return FarmContextDebugResponse(
        enabled=True,
        user=mask_user_id(userId),
        firebase_connected=True,
        farmAddress_docs=len(address_records),
        diary_entries=len(diary_records),
        context_chars=len(context),
    )
