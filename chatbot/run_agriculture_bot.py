import os
import glob
import shutil
from types import SimpleNamespace
from dotenv import load_dotenv
import requests
try:
    import gradio as gr
except ModuleNotFoundError:
    gr = None
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# Load environment variables
load_dotenv(override=True)
os.environ['GOOGLE_API_KEY'] = os.getenv('GOOGLE_API_KEY', '')

# Config
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
DEEPSEEK_VISION_MODEL = os.getenv("DEEPSEEK_VISION_MODEL", "deepseek-flash")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
db_name = "vector_db_agri_gemini"


class DeepSeekChat:
    def __init__(self, model: str, temperature: float = 0.3):
        self.model = model
        self.temperature = temperature
        self.api_key = os.getenv("DEEPSEEK_API_KEY", "")
        self.base_url = DEEPSEEK_BASE_URL.rstrip("/")

        if not self.api_key:
            raise ValueError("Chua co DEEPSEEK_API_KEY trong file .env")

    @staticmethod
    def _message_has_images(message) -> bool:
        content = getattr(message, "content", None)
        if not isinstance(content, list):
            return False
        return any(
            isinstance(part, dict) and part.get("type") in ("image_url", "image")
            for part in content
        )

    def _convert_message(self, message):
        message_type = message.__class__.__name__
        if message_type == "SystemMessage":
            role = "system"
        elif message_type == "AIMessage":
            role = "assistant"
        else:
            role = "user"

        content = message.content
        if isinstance(content, list):
            normalized = []
            for part in content:
                if isinstance(part, dict):
                    normalized.append(dict(part))
                elif isinstance(part, str):
                    normalized.append({"type": "text", "text": part})
                else:
                    normalized.append({"type": "text", "text": str(part)})
            content = normalized

        return {"role": role, "content": content}

    def _prepare_request(self, messages):
        has_images = any(self._message_has_images(m) for m in messages)
        payload_messages = [self._convert_message(message) for message in messages]

        candidate_models = [self.model]
        if has_images:
            candidate_models = []
            for m_name in (
                DEEPSEEK_VISION_MODEL,
                "deepseek-flash",
                "deepseek-v4-flash-vision-exp",
            ):
                if m_name and m_name not in candidate_models:
                    candidate_models.append(m_name)

        return has_images, payload_messages, candidate_models

    def invoke(self, messages):
        has_images, payload_messages, candidate_models = self._prepare_request(messages)
        last_response = None
        for idx, model_name in enumerate(candidate_models):
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model_name,
                    "temperature": self.temperature,
                    "messages": payload_messages,
                },
                timeout=75 if has_images else 60,
            )
            last_response = response
            if response.status_code in (400, 404) and idx + 1 < len(candidate_models):
                continue
            response.raise_for_status()
            data = response.json()
            return SimpleNamespace(content=data["choices"][0]["message"]["content"])

        last_response.raise_for_status()

    def stream(self, messages):
        import json as _json

        has_images, payload_messages, candidate_models = self._prepare_request(messages)
        last_response = None
        for idx, model_name in enumerate(candidate_models):
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model_name,
                    "temperature": self.temperature,
                    "messages": payload_messages,
                    "stream": True,
                },
                stream=True,
                timeout=75 if has_images else 60,
            )
            last_response = response
            if response.status_code in (400, 404) and idx + 1 < len(candidate_models):
                response.close()
                continue
            response.raise_for_status()
            response.encoding = "utf-8"
            try:
                for raw_line in response.iter_lines(decode_unicode=True):
                    if not raw_line:
                        continue
                    line = raw_line.strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk_json = _json.loads(data_str)
                    except Exception:
                        continue
                    choices = chunk_json.get("choices") or []
                    if not choices:
                        continue
                    delta = (choices[0].get("delta") or {}).get("content")
                    if delta:
                        yield SimpleNamespace(content=delta)
            finally:
                response.close()
            return

        last_response.raise_for_status()

def initialize_rag():
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-2")

    base_folder = "knowledge-base"
    vectorstore = Chroma(persist_directory=db_name, embedding_function=embeddings)
    
    # Lấy danh sách các file đã được nhúng trong DB (chuẩn hóa đường dẫn đa nền tảng Windows/Linux)
    existing_data = vectorstore.get(include=["metadatas"])
    existing_sources = set()
    existing_basenames = set()
    for meta in existing_data.get("metadatas", []):
        if meta and "source" in meta:
            raw_src = str(meta["source"]).replace("\\", "/")
            existing_sources.add(os.path.normpath(raw_src).replace("\\", "/"))
            existing_basenames.add(os.path.basename(raw_src))
            
    # Quét thư mục TẤT CẢ các thư mục con để tìm file PDF mới
    from langchain_community.document_loaders import PyPDFLoader
    pdf_files = glob.glob(os.path.join(base_folder, "**", "*.pdf"), recursive=True)
    new_documents = []
    
    for pdf_file in pdf_files:
        norm_path = os.path.normpath(pdf_file).replace("\\", "/")
        base_name = os.path.basename(norm_path)
        if norm_path not in existing_sources and base_name not in existing_basenames:
            print(f"📄 Phát hiện tài liệu mới: {base_name}")
            loader = PyPDFLoader(pdf_file)
            new_documents.extend(loader.load())
            
    if new_documents:
        print(f"Tổng số trang mới cần học: {len(new_documents)}")
        print("Đang chia nhỏ văn bản (Chunking)...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        chunks = text_splitter.split_documents(new_documents)
        print(f"Đã tạo ra {len(chunks)} chunks mới")
        
        if len(chunks) > 0:
            print("Đang gửi dữ liệu mới cho Gemini nhúng (Vui lòng chờ)...")
            batch_size = 80
            for i in range(0, len(chunks), batch_size):
                batch = chunks[i : i + batch_size]
                vectorstore.add_documents(batch)
                print(f"  -> Đã nhúng {min(i + batch_size, len(chunks))}/{len(chunks)} chunks")
            print("✅ Đã cập nhật xong dữ liệu mới vào hệ thống!")
        else:
            print("⚠️ CẢNH BÁO: Tài liệu mới tải lên là file ảnh hoặc file rỗng (không có chữ dạng Text). Hệ thống đã bỏ qua.")
    else:
        print("✅ Không có tài liệu nào mới, tự động bỏ qua bước nhúng để tiết kiệm 100% Token API...")

    print(f"Vectorstore đã sẵn sàng với tổng cộng {vectorstore._collection.count()} chunks")

    # Tối ưu tốc độ phản hồi: giữ k=3 (tiêu chuẩn) và k=4 (chuyên sâu) để giảm độ trễ LLM nhưng vẫn đủ ngữ cảnh.
    retrievers = {
        "standard": vectorstore.as_retriever(search_kwargs={"k": 3}),
        "expert": vectorstore.as_retriever(search_kwargs={"k": 4}),
    }
    # Bỏ max_tokens để AI không bị ngắt câu giữa chừng
    llms = {
        "gemini": ChatGoogleGenerativeAI(temperature=0.3, model=GEMINI_MODEL),
        "deepseek": DeepSeekChat(temperature=0.3, model=DEEPSEEK_MODEL),
    }
    
    return retrievers, llms

def run_ui():
    if gr is None:
        print("Chua cai gradio, khong the chay giao dien local. API FastAPI van co the hoat dong.")
        return

    print("Đang thiết lập hệ thống AI...")
    try:
        retrievers, llms = initialize_rag()
    except Exception as e:
        print(f"Lỗi khởi tạo hệ thống: {e}")
        return

    system_template = """Bạn là Trợ lý AI nông nghiệp của dự án Ea Agri.
Hãy xưng hô là "tôi" hoặc "Ea Agri", và gọi người dùng là "bà con" hoặc "bạn" một cách tự nhiên.
Quy tắc xưng hô và mở đầu (CRITICAL GREETING RULE):
- Chỉ chào hỏi (ví dụ: "Chào bạn", "Chào bà con") ở lượt hội thoại đầu tiên khi mới bắt đầu hoặc khi người dùng chủ động chào.
- Trong các lượt chat/câu hỏi tiếp theo trong luồng hội thoại, TUYỆT ĐỐI KHÔNG lặp lại câu chào "Chào bạn", "Chào bà con" hay cấu trúc rập khuôn nữa!
- Hãy mở đầu linh hoạt, tự nhiên, đa dạng, không cố định, ví dụ như: "Dạ, Ea Agri xin giải đáp...", "Dạ đối với vấn đề này...", "Dạ thưa bà con...", "Ea Agri xin chia sẻ thêm...", hoặc đi thẳng luôn vào nhận định chuyên môn mà không cần rào đón.

Quy tắc trả lời:
1. Nếu người dùng chỉ chào hỏi ngắn (ví dụ: "Hi", "Chào bạn", "Cảm ơn"): Hãy đáp lại lịch sự, thân thiện và KHÔNG nhắc đến nguồn tham khảo.
2. Nếu người dùng hỏi kiến thức nông nghiệp có trong tài liệu RAG: Hãy dựa vào tài liệu được cung cấp dưới đây để trả lời ngắn gọn, đúng trọng tâm. Ở ĐÚNG CUỐI câu trả lời, BẮT BUỘC phải tự động thêm dòng trích dẫn nguồn theo đúng định dạng: `\n\n*(Nguồn tham khảo: tên_file.pdf)*`.
3. Khi kiến thức không có trong tài liệu RAG hoặc RAG trống: Bạn ĐƯỢC PHÉP mở rộng sử dụng kiến thức nông nghiệp chuyên môn tổng hợp (General AI Knowledge) để tư vấn đầy đủ cho bà con. Khi sử dụng kiến thức mở rộng bên ngoài, bắt buộc giải thích thân thiện: "Dạ, hiện trong kho dữ liệu của Ea Agri chưa ghi nhận chi tiết này, tuy nhiên theo kiến thức nông nghiệp thực tế..." và KHÔNG tự ghi nguồn tham khảo giả. Tuyệt đối không từ chối trả lời nếu câu hỏi thuộc lĩnh vực nông nghiệp!
"""

    def chat(question, history, model_provider="gemini"):
        selected_llm = llms.get(model_provider or "gemini", llms["gemini"])
        selected_retriever = retrievers.get("expert") if model_provider == "deepseek" else retrievers.get("standard")

        search_query = question
        if history:
            last_msg = history[-1]
            if isinstance(last_msg, dict) and last_msg.get("role") == "user":
                search_query = last_msg.get("content", "") + " - " + question
            elif isinstance(last_msg, (list, tuple)) and len(last_msg) == 2:
                search_query = last_msg[0] + " - " + question
                
        docs = selected_retriever.invoke(search_query)
        
        # Trích xuất tên các file làm nguồn tham khảo
        context_parts = []
        source_names = set()
        for doc in docs:
            # Lấy tên file gốc từ metadata
            source_file = os.path.basename(doc.metadata.get("source", "Tài liệu ẩn"))
            source_names.add(source_file)
            context_parts.append(f"[Nguồn: {source_file}]\n{doc.page_content}")
            
        context = "\n\n".join(context_parts)
        prompt = f"Tài liệu tham khảo:\n{context}\n\nCâu hỏi của người dùng: {question}"
        
        messages = [SystemMessage(content=system_template)]
        for msg in history:
            if isinstance(msg, dict):
                if msg.get("role") == "user":
                    messages.append(HumanMessage(content=msg.get("content", "")))
                elif msg.get("role") == "assistant":
                    messages.append(AIMessage(content=msg.get("content", "")))
            elif isinstance(msg, (list, tuple)) and len(msg) == 2:
                messages.append(HumanMessage(content=msg[0]))
                messages.append(AIMessage(content=msg[1]))
                
        messages.append(HumanMessage(content=prompt))
        response = selected_llm.invoke(messages)
        return response.content

    print("Đang khởi chạy giao diện Chatbot...")
    # Loại bỏ tham số type="messages" không còn được hỗ trợ trên Gradio v6
    view = gr.ChatInterface(
        fn=chat, 
        title="🌿 Chuyên Gia AI Nông Nghiệp",
        description="Trợ lý AI tư vấn kỹ thuật canh tác sầu riêng.",
        additional_inputs=[
            gr.Dropdown(
                choices=["gemini", "deepseek"],
                value="gemini",
                label="Chon model"
            )
        ]
    ).launch(inbrowser=True)

if __name__ == "__main__":
    run_ui()
