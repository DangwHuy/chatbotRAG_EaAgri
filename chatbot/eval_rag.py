import argparse
import csv
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Đảm bảo import và đường dẫn tương đối ("knowledge-base", "vector_db_agri_gemini")
# hoạt động đúng như khi khởi chạy server từ bên trong thư mục chatbot/
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


def _compose_question(cau_hoi: str, nhan_benh: str) -> str:
    """
    Ghép câu hỏi và nhãn bệnh đầu vào từ CSV cho luồng đánh giá văn bản.
    (Lưu ý: Với ảnh thực tế, endpoint /api/chat-with-images tự gọi YOLO cổng 8001
    và ghép detected_names vào lookup_query theo chatbot/api_server.py:1213).
    """
    q = (cau_hoi or "").strip()
    label = (nhan_benh or "").strip()
    if q and label:
        if label.lower() in q.lower():
            return q
        return f"{q} {label}".strip()
    return q or label


def _load_vectorstore() -> Chroma:
    from run_agriculture_bot import db_name

    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-2")
    return Chroma(persist_directory=db_name, embedding_function=embeddings)


def run_rag_flow(
    question: str,
    model_provider: str,
    vectorstore: Chroma,
    llms: Dict[str, Any],
    user_id: str = "",
) -> Tuple[str, List[Dict[str, Any]], float]:
    """
    Thực thi đúng luồng xử lý của _prepare_text_chat_state & _build_text_chat_response
    trong chatbot/api_server.py:816-1003 (k=3 cho Tiêu chuẩn, k=4 cho Chuyên sâu,
    kèm fast_media_hit và build_pest_disease_media_context), đồng thời thu thập
    điểm khoảng cách L2 từ ChromaDB của từng chunk.
    """
    from api_server import (
        analyze_user_intent,
        build_analysis_query,
        build_retrieval_query,
        extract_follow_up_questions,
        extract_text,
        finalize_answer,
        system_template_expert,
        system_template_standard,
    )
    from farm_context import (
        build_pest_disease_media_context,
        get_farm_context,
        is_media_request,
        search_pest_diseases,
    )

    t0 = time.perf_counter()

    selected_llm = llms[model_provider]
    k = 5 if model_provider == "deepseek" else 3
    fetch_k = 15 if model_provider == "deepseek" else 10
    current_system_template = (
        system_template_expert
        if model_provider == "deepseek"
        else system_template_standard
    )

    history: List[Dict[str, str]] = []
    router_llm = llms.get("gemini", selected_llm)
    intent = analyze_user_intent(question, history, router_llm)

    pest_disease_context = ""
    pre_matched_images: List[Dict[str, str]] = []
    pre_matched_videos: List[Dict[str, Any]] = []

    if intent in {"DISEASE_DIAGNOSIS", "DISEASE_IMAGE"}:
        (
            pest_disease_context,
            pre_matched_images,
            pre_matched_videos,
            _,
            _,
        ) = build_pest_disease_media_context(question, "")
    elif intent == "FARM_QUERY":
        if search_pest_diseases(question, min_score=70, limit=1):
            (
                pest_disease_context,
                pre_matched_images,
                pre_matched_videos,
                _,
                _,
            ) = build_pest_disease_media_context(question, "")

    docs_with_scores: List[Tuple[Any, float]] = []
    analysis_query = question.strip().lower()
    fast_media_hit = (
        intent == "DISEASE_IMAGE"
        and is_media_request(question)
        and len(question.split()) <= 6
        and bool(pre_matched_images or pre_matched_videos)
    )

    if intent not in {"GREETING_OR_GENERAL", "FARM_INFO"} and not fast_media_hit:
        retrieval_query = build_retrieval_query(question, history)
        mmr_docs = vectorstore.max_marginal_relevance_search(
            retrieval_query, k=k, fetch_k=fetch_k, lambda_mult=0.78
        )
        scored_pool = vectorstore.similarity_search_with_score(
            retrieval_query, k=fetch_k
        )
        score_map = {
            (d.metadata.get("source"), d.metadata.get("page"), " ".join(d.page_content.split())): float(s)
            for d, s in scored_pool
        }
        seen_texts = set()
        for d in mmr_docs:
            norm_txt = " ".join(d.page_content.split())
            if not norm_txt or norm_txt in seen_texts:
                continue
            seen_texts.add(norm_txt)
            key = (d.metadata.get("source"), d.metadata.get("page"), norm_txt)
            docs_with_scores.append((d, score_map.get(key, -1.0)))
        analysis_query = build_analysis_query(question, history)
    elif intent == "FARM_INFO":
        analysis_query = build_analysis_query(question, history)

    context_parts: List[str] = []
    retrieved_chunks_meta: List[Dict[str, Any]] = []

    for doc, score in docs_with_scores:
        source_file = os.path.basename(doc.metadata.get("source", "Tài liệu ẩn"))
        page_num = doc.metadata.get("page_label") or doc.metadata.get("page")
        context_parts.append(f"[Nguồn: {source_file}]\n{doc.page_content}")
        retrieved_chunks_meta.append(
            {
                "ten_tai_lieu": source_file,
                "trang": page_num,
                "diem_tuong_dong": float(score),
            }
        )

    context = "\n\n".join(context_parts)

    farm_context = ""
    if intent in {"DISEASE_DIAGNOSIS", "FARM_INFO"} and user_id:
        farm_context = get_farm_context(user_id, analysis_query)

    prompt_parts: List[str] = []
    if farm_context:
        prompt_parts.append(f"Ngữ cảnh vườn từ app:\n{farm_context}")
    if pest_disease_context:
        prompt_parts.append(pest_disease_context)
    if context:
        prompt_parts.append(f"Tài liệu tham khảo:\n{context}")
    prompt_parts.append(f"Câu hỏi của người dùng: {question}")
    prompt = "\n\n".join(prompt_parts)

    messages = [
        SystemMessage(content=current_system_template),
        HumanMessage(content=prompt),
    ]
    response = selected_llm.invoke(messages)
    raw_answer = extract_text(response.content)
    follow_up_questions = (
        []
        if intent == "GREETING_OR_GENERAL"
        else extract_follow_up_questions(raw_answer)
    )
    answer = finalize_answer(raw_answer, follow_up_questions)

    elapsed = round(time.perf_counter() - t0, 4)
    return answer, retrieved_chunks_meta, elapsed


def run_no_rag_baseline(question: str, llm: Any) -> Tuple[str, List[Dict[str, Any]], float]:
    """
    Đối chứng: Gọi trực tiếp LLM hoàn toàn KHÔNG truy xuất ChromaDB,
    KHÔNG tra cứu kho pest_diseases và KHÔNG đọc nhật ký nông hộ Firestore.
    """
    from api_server import extract_text

    t0 = time.perf_counter()
    messages = [HumanMessage(content=question)]
    response = llm.invoke(messages)
    elapsed = round(time.perf_counter() - t0, 4)
    return extract_text(response.content), [], elapsed


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Script đánh giá thực nghiệm RAG (Standard k=3 / Expert k=4 / No-RAG Baseline) cho Ea Agri."
    )
    parser.add_argument(
        "--input",
        default="questions.csv",
        help="Đường dẫn file CSV đầu vào (cột: id, cau_hoi, nhan_benh)",
    )
    parser.add_argument(
        "--output",
        default="results.jsonl",
        help="Đường dẫn file JSONL đầu ra",
    )
    parser.add_argument(
        "--baseline-provider",
        choices=["gemini", "deepseek"],
        default="gemini",
        help="Model dùng cho lần gọi LLM đối chứng không truy xuất (mặc định: gemini)",
    )
    parser.add_argument(
        "--user-id",
        default="",
        help="Firebase userId tùy chọn nếu muốn kiểm thử kèm ngữ cảnh nhật ký vườn",
    )
    args = parser.parse_args()

    caller_cwd = os.getcwd()
    input_path = (
        args.input
        if os.path.isabs(args.input)
        else os.path.abspath(os.path.join(caller_cwd, args.input))
    )
    output_path = (
        args.output
        if os.path.isabs(args.output)
        else os.path.abspath(os.path.join(caller_cwd, args.output))
    )

    if not os.path.exists(input_path):
        print(f"Lỗi: Không tìm thấy file đầu vào '{input_path}'", file=sys.stderr)
        return 1

    os.chdir(SCRIPT_DIR)
    load_dotenv(override=True)

    from run_agriculture_bot import initialize_rag

    _, llms = initialize_rag()
    vectorstore = _load_vectorstore()

    with open(input_path, mode="r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        rows = list(reader)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    with open(output_path, mode="w", encoding="utf-8") as out_file:
        for row in rows:
            q_id = (row.get("id") or "").strip()
            cau_hoi = row.get("cau_hoi") or ""
            nhan_benh = row.get("nhan_benh") or ""
            full_question = _compose_question(cau_hoi, nhan_benh)

            if not full_question:
                continue

            # 1. Luồng Tiêu chuẩn (gemini-2.5-flash, k=3)
            ans_std, chunks_std, t_std = run_rag_flow(
                question=full_question,
                model_provider="gemini",
                vectorstore=vectorstore,
                llms=llms,
                user_id=args.user_id,
            )
            out_file.write(
                json.dumps(
                    {
                        "id": q_id,
                        "luong": "standard_gemini",
                        "cau_tra_loi": ans_std,
                        "chunks_truy_xuat": chunks_std,
                        "thoi_gian_phan_hoi": t_std,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            out_file.flush()

            # 2. Luồng Chuyên sâu (deepseek-chat, k=4)
            ans_exp, chunks_exp, t_exp = run_rag_flow(
                question=full_question,
                model_provider="deepseek",
                vectorstore=vectorstore,
                llms=llms,
                user_id=args.user_id,
            )
            out_file.write(
                json.dumps(
                    {
                        "id": q_id,
                        "luong": "expert_deepseek",
                        "cau_tra_loi": ans_exp,
                        "chunks_truy_xuat": chunks_exp,
                        "thoi_gian_phan_hoi": t_exp,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            out_file.flush()

            # 3. Đối chứng: LLM không truy xuất (No-RAG)
            baseline_llm = llms[args.baseline_provider]
            ans_base, chunks_base, t_base = run_no_rag_baseline(
                question=full_question,
                llm=baseline_llm,
            )
            out_file.write(
                json.dumps(
                    {
                        "id": q_id,
                        "luong": f"no_rag_{args.baseline_provider}",
                        "cau_tra_loi": ans_base,
                        "chunks_truy_xuat": chunks_base,
                        "thoi_gian_phan_hoi": t_base,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            out_file.flush()

    print(f"Hoàn tất đánh giá {len(rows)} câu hỏi. Kết quả lưu tại: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
