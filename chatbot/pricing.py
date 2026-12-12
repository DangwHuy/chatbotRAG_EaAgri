"""Bảng giá model, quy đổi credits và bộ đếm token (UsageMeter) cho từng request.

1 credit = CREDIT_UNIT_VND đồng chi phí API (giá vốn). Credits trừ của người dùng
được tính từ token thật mà Gemini/DeepSeek báo về.

Tất cả tham số có thể ghi đè bằng biến môi trường, hoặc bằng document Firestore
`config/pricing` (xem billing.load_remote_pricing) mà không cần deploy lại.
GIÁ DƯỚI ĐÂY LÀ ƯỚC LƯỢNG – HÃY KIỂM TRA LẠI TRÊN TRANG GIÁ CHÍNH THỨC.
"""

from __future__ import annotations

import math
import os
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Cấu hình
# ---------------------------------------------------------------------------

USD_TO_VND = _env_float("BILLING_USD_TO_VND", 26000)
CREDIT_UNIT_VND = _env_float("BILLING_CREDIT_UNIT_VND", 50)
IMAGE_SURCHARGE_VND = _env_float("BILLING_IMAGE_SURCHARGE_VND", 10)  # YOLO + lưu ảnh, mỗi ảnh

# USD cho 1 triệu token: (input, output). Khóa so khớp theo tiền tố tên model.
MODEL_PRICES_USD_PER_M: Dict[str, tuple] = {
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-embedding": (0.15, 0.0),
    # Giọng đọc (TTS): input là chữ, output là token âm thanh (~25 token / giây)
    "gemini-3.8-flash-lite-tts": (0.50, 6.00),
    "gemini-3.8-flash-tts": (1.00, 20.00),
    "gemini-2.5-flash-preview-tts": (0.50, 10.00),
    # DeepSeek (api-docs.deepseek.com/quick_start/pricing): giá THẤP ĐIỂM, giờ cao điểm x2
    # (xem DEEPSEEK_PEAK_WINDOWS_UTC). deepseek-chat / deepseek-v4-flash cũ đều chạy và
    # tính giá như deepseek-flash.
    "deepseek-v4-pro": (0.66, 1.98),
    "deepseek-flash": (0.15, 0.60),
    "deepseek": (0.15, 0.60),  # deepseek-chat, deepseek-v4-flash, bản vision...
}
# Giá phần prompt DeepSeek đã lưu đệm (cache hit), giá thấp điểm.
CACHE_HIT_PRICE_USD_PER_M: Dict[str, float] = {
    "deepseek-v4-pro": 0.022,
    "deepseek": 0.003,
}
# DeepSeek cao điểm: 01:00–04:00 và 06:00–10:00 UTC (8h–11h, 13h–17h giờ VN), thứ 2–6.
# Bỏ qua ngày lễ Trung Quốc (lúc đó DeepSeek tính giá thấp điểm): thu dư, không thu thiếu.
DEEPSEEK_PEAK_WINDOWS_UTC = ((1, 4), (6, 10))
DEEPSEEK_PEAK_MULTIPLIER = 2.0
# Giá Google đã báo trước sẽ thay đổi: (ngày áp dụng YYYY-MM-DD, (input, output)).
SCHEDULED_PRICES_USD_PER_M: Dict[str, List[tuple]] = {
    "gemini-3.8-flash-lite-tts": [("2027-01-01", (1.00, 12.00))],
}
# Model không có trong bảng thì tính theo giá đắt (an toàn cho lợi nhuận).
FALLBACK_PRICE_USD_PER_M = (0.30, 2.50)

# Gói và hạn mức credits mỗi tháng
PLANS: Dict[str, Dict[str, Any]] = {
    "free": {"name": "Ea Cơ Bản", "price_vnd": 0, "monthly_credits": 15},
    "expert": {"name": "Ea Chuyên Gia", "price_vnd": 49000, "monthly_credits": 240},
    "farm": {"name": "Ea Nông Trại", "price_vnd": 149000, "monthly_credits": 750},
    # Doanh nghiệp: không trừ credits, chỉ ghi sổ chi phí
    "enterprise": {"name": "Doanh nghiệp", "price_vnd": 0, "monthly_credits": 0, "unlimited": True},
}
DEFAULT_PLAN_ID = "free"

# membership_tier trong users/{uid}/subscription/info (app + SePay + admin ghi) -> planId
TIER_TO_PLAN: Dict[str, str] = {
    "FREE": "free",
    "EXPERT": "expert",
    "PRO": "farm",
    "ENTERPRISE": "enterprise",
}

# Phí cố định cho một lần chẩn đoán ảnh bằng YOLO (/predict), tính theo số ảnh
DETECTION_CREDITS_PER_CALL = _env_float("BILLING_DETECTION_CREDITS", 1)

# Khóa = requestedTier trong upgrade_requests (giữ khớp với functions của app và admin)
TOPUP_PACKS: Dict[str, Dict[str, Any]] = {
    "TOPUP_S": {"name": "Nạp lẻ S", "price_vnd": 20000, "credits": 100},
    "TOPUP_M": {"name": "Nạp lẻ M", "price_vnd": 50000, "credits": 280},
}

# Số credits giữ chỗ trước khi gọi LLM (được hoàn phần dư sau khi quyết toán)
HOLD_TEXT_CREDITS = _env_float("BILLING_HOLD_TEXT", 3)
HOLD_TTS_CREDITS = _env_float("BILLING_HOLD_TTS", 3)  # một đoạn đọc tối đa ~600 ký tự
HOLD_IMAGE_BASE_CREDITS = _env_float("BILLING_HOLD_IMAGE_BASE", 3)
HOLD_PER_IMAGE_CREDITS = _env_float("BILLING_HOLD_PER_IMAGE", 2)
# Cho phép số dư âm tối đa bấy nhiêu credits khi quyết toán (không cắt ngang câu trả lời)
MAX_OVERDRAFT_CREDITS = _env_float("BILLING_MAX_OVERDRAFT", 3)


def apply_overrides(data: Dict[str, Any]) -> None:
    """Ghi đè cấu hình từ dict (vd. document Firestore config/pricing)."""
    global USD_TO_VND, CREDIT_UNIT_VND, IMAGE_SURCHARGE_VND, MAX_OVERDRAFT_CREDITS
    if not isinstance(data, dict):
        return
    if data.get("usd_to_vnd"):
        USD_TO_VND = float(data["usd_to_vnd"])
    if data.get("credit_unit_vnd"):
        CREDIT_UNIT_VND = float(data["credit_unit_vnd"])
    if data.get("image_surcharge_vnd") is not None:
        IMAGE_SURCHARGE_VND = float(data["image_surcharge_vnd"])
    if data.get("max_overdraft_credits") is not None:
        MAX_OVERDRAFT_CREDITS = float(data["max_overdraft_credits"])
    for key, value in (data.get("model_prices") or {}).items():
        if isinstance(value, (list, tuple)) and len(value) == 2:
            MODEL_PRICES_USD_PER_M[str(key)] = (float(value[0]), float(value[1]))
    for plan_id, plan in (data.get("plans") or {}).items():
        if isinstance(plan, dict):
            PLANS.setdefault(plan_id, {}).update(plan)
    for pack_id, pack in (data.get("topup_packs") or {}).items():
        if isinstance(pack, dict):
            TOPUP_PACKS.setdefault(pack_id, {}).update(pack)


# ---------------------------------------------------------------------------
# Tính tiền
# ---------------------------------------------------------------------------

def _today_iso() -> str:
    import datetime as _dt

    return _dt.date.today().isoformat()


def _normalize_model(model: str) -> str:
    name = str(model or "").strip().lower()
    if name.startswith("models/"):
        name = name[len("models/"):]
    return name


def is_deepseek_peak(now: Optional[Any] = None) -> bool:
    import datetime as _dt

    now = now or _dt.datetime.now(_dt.timezone.utc)
    if now.tzinfo is not None:
        now = now.astimezone(_dt.timezone.utc)
    if now.weekday() >= 5:
        return False
    return any(start <= now.hour < end for start, end in DEEPSEEK_PEAK_WINDOWS_UTC)


def _peak_factor(model: str, now: Optional[Any] = None) -> float:
    if _normalize_model(model).startswith("deepseek") and is_deepseek_peak(now):
        return DEEPSEEK_PEAK_MULTIPLIER
    return 1.0


def cache_hit_price(model: str, now: Optional[Any] = None) -> Optional[float]:
    """Giá 1M token prompt đã lưu đệm; None nếu model không có giá riêng (tính đủ giá)."""
    name = _normalize_model(model)
    for key in sorted(CACHE_HIT_PRICE_USD_PER_M, key=len, reverse=True):
        if name.startswith(key):
            return CACHE_HIT_PRICE_USD_PER_M[key] * _peak_factor(model, now)
    return None


def model_price(model: str, now: Optional[Any] = None) -> tuple:
    """Giá (input, output) USD / 1M token tại thời điểm [now] (mặc định: bây giờ)."""
    base = _base_model_price(model)
    factor = _peak_factor(model, now)
    return (base[0] * factor, base[1] * factor)


def _base_model_price(model: str) -> tuple:
    name = _normalize_model(model)
    # Khớp tiền tố dài nhất trước (gemini-2.5-flash-lite trước gemini-2.5-flash)
    for key in sorted(MODEL_PRICES_USD_PER_M, key=len, reverse=True):
        if name.startswith(key):
            price = MODEL_PRICES_USD_PER_M[key]
            today = _today_iso()
            for start, scheduled in SCHEDULED_PRICES_USD_PER_M.get(key, []):
                if today >= start:
                    price = scheduled
            return price
    return FALLBACK_PRICE_USD_PER_M


def cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
    now: Optional[Any] = None,
) -> float:
    in_price, out_price = model_price(model, now)
    input_tokens = max(0, input_tokens)
    cached = min(max(0, cached_tokens), input_tokens)
    hit_price = cache_hit_price(model, now)
    if hit_price is None:
        cached = 0  # không có giá lưu đệm riêng: tính đủ giá
    return (
        (input_tokens - cached) * in_price
        + cached * (hit_price or 0.0)
        + max(0, output_tokens) * out_price
    ) / 1_000_000


def cached_tokens_of(usage: Optional[Dict[str, Any]]) -> int:
    """Số token prompt được lưu đệm (DeepSeek prompt_cache_hit_tokens / LangChain cache_read)."""
    if not usage:
        return 0
    value = usage.get("cache_read_tokens")
    if value is None:
        value = (usage.get("input_token_details") or {}).get("cache_read")
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def usd_to_vnd(usd: float) -> float:
    return usd * USD_TO_VND


CREDIT_DECIMALS = 2  # credits lẻ tới 0,01


def cr(value: Any) -> float:
    """Chuẩn hoá số credits về 2 chữ số thập phân (tránh sai số dấu chấm động)."""
    try:
        return round(float(value or 0) + 0.0, CREDIT_DECIMALS)
    except (TypeError, ValueError):
        return 0.0


def to_credits(total_cost_vnd: float) -> float:
    """Quy đổi chi phí API thật (VND) sang credits lẻ, đúng theo token đã dùng.

    Không làm tròn lên theo lượt: câu ngắn trừ ít, câu dài / có ảnh trừ nhiều.
    Làm tròn lên ở mức 0,01 credit để không bao giờ thu thấp hơn giá vốn.
    """
    if total_cost_vnd <= 0:
        return 0.0
    raw = total_cost_vnd / CREDIT_UNIT_VND
    step = 10 ** CREDIT_DECIMALS
    return cr(math.ceil(round(raw * step, 6)) / step)


def estimate_tokens(text: Any) -> int:
    """Ước lượng thô ~4 ký tự / token khi model không báo usage."""
    if text is None:
        return 0
    if isinstance(text, list):
        return sum(estimate_tokens(part.get("text") if isinstance(part, dict) else part) for part in text)
    return max(0, math.ceil(len(str(text)) / 4))


def hold_credits_for(images: int = 0) -> float:
    if images > 0:
        return HOLD_IMAGE_BASE_CREDITS + HOLD_PER_IMAGE_CREDITS * images
    return HOLD_TEXT_CREDITS


# ---------------------------------------------------------------------------
# Bộ đếm token cho một request
# ---------------------------------------------------------------------------

@dataclass
class UsageCall:
    purpose: str
    model: str
    input_tokens: int
    output_tokens: int
    estimated: bool
    cost_usd: float
    cached_tokens: int = 0


@dataclass
class UsageMeter:
    endpoint: str = ""
    images: int = 0
    # Phí cố định (vd. chẩn đoán YOLO) thay cho tính theo token
    fixed_credits: Optional[float] = None
    calls: List[UsageCall] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(
        self,
        purpose: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        estimated: bool = False,
        cached_tokens: int = 0,
    ) -> None:
        call = UsageCall(
            purpose=purpose,
            model=_normalize_model(model) or "unknown",
            input_tokens=int(input_tokens or 0),
            output_tokens=int(output_tokens or 0),
            estimated=estimated,
            cost_usd=cost_usd(model, int(input_tokens or 0), int(output_tokens or 0), int(cached_tokens or 0)),
            cached_tokens=int(cached_tokens or 0),
        )
        with self._lock:
            self.calls.append(call)

    def add_from_usage(
        self,
        purpose: str,
        model: str,
        usage: Optional[Dict[str, Any]],
        fallback_input: Any = None,
        fallback_output: Any = None,
    ) -> None:
        """Ghi usage thật nếu có, nếu không thì ước lượng từ văn bản."""
        if usage and (usage.get("input_tokens") or usage.get("output_tokens")):
            self.add(
                purpose,
                usage.get("model") or model,
                usage.get("input_tokens", 0),
                usage.get("output_tokens", 0),
                cached_tokens=cached_tokens_of(usage),
            )
        else:
            self.add(
                purpose,
                model,
                estimate_tokens(fallback_input),
                estimate_tokens(fallback_output),
                estimated=True,
            )

    # ---- Tổng hợp ----
    @property
    def input_tokens(self) -> int:
        return sum(c.input_tokens for c in self.calls)

    @property
    def output_tokens(self) -> int:
        return sum(c.output_tokens for c in self.calls)

    @property
    def llm_called(self) -> bool:
        return any(c.purpose != "embedding" for c in self.calls)

    @property
    def estimated(self) -> bool:
        return any(c.estimated for c in self.calls)

    @property
    def total_cost_usd(self) -> float:
        return sum(c.cost_usd for c in self.calls)

    @property
    def total_cost_vnd(self) -> float:
        return usd_to_vnd(self.total_cost_usd) + IMAGE_SURCHARGE_VND * self.images

    @property
    def credits(self) -> float:
        if self.fixed_credits is not None:
            return cr(self.fixed_credits)
        # Request không gọi LLM nào (vd. lỗi trước khi gọi) thì không tính phí
        if not self.calls and self.images == 0:
            return 0
        return to_credits(self.total_cost_vnd)

    @property
    def main_model(self) -> str:
        for c in reversed(self.calls):
            if c.purpose == "answer":
                return c.model
        return self.calls[-1].model if self.calls else ""

    def to_ledger(self) -> Dict[str, Any]:
        return {
            "endpoint": self.endpoint,
            "model": self.main_model,
            "images": self.images,
            "inTokens": self.input_tokens,
            "outTokens": self.output_tokens,
            "costUsd": round(self.total_cost_usd, 8),
            "costVnd": round(self.total_cost_vnd, 2),
            "credits": self.credits,
            "estimated": self.estimated,
            "calls": [
                {
                    "purpose": c.purpose,
                    "model": c.model,
                    "in": c.input_tokens,
                    "out": c.output_tokens,
                    "cached": c.cached_tokens,
                    "estimated": c.estimated,
                }
                for c in self.calls
            ],
        }


def usage_from_message(message: Any) -> Optional[Dict[str, Any]]:
    """Đọc usage_metadata từ AIMessage / AIMessageChunk / SimpleNamespace."""
    usage = getattr(message, "usage_metadata", None)
    if not usage:
        return None
    if isinstance(usage, dict):
        return usage
    try:
        return dict(usage)
    except Exception:
        return None


def llm_model_name(llm: Any) -> str:
    return str(getattr(llm, "model", "") or getattr(llm, "model_name", "") or "unknown")
