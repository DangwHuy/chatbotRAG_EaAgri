"""Ví credits của người dùng trên Firestore – chỉ server được ghi.

Cấu trúc dữ liệu:
    users/{uid}/subscription/info        (NGUỒN GÓI – app, webhook SePay, admin ghi)
        membership_tier: FREE|EXPERT|PRO|ENTERPRISE, subscription_start_date, subscription_end_date
    wallets/{uid}                        (chỉ giữ credits)
        planId, planKey, planExpiresAt, planCredits, topupCredits,
        periodStart, periodEnd, holds: {requestId: {credits, ts}}, updatedAt
    wallets/{uid}/ledger/{requestId}
        ts, endpoint, model, images, inTokens, outTokens, costUsd, costVnd,
        credits (chi phí thật), charged, fromPlan, fromTopup, estimated, status, calls
    wallets/{uid}/grants/{paymentId}     (chống cộng trùng khi mua gói / nạp lẻ)
    config/pricing                       (ghi đè bảng giá, tùy chọn)

Luồng một request: reserve() giữ chỗ -> gọi LLM -> settle() trừ theo token thật
(hoặc refund() khi lỗi). Logic tính toán nằm trong các hàm thuần (apply_*) để test
được mà không cần Firestore.
"""

from __future__ import annotations

import calendar
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional, Tuple

import pricing
from pricing import cr

HOLD_TTL_SECONDS = 15 * 60  # khoản giữ chỗ bị bỏ quên (server sập) tự hết hạn


class InsufficientCredits(Exception):
    def __init__(self, available: float, required: float):
        super().__init__(f"Không đủ credits: còn {available}, cần tối thiểu {required}")
        self.available = available
        self.required = required


# ---------------------------------------------------------------------------
# Hàm thuần trên dict ví (dễ test)
# ---------------------------------------------------------------------------

def _now() -> datetime:
    return datetime.now(timezone.utc)


def _as_dt(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    return None


def add_months(dt: datetime, months: int = 1) -> datetime:
    month_index = dt.month - 1 + months
    year = dt.year + month_index // 12
    month = month_index % 12 + 1
    day = min(dt.day, calendar.monthrange(year, month)[1])
    return dt.replace(year=year, month=month, day=day)


def _plan(plan_id: Any) -> Dict[str, Any]:
    return pricing.PLANS.get(plan_id) or pricing.PLANS[pricing.DEFAULT_PLAN_ID]


def is_unlimited(wallet: Dict[str, Any]) -> bool:
    return bool(_plan(wallet.get("planId")).get("unlimited"))


def new_wallet(plan_id: str = pricing.DEFAULT_PLAN_ID, now: Optional[datetime] = None) -> Dict[str, Any]:
    now = now or _now()
    plan_id = plan_id if plan_id in pricing.PLANS else pricing.DEFAULT_PLAN_ID
    return {
        "planId": plan_id,
        "planKey": None,
        "planExpiresAt": None,
        "planCredits": cr(_plan(plan_id)["monthly_credits"]),
        "topupCredits": 0,
        "periodStart": now,
        "periodEnd": add_months(now),
        "holds": {},
    }


def plan_from_subscription(sub: Optional[Dict[str, Any]], now: Optional[datetime] = None) -> Tuple[str, str, Optional[datetime]]:
    """Đọc subscription/info -> (planId, planKey, ngày hết hạn).

    planKey đổi mỗi khi người dùng được duyệt/mua gói mới (subscription_start_date
    đổi), lúc đó credits gói được cấp lại đầy đủ.
    """
    now = now or _now()
    sub = sub or {}
    tier = str(sub.get("membership_tier") or "FREE").strip().upper()
    end = _as_dt(sub.get("subscription_end_date"))
    if tier not in {"FREE", "ENTERPRISE"} and end is not None and now >= end:
        tier = "FREE"  # gói trả phí đã hết hạn
    plan_id = pricing.TIER_TO_PLAN.get(tier, pricing.DEFAULT_PLAN_ID)
    start = _as_dt(sub.get("subscription_start_date"))
    start_key = start.isoformat() if (start and plan_id != pricing.DEFAULT_PLAN_ID) else ""
    return plan_id, f"{plan_id}|{start_key}", (end if plan_id != pricing.DEFAULT_PLAN_ID else None)


def apply_plan_sync(wallet: Dict[str, Any], sub: Optional[Dict[str, Any]], now: Optional[datetime] = None) -> bool:
    """Đồng bộ gói từ subscription/info. Đổi gói / mua lại -> cấp đủ credits kỳ mới."""
    now = now or _now()
    plan_id, plan_key, expires = plan_from_subscription(sub, now)
    if wallet.get("planKey") == plan_key and wallet.get("planId") == plan_id:
        return False
    wallet["planId"] = plan_id
    wallet["planKey"] = plan_key
    wallet["planExpiresAt"] = expires
    wallet["planCredits"] = cr(_plan(plan_id)["monthly_credits"])
    wallet["periodStart"] = now
    wallet["periodEnd"] = add_months(now)
    return True


def apply_renewal(wallet: Dict[str, Any], now: Optional[datetime] = None) -> bool:
    """Cấp lại credits gói khi sang kỳ tháng mới (không cộng dồn). True nếu có thay đổi."""
    now = now or _now()
    period_end = _as_dt(wallet.get("periodEnd"))
    if period_end is not None and now < period_end:
        return False
    start = period_end or now
    # Nhảy qua các kỳ đã bỏ lỡ nếu người dùng lâu không dùng
    while add_months(start) <= now:
        start = add_months(start)
    wallet["periodStart"] = start
    wallet["periodEnd"] = add_months(start)
    wallet["planCredits"] = cr(_plan(wallet.get("planId"))["monthly_credits"])
    return True


def expire_stale_holds(wallet: Dict[str, Any], now_ts: Optional[float] = None) -> bool:
    now_ts = now_ts if now_ts is not None else time.time()
    holds = dict(wallet.get("holds") or {})
    fresh = {k: v for k, v in holds.items() if now_ts - float(v.get("ts", 0)) < HOLD_TTL_SECONDS}
    wallet["holds"] = fresh
    return len(fresh) != len(holds)


def held_total(wallet: Dict[str, Any]) -> float:
    return cr(sum(cr(v.get("credits", 0)) for v in (wallet.get("holds") or {}).values()))


def balance(wallet: Dict[str, Any]) -> float:
    """Số credits còn dùng được (đã trừ các khoản đang giữ chỗ)."""
    if is_unlimited(wallet):
        return 999999
    return cr(cr(wallet.get("planCredits", 0)) + cr(wallet.get("topupCredits", 0)) - held_total(wallet))


def minimum_to_start(hold: float) -> float:
    # Câu hỏi chữ thường chỉ tốn 0,1–1 credit: còn ít nhất 0,1 là cho hỏi, phần thiếu
    # được bù bằng hạn mức âm MAX_OVERDRAFT_CREDITS (xoá khi sang kỳ mới).
    return cr(max(0.1, hold - pricing.MAX_OVERDRAFT_CREDITS))


def apply_reserve(wallet: Dict[str, Any], request_id: str, hold: float, now_ts: Optional[float] = None) -> float:
    """Giữ chỗ credits cho một request. Trả về số credits thực sự giữ."""
    if is_unlimited(wallet):
        return 0.0
    available = balance(wallet)
    required = minimum_to_start(hold)
    if available < required:
        raise InsufficientCredits(available, required)
    held = cr(max(0, min(hold, available)))
    holds = dict(wallet.get("holds") or {})
    holds[request_id] = {"credits": held, "ts": now_ts if now_ts is not None else time.time()}
    wallet["holds"] = holds
    return held


def apply_release(wallet: Dict[str, Any], request_id: str) -> None:
    holds = dict(wallet.get("holds") or {})
    holds.pop(request_id, None)
    wallet["holds"] = holds


def apply_settle(wallet: Dict[str, Any], request_id: str, actual: float) -> Dict[str, float]:
    """Bỏ khoản giữ chỗ rồi trừ chi phí thật: credits gói trước, nạp lẻ sau.

    Cho phép âm tối đa MAX_OVERDRAFT_CREDITS (trừ vào credits gói, sẽ được xoá khi
    sang kỳ mới); phần vượt quá thì server chịu và được ghi lại trong ledger.
    """
    apply_release(wallet, request_id)
    if is_unlimited(wallet):
        return {"charged": 0.0, "fromPlan": 0.0, "fromTopup": 0.0}
    actual = cr(actual)
    plan_credits = cr(wallet.get("planCredits", 0))
    topup_credits = cr(wallet.get("topupCredits", 0))
    others_held = held_total(wallet)

    chargeable = cr(max(0, min(actual, plan_credits + topup_credits - others_held + pricing.MAX_OVERDRAFT_CREDITS)))
    from_plan = cr(min(chargeable, max(0, plan_credits)))
    remaining = cr(chargeable - from_plan)
    from_topup = cr(min(remaining, max(0, topup_credits)))
    remaining = cr(remaining - from_topup)
    # Phần còn lại (overdraft) trừ vào credits gói -> có thể âm
    from_plan = cr(from_plan + remaining)

    wallet["planCredits"] = cr(plan_credits - from_plan)
    wallet["topupCredits"] = cr(topup_credits - from_topup)
    return {"charged": chargeable, "fromPlan": from_plan, "fromTopup": from_topup}


def apply_grant_topup(wallet: Dict[str, Any], credits: float) -> None:
    wallet["topupCredits"] = cr(cr(wallet.get("topupCredits", 0)) + cr(credits))


def public_wallet(wallet: Dict[str, Any]) -> Dict[str, Any]:
    plan_id = wallet.get("planId") or pricing.DEFAULT_PLAN_ID
    plan = pricing.PLANS.get(plan_id, {})

    def _iso(v):
        dt = _as_dt(v)
        return dt.isoformat() if dt else None

    return {
        "planId": plan_id,
        "unlimited": bool(plan.get("unlimited")),
        "planName": plan.get("name", plan_id),
        "monthlyCredits": int(plan.get("monthly_credits", 0)),
        "planCredits": cr(wallet.get("planCredits", 0)),
        "topupCredits": cr(wallet.get("topupCredits", 0)),
        "heldCredits": held_total(wallet),
        "balance": balance(wallet),
        "periodStart": _iso(wallet.get("periodStart")),
        "periodEnd": _iso(wallet.get("periodEnd")),
        "planExpiresAt": _iso(wallet.get("planExpiresAt")),
    }


# ---------------------------------------------------------------------------
# Lớp Firestore (transaction)
# ---------------------------------------------------------------------------

def _db():
    from farm_context import get_firestore_client

    db = get_firestore_client()
    if db is None:
        raise RuntimeError("Firestore chưa sẵn sàng, không thể tính credits")
    return db


def _firestore():
    from firebase_admin import firestore

    return firestore


_pricing_loaded_at = 0.0


def load_remote_pricing(force: bool = False) -> None:
    """Nạp ghi đè bảng giá từ config/pricing, cache 10 phút."""
    global _pricing_loaded_at
    if not force and time.time() - _pricing_loaded_at < 600:
        return
    _pricing_loaded_at = time.time()
    try:
        snap = _db().collection("config").document("pricing").get()
        if snap.exists:
            pricing.apply_overrides(snap.to_dict() or {})
    except Exception as exc:
        print(f"[billing] Không đọc được config/pricing: {exc}")


def _wallet_ref(uid: str):
    return _db().collection("wallets").document(uid)


def _load_wallet_in_txn(txn, ref) -> Tuple[Dict[str, Any], bool]:
    snap = ref.get(transaction=txn)
    sub_snap = _db().document(f"users/{ref.id}/subscription/info").get(transaction=txn)
    sub = (sub_snap.to_dict() or {}) if sub_snap.exists else {}
    if snap.exists:
        wallet = snap.to_dict() or {}
        is_new = False
    else:
        wallet = new_wallet()
        is_new = True
    apply_plan_sync(wallet, sub)
    apply_renewal(wallet)
    expire_stale_holds(wallet)
    return wallet, is_new


def _write_wallet(txn, ref, wallet: Dict[str, Any]) -> None:
    data = dict(wallet)
    data["updatedAt"] = _firestore().SERVER_TIMESTAMP
    txn.set(ref, data)


def reserve(uid: str, hold: float, endpoint: str, images: int = 0) -> Dict[str, Any]:
    """Giữ chỗ credits. Raise InsufficientCredits nếu không đủ."""
    load_remote_pricing()
    request_id = uuid.uuid4().hex
    ref = _wallet_ref(uid)
    ledger_ref = ref.collection("ledger").document(request_id)
    fs = _firestore()

    @fs.transactional
    def _txn(txn):
        wallet, _ = _load_wallet_in_txn(txn, ref)
        held = apply_reserve(wallet, request_id, hold)
        _write_wallet(txn, ref, wallet)
        txn.set(ledger_ref, {
            "ts": fs.SERVER_TIMESTAMP,
            "endpoint": endpoint,
            "images": images,
            "held": held,
            "status": "hold",
        })
        return held, balance(wallet)

    held, left = _txn(_db().transaction())
    return {"uid": uid, "request_id": request_id, "held": held, "balance": left}


def settle(reservation: Dict[str, Any], meter: "pricing.UsageMeter") -> Dict[str, Any]:
    """Quyết toán theo token thật. Trả về {credits_used, credits_left}."""
    uid = reservation["uid"]
    request_id = reservation["request_id"]
    actual = meter.credits
    ref = _wallet_ref(uid)
    ledger_ref = ref.collection("ledger").document(request_id)
    fs = _firestore()

    @fs.transactional
    def _txn(txn):
        wallet, _ = _load_wallet_in_txn(txn, ref)
        split = apply_settle(wallet, request_id, actual)
        _write_wallet(txn, ref, wallet)
        entry = meter.to_ledger()
        entry.update(split)
        entry.update({"status": "settled", "settledAt": fs.SERVER_TIMESTAMP, "planId": wallet.get("planId")})
        txn.set(ledger_ref, entry, merge=True)
        return split["charged"], balance(wallet)

    charged, left = _txn(_db().transaction())
    return {
        "credits_used": charged,
        "credits_left": left,
        "tokens_in": meter.input_tokens,
        "tokens_out": meter.output_tokens,
    }


def refund(reservation: Optional[Dict[str, Any]], reason: str = "") -> None:
    """Hoàn toàn bộ khoản giữ chỗ (lỗi trước khi LLM trả lời)."""
    if not reservation:
        return
    uid = reservation["uid"]
    request_id = reservation["request_id"]
    ref = _wallet_ref(uid)
    ledger_ref = ref.collection("ledger").document(request_id)
    fs = _firestore()

    @fs.transactional
    def _txn(txn):
        wallet, _ = _load_wallet_in_txn(txn, ref)
        apply_release(wallet, request_id)
        _write_wallet(txn, ref, wallet)
        txn.set(ledger_ref, {"status": "refunded", "reason": reason[:300], "credits": 0}, merge=True)

    try:
        _txn(_db().transaction())
    except Exception as exc:
        # Khoản giữ chỗ vẫn tự hết hạn sau HOLD_TTL_SECONDS
        print(f"[billing] Lỗi hoàn credits {request_id}: {exc}")


def finish(reservation: Optional[Dict[str, Any]], meter: "pricing.UsageMeter") -> Optional[Dict[str, Any]]:
    """Quyết toán nếu LLM đã tốn token, ngược lại hoàn tiền. Không bao giờ raise."""
    if not reservation:
        return None
    try:
        if meter.llm_called:
            return settle(reservation, meter)
        refund(reservation, "no_llm_call")
        return None
    except Exception as exc:
        print(f"[billing] Lỗi quyết toán {reservation.get('request_id')}: {exc}")
        return None


def get_wallet(uid: str, ledger_limit: int = 20) -> Dict[str, Any]:
    load_remote_pricing()
    ref = _wallet_ref(uid)
    fs = _firestore()

    @fs.transactional
    def _txn(txn):
        wallet, is_new = _load_wallet_in_txn(txn, ref)
        _write_wallet(txn, ref, wallet)  # lưu lần cấp lại / ví mới
        return wallet

    wallet = _txn(_db().transaction())
    result = public_wallet(wallet)

    items = []
    query = (
        ref.collection("ledger")
        .order_by("ts", direction=fs.Query.DESCENDING)
        .limit(ledger_limit)
    )
    for snap in query.stream():
        data = snap.to_dict() or {}
        ts = _as_dt(data.get("ts"))
        items.append({
            "id": snap.id,
            "ts": ts.isoformat() if ts else None,
            "endpoint": data.get("endpoint"),
            "model": data.get("model"),
            "images": data.get("images", 0),
            "credits": data.get("charged", data.get("credits", 0)),
            "status": data.get("status"),
        })
    result["recent"] = items
    result["plans"] = pricing.PLANS
    result["topupPacks"] = pricing.TOPUP_PACKS
    return result


def grant_topup(uid: str, payment_id: str, pack_id: str) -> Dict[str, Any]:
    """Cộng credits nạp lẻ sau khi thanh toán đã được xác minh. Idempotent theo payment_id.

    Gói tháng KHÔNG cấp ở đây: gói đi theo users/{uid}/subscription/info
    (webhook SePay / admin duyệt), ví tự đồng bộ ở lần dùng kế tiếp.
    """
    if pack_id not in pricing.TOPUP_PACKS:
        raise ValueError(f"Gói nạp không tồn tại: {pack_id}")
    ref = _wallet_ref(uid)
    grant_ref = ref.collection("grants").document(payment_id)
    fs = _firestore()
    pack = pricing.TOPUP_PACKS[pack_id]

    @fs.transactional
    def _txn(txn):
        already = grant_ref.get(transaction=txn).exists
        wallet, _ = _load_wallet_in_txn(txn, ref)
        if already:
            return wallet, False
        apply_grant_topup(wallet, int(pack["credits"]))
        _write_wallet(txn, ref, wallet)
        txn.set(grant_ref, {
            "ts": fs.SERVER_TIMESTAMP,
            "kind": "topup",
            "itemId": pack_id,
            "credits": int(pack["credits"]),
            "priceVnd": pack.get("price_vnd", 0),
            "source": "api",
        })
        return wallet, True

    wallet, applied = _txn(_db().transaction())
    result = public_wallet(wallet)
    result["applied"] = applied
    return result


def uid_from_auth(auth_info: Any) -> Optional[str]:
    """Lấy uid từ kết quả verify_security. None = request nội bộ / dev, không tính credits."""
    if isinstance(auth_info, dict):
        uid = auth_info.get("uid") or auth_info.get("user_id")
        if uid and auth_info.get("type") not in {"api_key", "disabled"}:
            return str(uid)
    return None
