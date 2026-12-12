"""Báo cáo chi phí API và lãi lỗ theo credits.

Chạy:  python billing_report.py --days 30
Đọc wallets/*/ledger (collection group "ledger") và upgrade_requests đã duyệt.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timedelta, timezone

import pricing
from billing import _as_dt, load_remote_pricing
from farm_context import get_firestore_client, mask_user_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Báo cáo credits / chi phí API Ea Agri")
    parser.add_argument("--days", type=int, default=30, help="Số ngày gần nhất (mặc định 30)")
    parser.add_argument("--top", type=int, default=10, help="Số người dùng tốn nhất cần liệt kê")
    args = parser.parse_args()

    db = get_firestore_client()
    if db is None:
        raise SystemExit("Không kết nối được Firestore")
    load_remote_pricing(force=True)
    since = datetime.now(timezone.utc) - timedelta(days=args.days)

    by_day = defaultdict(lambda: {"req": 0, "credits": 0, "cost": 0.0})
    by_endpoint = defaultdict(lambda: {"req": 0, "credits": 0, "cost": 0.0})
    by_plan = defaultdict(lambda: {"req": 0, "credits": 0, "cost": 0.0})
    by_user = defaultdict(lambda: {"credits": 0, "cost": 0.0})
    total = {"req": 0, "credits": 0, "cost": 0.0, "estimated": 0, "absorbed": 0}

    for snap in db.collection_group("ledger").where("ts", ">=", since).stream():
        d = snap.to_dict() or {}
        if d.get("status") != "settled":
            continue
        uid = snap.reference.parent.parent.id
        ts = _as_dt(d.get("ts"))
        day = ts.strftime("%Y-%m-%d") if ts else "?"
        charged = float(d.get("charged", d.get("credits", 0)) or 0)
        cost = float(d.get("costVnd", 0) or 0)
        for bucket in (by_day[day], by_endpoint[d.get("endpoint", "?")], by_plan[d.get("planId", "?")], total):
            bucket["req"] += 1
            bucket["credits"] += charged
            bucket["cost"] += cost
        by_user[uid]["credits"] += charged
        by_user[uid]["cost"] += cost
        total["estimated"] += 1 if d.get("estimated") else 0
        total["absorbed"] += max(0.0, float(d.get("credits", 0) or 0) - charged)

    # Doanh thu = yêu cầu nâng gói / nạp lẻ đã duyệt (SePay hoặc admin), giá theo bảng giá server
    plan_prices = {"EXPERT": pricing.PLANS["expert"]["price_vnd"], "PRO": pricing.PLANS["farm"]["price_vnd"]}
    revenue = 0.0
    for snap in db.collection("upgrade_requests").where("status", "==", "approved").stream():
        d = snap.to_dict() or {}
        approved_at = _as_dt(d.get("approvedAt") or d.get("createdAt"))
        if not approved_at or approved_at < since:
            continue
        tier = str(d.get("requestedTier") or "")
        pack = pricing.TOPUP_PACKS.get(tier)
        revenue += float(pack["price_vnd"] if pack else plan_prices.get(tier, d.get("amount") or 0))

    def _row(name, b):
        avg = b["credits"] / b["req"] if b["req"] else 0
        return f"{name:<32} {b['req']:>7} {b['credits']:>9.2f} {b['cost']:>12,.0f}đ {avg:>8.2f}"

    header = f"{'':<32} {'Lượt':>7} {'Credits':>9} {'Chi phí API':>13} {'TB/lượt':>8}"
    print(f"\n=== Báo cáo {args.days} ngày (1 credit = {pricing.CREDIT_UNIT_VND:.0f}đ giá vốn) ===")
    for title, data in (("Theo ngày", by_day), ("Theo endpoint", by_endpoint), ("Theo gói", by_plan)):
        print(f"\n-- {title} --\n{header}")
        for key in sorted(data):
            print(_row(str(key), data[key]))

    print(f"\n-- Tổng --\n{header}\n{_row('Tất cả', total)}")
    print(f"Lượt dùng token ước lượng (model không báo usage): {total['estimated']}")
    print(f"Credits server chịu do vượt hạn mức âm: {total['absorbed']:.2f}")
    print(f"Doanh thu (gói + nạp lẻ đã duyệt): {revenue:,.0f}đ")
    if revenue:
        print(f"Chi phí API / doanh thu: {total['cost'] / revenue:.1%}  (mục tiêu ≤ 30%)")

    print(f"\n-- Top {args.top} người dùng tốn nhất --")
    for uid, b in sorted(by_user.items(), key=lambda kv: kv[1]["cost"], reverse=True)[: args.top]:
        print(f"{mask_user_id(uid):<24} {b['credits']:>9.2f} credits {b['cost']:>10,.0f}đ")


if __name__ == "__main__":
    main()
