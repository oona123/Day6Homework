"""
Procurement Agent — Tasks 1–4 + Bonus
=======================================

Changes vs demo8.1:
  Task 1 — fetch_pricing uses an LLM-bound tool (get_unit_price) to look up
            prices per vendor, and extracts quantity from the request string.
  Task 2 — Conditional interrupt: only triggers if best_quote total > €10,000.
  Task 3 — Rejection routing: if manager rejects, skip PO and go straight to
            notify_employee with a clean rejection state.
  Task 4 — Live prices from https://dummyjson.com/products/category/laptops
            (or smartphones for the bonus).  Falls back to a hardcoded default
            if the API returns nothing usable.
  Bonus  — "Onboard N engineers — each needs a laptop and a smartphone."
            Parallel pricing lookups for both categories via LangGraph Send API.
            Totals are merged before the approval threshold check.

Run modes
---------
  python demo8_procurement_agent.py                   # first run  — suspends at approval
  python demo8_procurement_agent.py --resume          # second run — manager approves
  python demo8_procurement_agent.py --resume --reject # second run — manager rejects
"""

import sys
import os
import re
import sqlite3
import time
import json
import urllib.request
from typing import Annotated, TypedDict, Literal, Optional

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import interrupt, Command, Send
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

# ─── Helpers ──────────────────────────────────────────────────────────────────

APPROVAL_THRESHOLD = 10_000  # €


def _fetch_category(category: str) -> list[dict]:
    """
    Task 4: Fetch products from dummyjson for *category*.
    Returns a list of product dicts, or [] on any error.
    """
    url = f"https://dummyjson.com/products/category/{category}?limit=20"
    try:
        with urllib.request.urlopen(url, timeout=8) as resp:
            data = json.loads(resp.read().decode())
            return data.get("products", [])
    except Exception as exc:
        print(f"   [WARNING] Could not reach dummyjson ({exc}). Using fallback prices.")
        return []


def _best_product(products: list[dict]) -> Optional[dict]:
    """
    Task 4: From a product list pick the cheapest one that has stock
    and can be delivered in ≤2 weeks (availabilityStatus != 'Out of Stock').
    Returns None if nothing qualifies.
    """
    available = [
        p for p in products
        if p.get("availabilityStatus", "").lower() != "out of stock"
    ]
    if not available:
        return None
    return min(available, key=lambda p: p.get("price", float("inf")))


# ─── State ────────────────────────────────────────────────────────────────────

class ProcurementState(TypedDict):
    request: str
    # Quantity parsed from the request
    quantity: int
    # Whether this is a multi-category (bonus) order
    categories: list[str]          # e.g. ["laptops"] or ["laptops", "smartphones"]
    vendors: list[dict]
    quotes: list[dict]
    best_quote: dict               # for single-category; merged for bonus
    # Bonus: per-category best quotes that get merged
    category_quotes: dict          # {"laptops": {...}, "smartphones": {...}}
    approval_status: str
    rejection_reason: str          # Task 3: explicit rejection message
    po_number: str
    notification: str


# ─── LLM + Tool (Task 1 & 4) ─────────────────────────────────────────────────

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")

# Fallback unit prices used when dummyjson returns nothing (Task 4 requirement)
_FALLBACK_PRICES = {
    "Dell":   1248.0,
    "Lenovo": 1135.0,
    "HP":     1259.0,
}

@tool
def get_unit_price(vendor: str, category: str = "laptops") -> dict:
    """
    Task 1 + 4: Return the unit price (EUR) and product name for *vendor*
    and *category* by querying dummyjson.  Falls back to hardcoded prices
    when the API is unavailable.

    Returns a dict: {"vendor": str, "unit_price": float, "product_name": str}
    """
    products = _fetch_category(category)
    best = _best_product(products)

    if best:
        unit_price = round(best["price"], 2)
        product_name = best["title"]
    else:
        # Fallback (Task 4 requirement)
        unit_price = _FALLBACK_PRICES.get(vendor, 999.0)
        product_name = f"{vendor} (fallback)"

    return {"vendor": vendor, "unit_price": unit_price, "product_name": product_name}


llm_with_tools = llm.bind_tools([get_unit_price])


# ─── Utility: parse quantity and categories from request string ───────────────

def _parse_quantity(request: str) -> int:
    """Extract the first integer from the request string."""
    m = re.search(r"\b(\d+)\b", request)
    return int(m.group(1)) if m else 1


def _parse_categories(request: str) -> list[str]:
    """
    Bonus: detect which product categories are needed.
    Returns e.g. ["laptops"] or ["laptops", "smartphones"].
    """
    cats = []
    req_lower = request.lower()
    if "laptop" in req_lower:
        cats.append("laptops")
    if "smartphone" in req_lower or "phone" in req_lower:
        cats.append("smartphones")
    if not cats:
        cats = ["laptops"]   # sensible default
    return cats


# ─── Node functions ──────────────────────────────────────────────────────────

def lookup_vendors(state: ProcurementState) -> dict:
    """Step 1: Parse the request, determine quantity and categories."""
    print("\n[Step 1] Parsing request and looking up approved vendors...")
    time.sleep(0.5)

    quantity = _parse_quantity(state["request"])
    categories = _parse_categories(state["request"])

    vendors = [
        {"name": "Dell",   "id": "V-001", "category": "laptops",     "rating": 4.5},
        {"name": "Lenovo", "id": "V-002", "category": "laptops",     "rating": 4.3},
        {"name": "HP",     "id": "V-003", "category": "laptops",     "rating": 4.1},
        {"name": "Samsung","id": "V-004", "category": "smartphones",  "rating": 4.4},
        {"name": "Apple",  "id": "V-005", "category": "smartphones",  "rating": 4.6},
        {"name": "Sony",   "id": "V-006", "category": "smartphones",  "rating": 4.2},
    ]

    print(f"   Quantity parsed from request: {quantity}")
    print(f"   Categories needed: {categories}")
    for v in vendors:
        if v["category"] in categories:
            print(f"   Found vendor: {v['name']} (rating {v['rating']})")

    return {"quantity": quantity, "categories": categories, "vendors": vendors}


# ── Bonus: parallel fan-out ──────────────────────────────────────────────────

def route_to_pricing(state: ProcurementState):
    """
    Bonus: fan out one fetch_pricing_for_category node per category using Send.
    For single-category orders this emits one Send; for multi-category, two.
    """
    return [
        Send("fetch_pricing_for_category", {**state, "_current_category": cat})
        for cat in state["categories"]
    ]


def fetch_pricing_for_category(state: dict) -> dict:
    """
    Task 1 + 4 + Bonus: One invocation per category.
    Uses the LLM with get_unit_price tool to price each vendor in this category.
    """
    category = state["_current_category"]
    quantity = state["quantity"]
    vendors_in_cat = [
        v["name"] for v in state["vendors"] if v["category"] == category
    ]

    print(f"\n[Step 2] Fetching prices for '{category}' (qty {quantity})...")

    quotes = []
    for vendor in vendors_in_cat:
        prompt = (
            f"Use the get_unit_price tool to get the unit price for vendor '{vendor}' "
            f"in category '{category}'. Return only the tool call."
        )
        response = llm_with_tools.invoke(prompt)

        # Execute the tool call(s) the LLM made
        unit_price = None
        product_name = vendor
        if hasattr(response, "tool_calls") and response.tool_calls:
            for tc in response.tool_calls:
                if tc["name"] == "get_unit_price":
                    result = get_unit_price.invoke(tc["args"])
                    unit_price = result["unit_price"]
                    product_name = result["product_name"]
                    break

        if unit_price is None:
            # LLM didn't call the tool — invoke directly as fallback
            result = get_unit_price.invoke({"vendor": vendor, "category": category})
            unit_price = result["unit_price"]
            product_name = result["product_name"]

        total = round(unit_price * quantity, 2)
        quotes.append({
            "vendor": vendor,
            "category": category,
            "product_name": product_name,
            "unit_price": unit_price,
            "total": total,
            "delivery_days": 5,   # dummyjson doesn't expose delivery time
        })
        print(f"   {vendor}: €{unit_price}/unit × {quantity} = €{total:,.2f} ({product_name})")

    # Pick the best quote for this category
    best = min(quotes, key=lambda q: q["total"])
    print(f"   Best for '{category}': {best['vendor']} @ €{best['total']:,.2f}")

    # Store in category_quotes (will be merged in merge_category_quotes)
    return {
        "quotes": state.get("quotes", []) + quotes,
        "category_quotes": {
            **(state.get("category_quotes") or {}),
            category: best,
        },
    }


def merge_category_quotes(state: ProcurementState) -> dict:
    """
    Bonus: After parallel fan-out, combine per-category best quotes into
    a single best_quote dict (summing totals for the approval threshold check).
    """
    cq = state.get("category_quotes") or {}

    if len(cq) == 1:
        # Single category — just unwrap
        best_quote = list(cq.values())[0]
    else:
        # Multi-category — build a merged summary
        total = sum(q["total"] for q in cq.values())
        items = "; ".join(
            f"{q['vendor']} {q['product_name']} (×{state['quantity']}, €{q['total']:,.2f})"
            for q in cq.values()
        )
        best_quote = {
            "vendor": "Multiple vendors",
            "product_name": items,
            "total": round(total, 2),
            "delivery_days": max(q.get("delivery_days", 5) for q in cq.values()),
            "category_breakdown": cq,
        }
        print(f"\n[Step 2b] Merged order total: €{total:,.2f}")

    return {"best_quote": best_quote}


# ── Task 2: conditional routing after compare_quotes ─────────────────────────

def compare_quotes(state: ProcurementState) -> dict:
    """Step 3: Already have best_quote from merge; just display the winner."""
    best = state["best_quote"]
    print(f"\n[Step 3] Best quote selected:")
    print(f"   Vendor: {best['vendor']}")
    print(f"   Total:  €{best['total']:,.2f}")
    if best["total"] > APPROVAL_THRESHOLD:
        print(f"   ⚠️  Exceeds €{APPROVAL_THRESHOLD:,} — manager approval required.")
    else:
        print(f"   ✅ Under €{APPROVAL_THRESHOLD:,} threshold — no approval needed.")
    return {}


def route_after_compare(state: ProcurementState) -> Literal["request_approval", "submit_purchase_order"]:
    """
    Task 2: Route to approval only when the total exceeds the threshold.
    """
    if state["best_quote"]["total"] > APPROVAL_THRESHOLD:
        return "request_approval"
    return "submit_purchase_order"


# ── Task 3: request_approval + routing ───────────────────────────────────────

def request_approval(state: ProcurementState) -> dict:
    """Step 4: Interrupt and wait for manager decision."""
    best = state["best_quote"]
    print("\n[Step 4] Order exceeds €10,000 — manager approval required!")
    amount_str = f"€{best['total']:,.2f}"
    delivery_str = f"{best['delivery_days']} business days"
    product_str = best.get("product_name", "")[:40]
    print(f"   ┌─────────────────────────────────────────────┐")
    print(f"   │  APPROVAL NEEDED                            │")
    print(f"   │  Vendor:   {best['vendor']:<33}│")
    print(f"   │  Items:    {product_str:<33}│")
    print(f"   │  Amount:   {amount_str:<33}│")
    print(f"   │  Qty:      {state['quantity']:<33}│")
    print(f"   │  Delivery: {delivery_str:<33}│")
    print(f"   └─────────────────────────────────────────────┘")

    decision = interrupt({
        "message": f"Approve purchase from {best['vendor']} for {amount_str}?",
        "vendor": best["vendor"],
        "amount": best["total"],
    })

    print(f"\n[Step 4] Manager responded: {decision}")
    return {"approval_status": decision}


def route_after_approval(state: ProcurementState) -> Literal["submit_purchase_order", "notify_employee"]:
    """
    Task 3: If the manager rejected, skip PO creation and go straight to
    notify_employee so it can send a rejection message.
    """
    status = state.get("approval_status", "").lower()
    if "reject" in status:
        # Capture rejection reason for the notification node
        return "notify_employee"
    return "submit_purchase_order"


# ── Remaining nodes ───────────────────────────────────────────────────────────

def submit_purchase_order(state: ProcurementState) -> dict:
    """Step 5: Submit the PO to the ERP system."""
    print("\n[Step 5] Submitting purchase order to ERP system...")
    time.sleep(1)
    po_number = "PO-2026-00342"
    print(f"   Purchase order created: {po_number}")
    print(f"   Vendor: {state['best_quote']['vendor']}")
    print(f"   Amount: €{state['best_quote']['total']:,.2f}")
    return {"po_number": po_number, "rejection_reason": ""}


def notify_employee(state: ProcurementState) -> dict:
    """Step 6: Draft a notification via LLM — handles both approval and rejection."""
    print("\n[Step 6] Notifying employee...")
    best = state["best_quote"]

    approval_status = state.get("approval_status", "")
    po = state.get("po_number", "")
    rejection_reason = state.get("rejection_reason", "") or approval_status

    if "reject" in approval_status.lower() or not po or po == "REJECTED":
        prompt = (
            "Write a brief, professional notification (2–3 sentences) to an employee "
            "that their purchase request was rejected by the manager. "
            f"Rejection reason: '{rejection_reason}'. Be empathetic but concise."
        )
    else:
        prompt = (
            "Write a brief, professional notification (2–3 sentences) to an employee "
            "that their purchase request has been approved and processed. "
            f"Details: {state['quantity']} item(s) from {best['vendor']}, "
            f"product: {best.get('product_name','')}, "
            f"total €{best['total']:,.2f}, PO number {po}, "
            f"delivery in {best.get('delivery_days', 5)} business days."
        )

    response = llm.invoke(prompt)
    notification = response.content
    print(f"   Employee notification:\n   \"{notification}\"")
    return {"notification": notification}


# ─── Build the graph ──────────────────────────────────────────────────────────

builder = StateGraph(ProcurementState)

# Nodes
builder.add_node("lookup_vendors",            lookup_vendors)
builder.add_node("fetch_pricing_for_category", fetch_pricing_for_category)
builder.add_node("merge_category_quotes",     merge_category_quotes)
builder.add_node("compare_quotes",            compare_quotes)
builder.add_node("request_approval",          request_approval)
builder.add_node("submit_purchase_order",     submit_purchase_order)
builder.add_node("notify_employee",           notify_employee)

# Edges
builder.add_edge(START, "lookup_vendors")

# Bonus: fan-out from lookup_vendors → one fetch_pricing_for_category per category
builder.add_conditional_edges("lookup_vendors", route_to_pricing, ["fetch_pricing_for_category"])

# After all fan-out branches finish, merge results
builder.add_edge("fetch_pricing_for_category", "merge_category_quotes")
builder.add_edge("merge_category_quotes", "compare_quotes")

# Task 2: conditional interrupt
builder.add_conditional_edges(
    "compare_quotes",
    route_after_compare,
    {"request_approval": "request_approval", "submit_purchase_order": "submit_purchase_order"},
)

# Task 3: conditional rejection routing
builder.add_conditional_edges(
    "request_approval",
    route_after_approval,
    {"submit_purchase_order": "submit_purchase_order", "notify_employee": "notify_employee"},
)

builder.add_edge("submit_purchase_order", "notify_employee")
builder.add_edge("notify_employee", END)


# ─── Checkpointer ────────────────────────────────────────────────────────────

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "procurement_checkpoints.db")
THREAD_ID = "procurement-thread-1"
config = {"configurable": {"thread_id": THREAD_ID}}


# ─── Main ────────────────────────────────────────────────────────────────────

def run_first_invocation(graph, request: str):
    print("=" * 60)
    print("  FIRST INVOCATION — Employee submits purchase request")
    print("=" * 60)
    print(f"\nEmployee request: \"{request}\"")

    result = graph.invoke({"request": request}, config)

    # Check if we suspended or completed without approval
    state = graph.get_state(config)
    if state and state.next:
        print("\n" + "=" * 60)
        print("AGENT SUSPENDED — waiting for manager approval")
        print("=" * 60)
        print(f"\n  Checkpoint DB: {DB_PATH}")
        print(f"  Thread ID:     {THREAD_ID}")
        print("\n  To approve:  python demo8_procurement_agent.py --resume")
        print("  To reject:   python demo8_procurement_agent.py --resume --reject\n")
    else:
        print("\n" + "=" * 60)
        print("PROCUREMENT COMPLETE (no approval needed — under threshold)")
        print("=" * 60)
        print(f"\n  PO Number: {result.get('po_number', 'N/A')}")
        print(f"  Vendor:    {result.get('best_quote', {}).get('vendor', 'N/A')}")
        print(f"  Total:     €{result.get('best_quote', {}).get('total', 0):,.2f}\n")


def run_second_invocation(graph, reject: bool):
    print("=" * 60)
    print("  SECOND INVOCATION — Manager responds")
    print("=" * 60)

    saved_state = graph.get_state(config)
    if not saved_state or not saved_state.values:
        print("\nNo saved state found! Run without --resume first.")
        return

    print("\nLoading state from checkpoint...")
    sv = saved_state.values
    print(f"  ✓ Request:    {sv.get('request', 'N/A')}")
    print(f"  ✓ Quantity:   {sv.get('quantity', 'N/A')}")
    print(f"  ✓ Vendors:    {len(sv.get('vendors', []))}")
    best = sv.get("best_quote", {})
    print(f"  ✓ Best quote: {best.get('vendor', 'N/A')} @ €{best.get('total', 0):,.2f}")
    print(f"\n  Steps 1–3 are NOT re-executed.\n")

    if reject:
        decision = "Rejected — over budget."
        print("Manager clicks [REJECT] ...")
    else:
        decision = "Approved — go ahead with the purchase."
        print("Manager clicks [APPROVE] ...")
    time.sleep(1)

    result = graph.invoke(Command(resume=decision), config)

    print("\n" + "=" * 60)
    print("PROCUREMENT COMPLETE")
    print("=" * 60)
    po = result.get("po_number", "N/A")
    print(f"\n  PO Number:  {po}")
    print(f"  Vendor:     {result.get('best_quote', {}).get('vendor', 'N/A')}")
    print(f"  Total:      €{result.get('best_quote', {}).get('total', 0):,.2f}")
    print(f"  Approval:   {result.get('approval_status', 'N/A')}\n")


if __name__ == "__main__":
    resume_mode = "--resume" in sys.argv
    reject_mode = "--reject" in sys.argv

    # Pick the demo request — edit this line to test bonus / single-category
    # Single-category (Tasks 1–4):
    request = "Order 30 laptops for the sales team"
    # Bonus (uncomment to test):
    # request = "Onboard 10 new engineers — each needs a laptop and a smartphone"

    if not resume_mode and os.path.exists(DB_PATH):
        os.remove(DB_PATH)
        print("(Cleaned up old checkpoint DB)")

    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    graph = builder.compile(checkpointer=checkpointer)

    try:
        if resume_mode:
            run_second_invocation(graph, reject=reject_mode)
        else:
            run_first_invocation(graph, request)
    finally:
        conn.close()
