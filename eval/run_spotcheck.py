import csv
from src.explain_service import explain_with_guidance

SNIPPETS = [
    # --- 10 drip_pricing ---
    ("drip_pricing", "Tickets from £19.99 (plus £4.50 booking fee added at checkout)"),
    ("drip_pricing", "Subtotal £40.00. Mandatory £6.99 handling fee will be applied on the next step."),
    ("drip_pricing", "Hotel room £85/night. Resort fee of £18 per night payable at the property."),
    ("drip_pricing", "Concert seat £55. Service charge and facility fee calculated at payment."),
    ("drip_pricing", "Flight £29 one way — excludes £14 airport processing charge."),
    ("drip_pricing", "Base price £120. Compulsory delivery and packaging surcharge of £9.95 added at final step."),
    ("drip_pricing", "Weekend car hire £35/day. Mandatory insurance excess waiver £12/day added at checkout."),
    ("drip_pricing", "Event pass £25. Admin fee of £3.20 applies to all online orders."),
    ("drip_pricing", "Broadband £24/month. One-off activation and router setup fee of £35 billed separately."),
    ("drip_pricing", "Meal deal £15.99. Small order and service fee shown before you pay."),

    # --- 10 default_optin ---
    ("default_optin", "[x] Add travel insurance for £4.99"),
    ("default_optin", "[x] Yes, upgrade to priority boarding for £12.00"),
    ("default_optin", "[x] Include extended 2-year warranty (£19.99)"),
    ("default_optin", "[x] Sign me up for marketing emails and partner offers"),
    ("default_optin", "[x] Carbon offset your delivery for £1.50"),
    ("default_optin", "[x] Add SMS order tracking alerts for £0.99"),
    ("default_optin", "[x] Donate £2.00 to charity with this purchase"),
    ("default_optin", "[x] Auto-renew my subscription every month after the free trial"),
    ("default_optin", "[x] Include gift wrapping and message card (£3.50)"),
    ("default_optin", "[x] Add cancellation protection to your booking for £6.00"),

    # --- 10 false_urgency ---
    ("false_urgency", "Hurry! Only 1 room left at this price!"),
    ("false_urgency", "Offer expires in 04:59 — complete your order now!"),
    ("false_urgency", "14 other people are viewing this item right now!"),
    ("false_urgency", "Flash sale ends in 10 minutes! Don't miss out!"),
    ("false_urgency", "Almost gone! 2 tickets remaining in this section!"),
    ("false_urgency", "High demand — booked 9 times in the last hour!"),
    ("false_urgency", "Last chance to claim your 20% discount before the timer runs out!"),
    ("false_urgency", "Selling fast! Stock is running very low!"),
    ("false_urgency", "Your basket is reserved for 09:42 before items are released!"),
    ("false_urgency", "Today only — price goes back up at midnight!"),
]

out_path = "eval/explain_spotcheck.csv"
with open(out_path, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["id", "label", "text", "status", "cited_sources", "explanation", "manual_verdict"])
    for i, (label, text) in enumerate(SNIPPETS, 1):
        res = explain_with_guidance(text, label)
        sources = " | ".join(res.get("cited_sources", []))
        explanation = res.get("explanation", "").replace("\n", " ")
        w.writerow([i, label, text, res.get("status", ""), sources, explanation, ""])
        print(f"{i}/30 [{label}] -> {res.get('status', '')} ({sources or 'no sources'})")

print(f"\nDone! Saved results to {out_path}")
