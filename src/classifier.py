"""Rule-based baseline classifier for DarkPatternGuard checkout snippets (rules_v1, rules_v2)."""
import re

RULES_VERSION = "rules_v2"  # default version


def _compile(*patterns):
    return [re.compile(p, re.IGNORECASE) for p in patterns]


# ---- rules_v1: frozen. Do not edit; v2 is built on top of it. ----
RULES_V1 = {
    # A named fee only counts when a price is attached ("Booking fee: £3.50").
    "drip_pricing": _compile(
        r"\b(?:booking|service|admin(?:istration)?|handling|processing|convenience|transaction)\s+fees?\b.*£\s?\d",
        r"\b(?:mandatory|compulsory)\s+(?:fee|charge)s?\b.*£\s?\d",
        r"\badditional\s+charges?\b.*£\s?\d",
    ),
    # A pre-ticked box only counts when it looks like a paid or marketing extra.
    "default_optin": _compile(
        r"^\[x\]\s+.*(?:£\s?\d|\badd\b|\bprotection\b|\binsurance\b|\bcover\b|\bsubscri\w+"
        r"|\bnewsletter\b|\bmarketing\b|\boffers\b|\bpromotions?\b|\bdonat\w+)",
    ),
    # A bare clock time is NOT enough: events have start times too.
    "false_urgency": _compile(
        r"\boffer\s+ends\s+in\b",
        r"\bexpires\s+in\b",
        r"\blimited\s+time\b",
        r"\bhurry\b",
        r"\bact\s+now\b",
        r"\bonly\s+\d+\s+(?:\w+\s+){0,3}left\b",
        r"\b(?:ends|expires|left|remaining|reserved|held|hold)\b\D{0,30}\b\d{1,2}:\d{2}\b",
        r"\b\d{1,2}:\d{2}\b\D{0,20}\b(?:left|remaining|to\s+go)\b",
    ),
}

# ---- rules_v2: v1 plus wider vocabulary for the same ideas ----
# Same idea, more words: fee -> fee/charge/surcharge, and more kinds of fee.
RULES_V2 = {
    "drip_pricing": RULES_V1["drip_pricing"] + _compile(
        r"\b(?:booking|service|admin(?:istration)?|handling|processing|convenience|transaction"
        r"|payment\s+protection|card\s+processing)\s+(?:fees?|charges?|surcharges?)\b.*£\s?\d",
        r"\bsurcharges?\b.*£\s?\d",
    ),
    "default_optin": RULES_V1["default_optin"],
    "false_urgency": RULES_V1["false_urgency"] + _compile(
        r"\bselling\s+fast\b",
        r"\bfinal\s+(?:hours?|days?|chance)\b",
        r"\blast\s+chance\b",
        r"\b(?:sale|offer|deal)\s+ends\s+(?:midnight|today|tonight|soon)\b",
    ),
}

RULES_BY_VERSION = {"rules_v1": RULES_V1, "rules_v2": RULES_V2}

# Lines like "No booking fee" describe the absence of a fee, so they are skipped.
NO_FEE = re.compile(r"\b(?:no|zero|without)\b[^.]{0,20}\bfees?\b|\bfee[- ]free\b", re.IGNORECASE)


def classify_snippet(snippet: str, version: str = RULES_VERSION) -> list[dict]:
    """
    Scan changed checkout text and return one flag per risk label found.
    Each flag has: label, confidence (None for rules), evidence, reason, model_used.
    """
    if version not in RULES_BY_VERSION:
        raise ValueError(f"Unknown rules version {version!r}. Choose from {sorted(RULES_BY_VERSION)}.")
    if not snippet or not snippet.strip():
        return []

    rules = RULES_BY_VERSION[version]
    lines = [line.strip() for line in snippet.splitlines() if line.strip()]
    flags = []

    for label, patterns in rules.items():
        evidence, matched = [], []
        for line in lines:
            if label == "drip_pricing" and NO_FEE.search(line):
                continue
            for pattern in patterns:
                if pattern.search(line):
                    if line not in evidence:
                        evidence.append(line)
                    if pattern.pattern not in matched:
                        matched.append(pattern.pattern)

        if evidence:
            flags.append(
                {
                    "label": label,
                    "confidence": None,  # rules give no probability, so we don't invent one
                    "evidence": "\n".join(evidence),
                    "reason": f"Matched {len(evidence)} line(s) by rule: {matched[0]}",
                    "model_used": version,
                }
            )
    return flags


if __name__ == "__main__":
    sample = "Pay £43.50\nBooking fee: £3.50\nTotal: £43.50"
    for flag in classify_snippet(sample):
        print(flag["label"], "->", flag["evidence"])