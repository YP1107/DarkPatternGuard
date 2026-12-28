import csv
import html
import re
import sys
import time
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classifier import classify_snippet

URLS_FILE = ROOT / "eval" / "real_pages.txt"
OUT_CSV = ROOT / "eval" / "real_pages_results.csv"
DELAY_SECONDS = 5

SCRIPT_STYLE_RE = re.compile(r"<(script|style|noscript)[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")


def fetch_page(url: str) -> tuple[str, str]:
    req = Request(url, headers={"User-Agent": "DarkPatternGuard-Research/1.0"})
    try:
        with urlopen(req, timeout=15) as resp:
            raw = resp.read().decode("utf-8", errors="ignore")
            return "ok", raw
    except HTTPError as e:
        return f"blocked_http_{e.code}", ""
    except URLError as e:
        return f"error_{type(e.reason).__name__}", ""
    except Exception as e:
        return f"error_{type(e).__name__}", ""


def html_to_snippets(raw_html: str) -> list[str]:
    cleaned = SCRIPT_STYLE_RE.sub(" ", raw_html)
    # Split on block-like boundaries before stripping tags
    cleaned = re.sub(r"</?(p|div|li|tr|td|th|br|h[1-6]|span|button|label)[^>]*>", "\n", cleaned, flags=re.IGNORECASE)
    text = html.unescape(TAG_RE.sub(" ", cleaned))
    snippets = []
    for line in text.splitlines():
        line = WS_RE.sub(" ", line).strip()
        if 15 <= len(line) <= 300:
            snippets.append(line)
    return snippets


def main() -> None:
    urls = [
        line.strip()
        for line in URLS_FILE.read_text(encoding="utf-8-sig").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "id", "url", "fetch_status", "bytes", "snippets_checked",
            "drip_pricing", "default_optin", "false_urgency",
            "sample_flag"
        ])

        for i, url in enumerate(urls, 1):
            status, raw_html = fetch_page(url)
            counts = Counter()
            sample = ""
            n_snippets = 0

            if status == "ok" and raw_html:
                snippets = html_to_snippets(raw_html)
                n_snippets = len(snippets)
                for s in snippets:
                    for flag in classify_snippet(s):
                        label = flag.get("label", "")
                        if label:
                            counts[label] += 1
                            if not sample:
                                sample = f"[{label}] {s[:120]}"

            writer.writerow([
                i, url, status, len(raw_html), n_snippets,
                counts["drip_pricing"], counts["default_optin"], counts["false_urgency"],
                sample
            ])
            print(
                f"{i}/{len(urls)} [{status}] "
                f"drip={counts['drip_pricing']} optin={counts['default_optin']} urg={counts['false_urgency']} "
                f"{url}"
            )
            if i < len(urls):
                time.sleep(DELAY_SECONDS)

    print(f"\nDone! Saved classified results to {OUT_CSV}")


if __name__ == "__main__":
    main()


