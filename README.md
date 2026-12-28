# DarkPatternGuard

Monitors online checkout pages for possible consumer-law risks (`drip_pricing`, `default_optin`, `false_urgency`) of the kind the CMA can now enforce directly under the UK Digital Markets, Competition and Consumers (DMCC) Act. It detects risky *changes* between page versions and saves a flag with the evidence.

> **Status: active development (portfolio build).** Not legal advice. It flags *possible risk* in page text only; it cannot say whether a business has broken the law.

## What works today

| Part | File | What it does |
|---|---|---|
| Fetcher | `src/fetcher.py` | Fetches local mock shops by default. With `ALLOW_EXTERNAL_SITES=true` it also fetches public pages: it blocks private and internal addresses at connection time, obeys `robots.txt`, spaces out requests, follows at most 5 checked redirects, and caps size (2 MB) and time. It reads plain HTML only |
| Watcher | `src/watcher.py` | Cleans HTML, keeps tick-box state as `[x]` / `[ ]`, hashes the text and diffs snapshots to find newly added lines |
| Classifier | `src/classifier.py` | Rule-based detectors: `rules_v1` (baseline) and `rules_v2` (wider fee and urgency wording, with false-alarm guards) |
| ML baseline | `src/ml_baseline.py` | Character n-gram TF-IDF + logistic regression |
| Pipeline | `src/pipeline.py` | Saves a snapshot, classifies the new text and saves flags to MySQL in one transaction, so a failure never leaves a change recorded without its flags |
| Dashboard | `app.py` | Streamlit app: monitor a page, test a snippet, browse saved flags |
| Evaluator | `src/evaluate.py` | Precision, recall, F1, false-alarm rate and an error list, with `--split` and `--rules` options |
| Explainer | `src/explainer.py` | Local-LLM (Ollama) explanation grounded in supplied CMA guidance passages, with a citation check and an "unclear" fallback. Connected to the Streamlit dashboard via an **Explain this flag** button |

## Evaluation (preliminary)

Data: 40 invented checkout snippets, one labeller (`data/labels/labelling_solo.csv`), split 20 `dev` / 20 `test`.

**Read these numbers with care.**
- The test split has only 3–5 examples per label, so one row moves a score by 20–33 points. The difference between `rules_v1` and `rules_v2` is about one row.
- `rules_v2` was written after the test rows had been seen, so its test score is optimistic.
- There is no second annotator yet, so labels are not independently checked.
- The snippets are synthetic and were written by the same person who wrote the rules.

| Model | Evaluation | Macro F1 | False alarms (`none`) |
|---|---|---|---|
| `rules_v1` | `test` (20 rows) | 0.81 | 0/8 |
| `rules_v2` | `test` (20 rows) | 0.87 | 0/8 |
| TF-IDF + LogReg | trained on `dev`, scored on `test` | 0.30 | 1/8 |
| TF-IDF + LogReg | 40-row leave-one-out | 0.68 | 4/19 |

With 20 training rows the ML baseline is weak, which shows that labelled data is the bottleneck. A larger, independently labelled dataset is the next step.

## Live & Explanation Checks

### Explanation spot-check (`eval/run_spotcheck.py`)
- **30/30 (`100%`)** snippets returned `ok` with valid CMA citations and zero meta-text leaks.
- **18/30 (`60%`)** marked supported on manual spot-check.

### Real-page check (`eval/run_real_pages.py`)
- **24** public URLs tested (**17** `ok`, **7** blocked/errors).
- Real-world flags surfaced on:
  - `https://www.royalmint.com/aboutus/` — `false_urgency` (3): *"Last Chance to Buy! Offer ends 31st December"*
  - `https://www.ikea.com/gb/en/customer-service/services/delivery/` — `drip_pricing` (1): *"Under 75 kg total weight, and individual boxes less than 25 kg. Orders 75-100 kg incur a surcharge of £10."* (also verified end-to-end into MySQL via `src/pipeline.py`).

## Tests

```powershell
python -m pytest -q