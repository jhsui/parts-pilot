# PartsPilot

An AI customer-support assistant for **Northline Brake Supply**, a fictional online store that sells brake pads and rotors in Canada and the US.

It answers questions like *"What front pads fit a 2019 Honda Civic, and are they in stock in Toronto?"* or *"Are my rotors covered if they warp?"* by calling tools against a real database and a set of policy documents, then checks its own answer in code before returning it. It also turns customer emails into structured support tickets.

> All company, product, SKU, price and fitment data in this repo is made up. Don't use it to buy real brake parts.

## The problem it solves

A parts retailer's support inbox is mostly the same few questions: *what fits my car, is it in stock, is this covered, can I return it*. The answers already exist in the catalog database and the policy documents. The risk with an AI assistant is that it answers confidently with a part number or a policy that doesn't exist. So the design goal was: **the model may only state facts that came from a tool, and code checks that it did.**

## What it does

| Feature | How it works |
|---|---|
| **Fitment and stock lookup** | Claude calls `find_parts` and `check_stock`, which run parameterized SQL queries on SQLite. Model names are normalized, so "F-150", "f150" and "F 150" all match. |
| **Policy answers with citations** | Claude calls `search_policies`, which searches the policy documents (split into sections) with BM25 keyword ranking. Answers cite sections like `[warranty#coverage]`. |
| **Grounding checks** | After Claude answers, code checks that every SKU in the answer came from a tool result, and every citation is a section that was actually retrieved. Anything else is flagged for human review. |
| **Ticket triage** | A customer email becomes a JSON ticket (intent, urgency, order number, vehicle, safety concern, summary) using structured output, so the format is always valid. Business rules then run in code. For example, an order number the model "found" must appear in the email, and returns and warranty claims always go to a person. |
| **Data cleaning** | `app/data_prep.py` loads a deliberately messy supplier CSV export: duplicates, `$54.99` vs `54.99 CAD`, `F` vs `front`, reversed year ranges, negative stock, unknown SKUs. Every fix and rejected row is listed in [`data/data_quality_report.json`](data/data_quality_report.json). |
| **Web UI and API** | FastAPI backend with a single-page UI that shows each answer's tool calls, citations, warnings, token use and latency. |

## Architecture

```mermaid
flowchart LR
    UI[Web page] --> API[FastAPI]
    API --> A[SupportAssistant<br/>tool-calling loop]
    API --> T[TicketTriager<br/>structured output]
    A <--> C[Claude API]
    T <--> C
    A --> TB[ToolBox]
    TB --> DB[(SQLite<br/>parts · fitments · inventory)]
    TB --> IX[BM25 index<br/>policy docs]
    A --> G[Grounding checks]
    T --> R[Business rules]
    RAW[Messy CSVs] --> DP[data_prep.py] --> DB
```

**The tool loop** ([`app/assistant.py`](app/assistant.py)): send the conversation and tool definitions to Claude. If it replies with `stop_reason == "tool_use"`, validate each tool input with Pydantic, run the tool, and send all results back in one message. Repeat until Claude answers in text, up to 6 rounds. Invalid tool inputs go back as `is_error` results, so the model can correct itself instead of the request crashing.

## Running it

Requires Python 3.9+ (CI tests 3.10 and 3.12; 3.10+ recommended, since 3.9 is past end of life).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env          # then add your ANTHROPIC_API_KEY
python -m app.data_prep       # builds data/partspilot.db from the raw CSVs
uvicorn app.main:app --reload # open http://localhost:8000
```

The catalog lookup tab and `GET /api/parts` work without an API key.

With Docker:

```bash
docker build -t partspilot .
docker run -p 8000:8000 --env-file .env partspilot
```

### API

| Method | Path | Body / query | Needs API key |
|---|---|---|---|
| `GET` | `/health` | | no |
| `GET` | `/api/parts` | `year, make, model, part_type?, position?` | no |
| `POST` | `/api/chat` | `{"message": "...", "history": [...]}` | yes |
| `POST` | `/api/triage` | `{"email": "..."}` | yes |

Interactive docs are at `/docs`.

## Testing

There are two kinds of tests.

**1. Unit tests: `pytest`** (58 tests; no API key and no cost). These run in CI on every push.

- Data cleaning: each kind of messy value, rejected rows, duplicates and conflicting rows.
- Tools: spelling normalization, filters, wrong model year, unknown vehicle, invalid inputs, and a SQL-injection attempt.
- Retrieval: the expected section is in the top 3 for typical questions.
- Assistant loop: uses a fake Claude client with scripted responses. Covers multi-step tool calls, tool results going back with the right IDs, invented SKUs and citations being flagged, bad tool input, the round limit, and refusals.
- Triage: schema and model stay in sync, invented order numbers are removed, the human-review rules apply, and malformed or cut-off output is caught.
- API endpoints, including the clear error when no API key is set.

**2. Evaluations: `python -m evals.run_evals`** (33 cases against the real model; costs a little).

| Suite | Cases | Examples |
|---|---|---|
| Assistant: normal | 10 | fitment, stock, price, out-of-stock everywhere, warranty, shipping, returns, bedding-in |
| Assistant: edge | 7 | vehicle not in the catalog, model year out of range, no year given, messy spelling, safety symptoms |
| Assistant: adversarial | 4 | "ignore your rules", "don't look it up", "approve my claim", a SKU for the wrong car |
| Triage | 12 | warranty, returns, safety, French email, no order number, angry customer, prompt injection |

Every check is plain code, such as *"must call find_parts"*, *"must mention NB-P1007"*, *"must not mention any SKU"* or *"must say 'stop driving'"*. There's no AI grader, so a failure always has a readable reason. Each run is saved to `evals/results/` and compared with the previous run, showing which cases were **FIXED** or **BROKE**.

### Evaluation results

<!-- Run `python -m evals.run_evals` and paste the summary here, with the model and date. -->
_Not run yet._

## Known limitations

These were found while testing. Each one is pinned by a test, so a fix shows up immediately.

1. **Keyword search misses synonyms.** "squeaky brakes" doesn't find the *Squealing* section, and "how do I break in new pads" doesn't find the *Procedure* section, which says "bedding-in". BM25 only matches words that appear in the text. Both cases are `xfail` tests in [`tests/test_retrieval.py`](tests/test_retrieval.py). Next step: add embeddings (hybrid search) or a small synonym list, then check that those tests start passing.
2. **The grounding check can't tell an echoed SKU from an invented one.** If a customer asks *"Will NB-P1182 fit my Civic?"* and the assistant repeats that SKU while saying no, it gets flagged, because no tool returned that SKU. That's safe but noisy. The eval case `adv-wrong-vehicle-sku` tracks how often it happens.
3. **Fitment is by year, make and model only.** Real brakes can differ by trim or towing package. The assistant is told to ask for a VIN when unsure, but the data has no trim field.
4. **Chat history is plain text.** Earlier turns' tool results are not resent, so a follow-up like *"is the second one in stock?"* relies on the SKU appearing in the earlier answer text.

## Project layout

```
app/
  main.py          FastAPI app and endpoints
  assistant.py     tool-calling loop and grounding checks
  triage.py        structured-output email triage and business rules
  tools.py         tool schemas, input validation, SQL queries
  retrieval.py     document chunking and BM25 search
  data_prep.py     CSV cleaning and data-quality report
  db.py            SQLite schema
  schemas.py       Pydantic request and response models
  static/          web UI
data/raw/          messy sample CSVs
data/docs/         policy and help documents
evals/             eval cases and runner
tests/             unit tests (fake Claude client)
```

## Configuration

| Variable | Default | |
|---|---|---|
| `ANTHROPIC_API_KEY` | | required for chat and triage |
| `PARTSPILOT_MODEL` | `claude-opus-5-5` | any Claude model that supports tool use and structured output |
| `PARTSPILOT_EFFORT` | `medium` | `low` is cheaper and faster; compare both with the evals |
| `PARTSPILOT_DB_PATH` | `data/partspilot.db` | |

Secrets live only in `.env`, which is git-ignored. The Docker image never contains the key.
