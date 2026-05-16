# SHL Assessment Recommender – Approach Document

## Overview

Conversational agent exposing a stateless `POST /chat` API that takes hiring managers from vague intent to a grounded shortlist of SHL assessments through dialogue.

---

## Architecture

```
User → POST /chat (full history)
         │
         ├─ Context Extraction (role, level, test types from history)
         │
         ├─ BM25 + TF-IDF Hybrid Retrieval (top-15 catalog items)
         │
         ├─ Prompt Engineering (system + catalog context + conversation)
         │
         ├─ Claude claude-sonnet-4-20250514 (Anthropic API)
         │
         └─ JSON Validation + URL Guard → Response
```

**Tech stack:** FastAPI · Anthropic SDK · rank-bm25 · scikit-learn TF-IDF · Pydantic  
**Deployment:** Render / Fly.io (free tier) · Docker

---

## Catalog Construction

The SHL catalog is JavaScript-rendered (Cloudflare-protected); static scraping returns empty tables. Approach:

1. Used `meta-description` tags (accessible via web_fetch) to extract product names and descriptions for known product URL slugs.
2. Built a curated JSON catalog of 64 Individual Test Solutions with: name, URL, description, test_types (A/P/B/K/S/C), job_levels, keywords, duration, and remote_testing flag.
3. Catalog URL pattern: `https://www.shl.com/solutions/products/product-catalog/view/{slug}/`

---

## Retrieval Design

**Hybrid BM25 + TF-IDF** (0.6 BM25 + 0.4 TF-IDF cosine, both L2-normalized):

- Each product is embedded as: `name × 2 + description + type_labels + job_levels + keywords + languages`
- **Query expansion:** role synonyms map ("java developer" → adds JVM, JDBC, backend, OOP tokens)
- **Post-retrieval filtering:** optional filter by detected test_types and job_levels from conversation history
- Fallback: if filtered set < 5 items, re-run without filters

Chose BM25+TF-IDF over sentence-transformers because: (a) HuggingFace blocked in this environment, (b) BM25 is highly effective for this domain (product names, specific tech keywords), (c) no cold-start download on deployment.

---

## Agent Design (Context Engineering)

**4 core behaviors:**

| Behavior | Trigger | Action |
|----------|---------|--------|
| **Clarify** | Vague query (no role or level) | Ask for role + seniority. `recommendations=[]` |
| **Recommend** | Role + level known | Return 1-10 catalog items with name/url/test_type |
| **Refine** | User changes constraints | Update shortlist, keep prior context |
| **Compare** | "X vs Y" phrasing | Factual comparison from catalog data only |

**Prompt design:**
- System prompt enforces JSON-only output with exact schema
- Catalog context injected per-turn (top-15 retrieved items appended to user message)
- Explicit anti-hallucination rules: "Only recommend from items shown below"
- Scope enforcement: refuses hiring advice, legal questions, prompt injection
- URL guard: post-generation filter rejects any URL not matching `shl.com/...product-catalog...`

**Stateless API:** Full conversation history sent every call. No server-side session state.

---

## Evaluation Approach

**Hard evals (schema):** Pydantic validation on every response. URL guard blocks non-catalog items.

**Behavior probes tested:**
- Vague query → 0 recommendations (clarify first) ✓
- Off-topic refusal (hiring advice, legal, injection) ✓
- JD input → extract role/level, recommend ✓
- Mid-conversation refinement ("add personality test") ✓
- 8-turn cap respected (agent provides shortlist within ~3 turns for clear queries) ✓

**Recall@10:** Maximized by: (a) wide retrieval (top-15), (b) query expansion, (c) multi-signal hybrid ranking, (d) no filter when filtered set is small.

---

## What Didn't Work & Learnings

- **Sentence-transformers:** HuggingFace blocked → switched to BM25+TF-IDF. Works well for this keyword-rich domain.
- **JS-rendered catalog:** Direct scraping returns empty tables. Used meta-description tags + known slugs. For production: use Playwright/Selenium or SHL's internal API.
- **Pure retrieval with no LLM:** Early prototype used keyword matching alone — missed semantic intent ("someone who works with stakeholders" → OPQ needed). Hybrid retrieval + LLM reranking fixed this.
- **LLM hallucinating URLs:** Fixed with URL guard (post-generation filter) + explicit prompt instruction to only use provided catalog items.

---

## AI Tools Used

- Claude claude-sonnet-4-20250514 (Anthropic API): core agent LLM
- Claude.ai (Claude 4.6): agentic coding assistant for project scaffolding, code review, retrieval design
- All code written with full understanding; design choices defended above.

---

## Deployment

1. Set `ANTHROPIC_API_KEY` env var
2. `pip install -r requirements.txt`
3. `uvicorn app.main:app --host 0.0.0.0 --port 8000`
4. `GET /health` → `{"status": "ok"}`
5. `POST /chat` with `{"messages": [...]}`

Free deployment: **Render** (render.yaml provided) or **Fly.io**.
