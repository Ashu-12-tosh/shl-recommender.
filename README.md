# SHL Assessment Recommender

Conversational agent for SHL assessment selection. FastAPI + BM25/TF-IDF retrieval + Groq-hosted LLM.

## Quick Start

```bash
# 1. Install
pip install -r requirements.txt

# 2. Set API key
export GROQ_API_KEY=gsk_...

# 3. Run
uvicorn main:app --host 0.0.0.0 --port 8000

# 4. Test
curl http://localhost:8000/health
```

## API

### GET /health
```json
{"status": "ok"}
```

### POST /chat
Request:
```json
{
  "messages": [
    {"role": "user", "content": "Hiring a Java developer who works with stakeholders"},
    {"role": "assistant", "content": "..."},
    {"role": "user", "content": "Mid-level, 4 years experience"}
  ]
}
```

Response:
```json
{
  "reply": "Here are 5 assessments for a mid-level Java developer...",
  "recommendations": [
    {"name": "Java 8 (New)", "url": "https://www.shl.com/...", "test_type": "K"},
    {"name": "OPQ32r", "url": "https://www.shl.com/...", "test_type": "P"}
  ],
  "end_of_conversation": false
}
```

## Project Structure

```
shl-recommender/
├── main.py              # FastAPI app + agent logic
├── retriever.py         # BM25 + TF-IDF hybrid retrieval
├── catalog.json          # SHL Individual Test Solutions (64 products)
├── test_api.py           # Integration test suite
├── Dockerfile
├── render.yaml          # Render.com deployment
├── requirements.txt
└── APPROACH.md          # 2-page approach document
```

## Run Tests (server must be running)

```bash
python test_api.py
```

## Deploy to Render

1. Push to GitHub
2. Create new Render Web Service → connect repo
3. Set `GROQ_API_KEY` env var in Render dashboard
4. Deploy → get URL → submit
