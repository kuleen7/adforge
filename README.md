# AI Creative Pipeline

Paste a product URL, get 5 marketing images and 2 short videos. That's the whole idea.

Built as a multi-agent system where each step is a separate LLM or generation call — research the product, build a creative strategy, write generation prompts, generate the assets in parallel, then run a critic pass to evaluate quality. If anything scores poorly, it loops back and tries again (up to 2 retries).

Supports single URLs and bulk CSV uploads. Jobs run in the background with live status polling from the frontend.

---

## How it works

```
URL → Research → Strategy → Prompt Gen → Image Gen (×5) + Video Gen (×2) → Critic
                                              ↑                                  |
                                              └──── regenerate if score < 6 ────┘
```

**Research**: scrapes the product page (Playwright for JS-heavy sites, requests otherwise), sends content to Groq to extract title, features, pricing, brand tone, target audience.

**Strategy**: takes the product info and generates hooks, visual themes, color palettes, and captions.

**Prompt Gen**: writes 5 image prompts optimized for SDXL and 2 video prompts for CogVideoX.

**Image Gen**: runs all 5 prompts in parallel using `asyncio.gather`. Uses Stability AI by default; falls back to Gemini or HuggingFace if available.

**Video Gen**: uses CogVideoX-2b if `USE_COGVIDEO=true`, otherwise builds a Ken Burns slideshow from the generated images (the default — CogVideoX needs 12GB VRAM).

**Critic**: scores each asset 0–10 on relevance, brand consistency, and quality using Groq + image metadata heuristics. Anything below threshold gets flagged for regeneration.

---

## Stack

- **LangGraph** — orchestrates the agent graph with typed state and conditional edges
- **Groq** (llama-3.3-70b-versatile) — powers all four text agents
- **Stability AI / Diffusers** — image generation
- **CogVideoX-2b** — video generation (optional, GPU required)
- **FastAPI** — async REST API with background job processing
- **SQLite + aiosqlite** — job persistence
- **Streamlit** — frontend UI

---

## Setup

**Requirements**: Python 3.10+

```bash
git clone <repo-url>
cd AI47Labs

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

pip install -r requirements.txt
playwright install chromium
```

Copy the env template and fill in your keys:

```bash
cp .env.example .env
```

Minimum required:
- `GROQ_API_KEY` — free at console.groq.com/keys
- `STABILITY_API_KEY` — free credits at platform.stability.ai (25 free generations)

---

## Running

Terminal 1 — backend:
```bash
uvicorn api.main:app --reload
```

Terminal 2 — frontend:
```bash
streamlit run frontend/app.py
```

Open http://localhost:8501

---

## API

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/jobs` | Submit a single URL |
| GET | `/api/jobs/{job_id}` | Get job status and results |
| GET | `/api/jobs` | List all jobs |
| POST | `/api/bulk` | Upload a CSV of URLs |
| GET | `/health` | Health check |
| GET | `/docs` | Swagger UI |

Single URL example:
```bash
curl -X POST http://localhost:8000/api/jobs \
  -H "Content-Type: application/json" \
  -d '{"url": "https://www.amazon.com/dp/B09XQ3VWN3"}'
```

Bulk CSV format:
```csv
url
https://www.amazon.com/dp/B09XQ3VWN3
https://www.nike.com/t/air-max-270
```

---

## Project structure

```
├── agents/
│   ├── research.py      # product scraping + LLM extraction
│   ├── strategy.py      # creative strategy generation
│   ├── prompt_gen.py    # image + video prompt writing
│   └── critic.py        # quality scoring + regen logic
├── pipelines/
│   ├── pipeline.py      # LangGraph graph definition
│   ├── image_gen.py     # parallel image generation
│   └── video_gen.py     # video generation + slideshow fallback
├── api/
│   ├── main.py          # FastAPI endpoints
│   ├── jobs.py          # SQLite job tracking
│   └── models.py        # Pydantic models and pipeline state
├── frontend/
│   └── app.py           # Streamlit UI
├── outputs/             # generated assets (gitignored)
├── .env.example
└── requirements.txt
```

---

## Environment variables

| Variable | Required | Description |
|----------|----------|-------------|
| `GROQ_API_KEY` | Yes | Groq API key |
| `STABILITY_API_KEY` | Recommended | Stability AI key (25 free credits) |
| `GOOGLE_API_KEY` | Optional | Gemini fallback for image gen |
| `HF_API_TOKEN` | Optional | HuggingFace fallback |
| `USE_COGVIDEO` | No | Set `true` to enable CogVideoX (needs ~12GB VRAM) |
| `USE_LOCAL_SD` | No | Set `true` to use local Stable Diffusion (downloads ~4GB) |
| `CRITIC_THRESHOLD` | No | Min score to pass critic (default: 6.0) |
| `IMAGE_WIDTH` / `IMAGE_HEIGHT` | No | Output image size (default: 1024×1024) |
