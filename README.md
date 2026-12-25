# Resonance

**An AI agent that writes ads, scores their emotional pull, and rewrites them.**

You give it a brief and a target emotion. It drafts copy and a visual, scores both with open models, and feeds the result back into one automatic revision.

Built at **Cursor × Thrad, London, May 2026**.

`Python` · `FastAPI` · `LangGraph` · `Claude` · `RoBERTa` · `CLIP` · `Three.js`

---

## How it works

```
Brief ─► Parse ─► Concept ─► Copy + image ─► Score ─► Refine both ─► Format
         (S0)      (S1)        (S2)           (S3)       (S4)          (S5)
```

| Stage | Model | Job |
|---|---|---|
| **S0** Parse | Claude Haiku | Turns the brief into brand, platform and target emotion |
| **S0b** Infer | Claude Sonnet | Picks the target emotion if you leave the choice to the agent |
| **S1** Concept | Claude Sonnet | Sets one creative concept that later stages must keep |
| **S2** Generate | Sonnet (copy), Haiku (image) | Drafts copy and an SVG visual in parallel |
| **S3** Score | RoBERTa, CLIP | Scores both drafts and builds one feedback block |
| **S4** Refine | Sonnet (copy), Haiku (image) | Revises copy and image prompt in parallel |
| **S5** Format | Claude Haiku | Trims copy that is too long for the platform |

Each stage is streamed to the browser as it finishes.

## Scoring

| Model | Origin | Used for |
|---|---|---|
| [`SamLowe/roberta-base-go_emotions`](https://huggingface.co/SamLowe/roberta-base-go_emotions) | Meta's RoBERTa, fine-tuned on Google's GoEmotions | Emotion of the copy |
| [`openai/clip-vit-base-patch32`](https://huggingface.co/openai/clip-vit-base-patch32) | OpenAI's CLIP | Emotion of the visual |

- **Seven ad emotions:** FOMO, curiosity, fear, excitement, trust, pride and delight. For copy, each one is approximated by two GoEmotions labels.
- **Gradient saliency:** the target emotion is backpropagated to the input embeddings, which shows how strongly each word influences the score.
- **Weighted feedback:** whichever of copy or image is further from the target gets more weight in the revision.

## Brain-response experiments

The first hackathon version also tried to score ads with models of brain activity: Meta's TRIBE v2, a scorer based on our own fMRI fits, and a custom encoder. Each one fell back to a mock score when its weights were missing, so we replaced all three with RoBERTa and CLIP.

The experiments continued separately in [SOMA](https://github.com/LCS3002/soma), a brain encoder written from the TRIBE v2 paper and benchmarked on public fMRI data. The 3D brain in the interface is a visual effect driven by the emotion scores. It does not show predicted brain activity.

## Run it

You need Python 3.11+, Docker, and the [Claude Code](https://claude.com/claude-code) CLI, logged in. All Claude calls go through that session, so no API key is needed.

```bash
pip install -r api/requirements.txt
python -m api.scripts.download_models    # once: RoBERTa and CLIP weights
```

**Windows:** `./dev.ps1` starts the API and the frontend. Open http://localhost:5173.

**macOS and Linux:**

```bash
python -m uvicorn api.main:app --port 8000
docker compose -f docker-compose.dev.yml up --build
```

## API

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/campaign/stream` | POST | Runs the pipeline and streams each stage (SSE) |
| `/api/campaign` | POST | Runs the pipeline and returns the final result |
| `/api/generate-visual` | POST | Creates one SVG visual |
| `/api/health` | GET | Shows whether RoBERTa and CLIP are loaded |
| `/api/brain-mesh` | GET | Serves the 3D mesh for the interface |

```bash
curl -X POST http://localhost:8000/api/campaign \
  -H "Content-Type: application/json" \
  -d '{"brief": "Noise-cancelling headphones for remote workers, Instagram", "target_emotion": "trust", "mode": "text+image"}'
```

## Limits

- The scores estimate emotional tone. They have not been tested against real ad performance.
- Saliency measures how much a word matters, not whether it helps or hurts.
- The agent makes one revision and does not loop until a score is reached.

## Structure

```
api/
├── main.py               FastAPI routes
├── agent_langgraph.py    Pipeline S0 to S5
├── agent_tools.py        SVG generation and platform limits
├── prompts/              Versioned prompts for each stage
└── scoring/              RoBERTa, CLIP, saliency and feedback
frontend/                 Three.js interface (Vite)
```

`FLOWS.md` files next to the code describe each part in detail.

## Team

[Lorenz Huber](https://github.com/LCS3002) · [Kaya Claridge](https://github.com/kayaclaridge-sys) · [Dmytro Syzonenko](https://github.com/Vinuitik)
