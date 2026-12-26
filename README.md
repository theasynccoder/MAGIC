# MAGIC: Multi-Agent Medical Intelligence & Diagnostics

> A multi-agent medical AI research prototype. Ask a question or upload a medical image, and LangGraph routes it to a specialised agent for vision analysis, document retrieval or web search, with voice and Hindi and Kannada support.

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&labelColor=555555&logo=python&logoColor=white)
![FastAPI 0.115](https://img.shields.io/badge/FastAPI-0.115-009688?style=flat-square&labelColor=555555&logo=fastapi&logoColor=white)
![Next.js 16](https://img.shields.io/badge/Next.js-16-000000?style=flat-square&labelColor=555555&logo=nextdotjs&logoColor=white)
![React 19](https://img.shields.io/badge/React-19-61DAFB?style=flat-square&labelColor=555555&logo=react&logoColor=white)
![TypeScript 5.7](https://img.shields.io/badge/TypeScript-5.7-3178C6?style=flat-square&labelColor=555555&logo=typescript&logoColor=white)
![Tailwind CSS 4](https://img.shields.io/badge/Tailwind_CSS-4-06B6D4?style=flat-square&labelColor=555555&logo=tailwindcss&logoColor=white)
![PyTorch 2.7](https://img.shields.io/badge/PyTorch-2.7-EE4C2C?style=flat-square&labelColor=555555&logo=pytorch&logoColor=white)
![LangGraph 0.3](https://img.shields.io/badge/LangGraph-0.3-1C3C3C?style=flat-square&labelColor=555555&logo=langchain&logoColor=white)
![Google Gemini](https://img.shields.io/badge/Gemini-LLM_+_vision-8E75B2?style=flat-square&labelColor=555555&logo=googlegemini&logoColor=white)
![Qdrant embedded](https://img.shields.io/badge/Qdrant-vector_store-DC244C?style=flat-square&labelColor=555555&logo=qdrant&logoColor=white)
![SQLite with SQLAlchemy 2](https://img.shields.io/badge/SQLite-SQLAlchemy_2-003B57?style=flat-square&labelColor=555555&logo=sqlite&logoColor=white)
[![License Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-007EC6?style=flat-square&labelColor=555555)](Backend/LICENSE)

> [!WARNING]
> **Research and education only.** MAGIC is not a medical device and must not be used for diagnosis, triage or treatment. The confidence values it shows for image results are **not produced by the models** (see [Known limitations](#known-limitations)).
>
> **Local development only.** The current code is not hardened for public deployment and should not receive real patient data. Read [Security](#security) first.

---

## Contents

- [Capabilities](#capabilities)
- [Architecture](#architecture)
- [Request lifecycle](#request-lifecycle)
- [Models](#models)
- [RAG pipeline](#rag-pipeline)
- [Tech stack](#tech-stack)
- [Repository layout](#repository-layout)
- [Getting started](#getting-started)
- [Configuration](#configuration)
- [API reference](#api-reference)
- [Data model](#data-model)
- [Testing](#testing)
- [Docker](#docker)
- [Known limitations](#known-limitations)
- [Security](#security)
- [Troubleshooting](#troubleshooting)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)

---

## Capabilities

| Area | What it does |
|---|---|
| Agent routing | An LLM router sends each request to a conversation, RAG, web search or vision agent |
| Medical imaging | Brain MRI classification, chest X-ray classification, skin lesion segmentation, blood and tissue pathology classification |
| Knowledge retrieval | Query expansion, vector search, cross-encoder reranking, answers with source links |
| Web search | Tavily search summarised by Gemini; also the fallback when RAG is weak |
| Guardrails | LLM-based input filtering and output rewriting |
| Human-in-the-loop | Vision results ask the user to confirm or reject (the decision is not stored) |
| Voice and language | ElevenLabs speech-to-text and text-to-speech; Gemini translation to Hindi and Kannada |
| Accounts | Email and password sign-up, JWT cookie sessions, saved conversations |

## Architecture

```mermaid
flowchart TB
    UI["Next.js frontend<br/>:3000"] -->|REST + cookies| API["FastAPI backend<br/>:8001"]
    API --> AUTH["Auth and history<br/>SQLite"]
    API --> GRAPH["LangGraph orchestrator"]
    API --> VOICE["ElevenLabs STT / TTS"]
    GRAPH --> GUARD["Guardrails"]
    GRAPH --> CONV["Conversation agent"]
    GRAPH --> RAG["RAG agent"]
    GRAPH --> WEB["Web search agent"]
    GRAPH --> CV["Vision agents"]
    RAG --> QD["Qdrant, embedded"]
    WEB --> TV["Tavily"]
    CV --> PT["PyTorch models"]
    CONV --> GEM["Google Gemini"]
    RAG --> GEM
    WEB --> GEM
    GUARD --> GEM
```

## Request lifecycle

```mermaid
flowchart TD
    A[Input: text or image] --> B[analyze_input<br/>classify image, check guardrails]
    B -->|blocked| Z[apply_guardrails]
    B -->|allowed| C{route_to_agent}
    C -->|blood smear| P[Pathology agent]
    C -->|router confidence below 0.85| R[RAG agent]
    C --> CO[Conversation agent]
    C --> R
    C --> W[Web search agent]
    C --> V[Brain / chest / skin agent]
    R -->|low retrieval score or insufficient info| W
    R --> H{needs validation?}
    CO --> H
    W --> H
    V --> H
    P --> H
    H -->|yes| HV[human_validation prompt]
    H -->|no| Z
    HV --> Z
    Z --> E[Response]
```

1. **Input analysis.** For uploads, Gemini labels the image as `BRAIN MRI SCAN`, `CHEST X-RAY`, `SKIN LESION`, `BLOOD SMEAR`, `OTHER` or `NON-MEDICAL`.
2. **Guardrails.** Text is screened by an LLM. For recognised medical images, a lighter regex check is tried first.
3. **Routing.** Blood smears go straight to the pathology agent. Everything else is decided by the LLM router.
4. **Execution and fallback.** RAG answers that score below `0.40`, or that admit insufficient information, are re-run through web search.
5. **Validation and output check.** Vision results get a confirmation prompt, then the output guardrail may rewrite the response.

## Models

| Task | Architecture | Input | Classes / output | Weights |
|---|---|---|---|---|
| Brain MRI | EfficientNet-B3 | 300×300 | `glioma`, `meningioma`, `notumor`, `pituitary` | **Not in the repository** |
| Chest X-ray | DenseNet-121 | 150×150 | `covid19`, `normal` | Included |
| Skin lesion | U-Net | 256×256 | Mask overlay (segmentation only, no benign/malignant call) | Downloaded from Google Drive on first start |
| Blood and tissue pathology | ResNet-18 | 224×224 | `chronic_myeloid_leukemia`, `iron_deficiency_anemia`, `lung_pathology`, `thalassemia` | Included |

Supporting models:

| Role | Model |
|---|---|
| LLM and vision | Google Gemini, set by `model_name` |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, local) |
| Reranker | `cross-encoder/ms-marco-TinyBERT-L-6` |
| Speech-to-text | ElevenLabs `scribe_v1` (English) |
| Text-to-speech | ElevenLabs `eleven_multilingual_v2` |

To enable the brain tumor agent, place compatible weights at:

```
Backend/agents/image_analysis_agent/brain_tumor_agent/models/model.pth
```

The repository contains no training code or reproducible evaluation for these checkpoints, so this README makes no accuracy claims.

## RAG pipeline

**Ingestion**

1. Docling parses the PDF (OCR, tables, formulas, figures).
2. Gemini summarises extracted figures, and the summaries replace image placeholders.
3. Gemini groups sections into semantic chunks.
4. Chunks are embedded into embedded-mode Qdrant; their text is stored as JSON in `data/docs_db`.

**Query**

1. Gemini expands the query with medical terminology.
2. Qdrant returns the top 5 chunks (dense cosine search by default; hybrid BM25 is optional).
3. The cross-encoder reranks and keeps the top 3.
4. Gemini answers from that context and appends sources and reference images.

The committed index holds **6 chunks from one document**, `brain_tumors_ucni.pdf`. Ingest more documents before expecting useful coverage of other topics.

## Tech stack

| Layer | Technology |
|---|---|
| Backend | Python 3.11, FastAPI, Uvicorn, SQLAlchemy, Pydantic |
| Orchestration | LangGraph, LangChain |
| ML | PyTorch, torchvision, sentence-transformers, OpenCV |
| Data | SQLite, Qdrant (embedded), local file store |
| Frontend | Next.js 16, React 19, TypeScript, Tailwind CSS 4, Radix UI, Framer Motion, Axios |
| External services | Google Gemini, Tavily, ElevenLabs |

## Repository layout

```
MAGIC/
├── Backend/
│   ├── app.py                     # FastAPI app and routes
│   ├── config.py                  # Model and service configuration
│   ├── auth.py                    # bcrypt and JWT helpers
│   ├── db.py                      # SQLAlchemy models
│   ├── ingest_rag_data.py         # Document ingestion CLI
│   ├── agents/
│   │   ├── agent_decision.py      # LangGraph workflow and router
│   │   ├── guardrails/
│   │   ├── image_analysis_agent/  # Image classifier and vision models
│   │   ├── rag_agent/
│   │   └── web_search_processor_agent/
│   ├── data/                      # Raw PDFs, parsed content, vector and SQL stores
│   ├── sample_images/             # Chest X-ray and skin lesion samples
│   ├── templates/                 # Legacy HTML UI served at /
│   └── Dockerfile
├── frontend/
│   ├── app/                       # Pages: chat, imaging, dashboard, settings, help, about, auth
│   ├── components/
│   └── lib/                       # API client and auth context
└── *.ipynb, *.md                  # Project notes and pitch material
```

## Getting started

### Prerequisites

- Python 3.11
- Node.js 20.9 or newer (required by Next.js 16)
- A Google AI (Gemini) API key
- A Tavily API key for web search
- An ElevenLabs API key and voice ID for voice features (optional)
- Internet access on first run to download model files

### 1. Clone

```bash
git clone https://github.com/theasynccoder/MAGIC.git
cd MAGIC/Backend
```

### 2. Install the backend

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt "langchain-google-genai==2.0.11" bcrypt PyJWT
```

The three extra packages are imported by the code but missing from `requirements.txt`.

### 3. Configure

Create `Backend/.env`:

```env
# Required
GOOGLE_API_KEY=your_google_api_key
model_name=gemini-2.5-flash-lite
JWT_SECRET=replace_with_a_long_random_string

# Web search
TAVILY_API_KEY=your_tavily_api_key

# Voice (optional)
ELEVEN_LABS_API_KEY=your_elevenlabs_api_key
ELEVEN_LABS_VOICE_ID=your_voice_id

# Optional
PORT=8001
USE_SPARSE_BM25=false
```

Generate a secret with `python -c "import secrets; print(secrets.token_hex(32))"`.

Set `model_name` to a Gemini model your key can access. If it is unset, different modules fall back to different defaults, including a retired one.

### 4. Ingest documents (optional)

Run this while the server is stopped, because embedded Qdrant allows only one process at a time.

```bash
python ingest_rag_data.py --dir ./data/raw
# or
python ingest_rag_data.py --file ./data/raw/brain_tumor_2024.pdf
```

Re-ingesting a file adds duplicate chunks.

### 5. Run the backend

Run from inside `Backend/`, since paths are relative.

```bash
python app.py
```

The API is at `http://localhost:8001`, with interactive docs at `http://localhost:8001/docs`.

### 6. Run the frontend

In a second terminal:

```bash
cd MAGIC/frontend
npm install
echo "NEXT_PUBLIC_API_URL=http://localhost:8001" > .env.local
npm run dev
```

Open `http://localhost:3000`. Use `localhost` for both services so the auth cookie is sent correctly.

## Configuration

Environment variables:

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `GOOGLE_API_KEY` | Yes | none | Gemini access |
| `model_name` | Recommended | varies by module | Gemini model |
| `JWT_SECRET` | Yes in practice | insecure built-in string | Signs session tokens |
| `TAVILY_API_KEY` | For web search | none | Tavily access |
| `ELEVEN_LABS_API_KEY` | For voice | none | Speech services |
| `ELEVEN_LABS_VOICE_ID` | For voice | empty | TTS voice |
| `PORT` | No | `8001` | Backend port |
| `USE_SPARSE_BM25` | No | `false` | Hybrid retrieval (may crash on Python 3.14 on Windows) |
| `HUGGINGFACE_TOKEN` | No | none | Read into config |
| `NEXT_PUBLIC_API_URL` | No (frontend) | `http://localhost:8001` | Backend URL |

Settings in `config.py`:

| Setting | Value |
|---|---|
| Upload limit | 5 MB (PNG, JPG, JPEG) |
| RAG `top_k` / `reranker_top_k` | 5 / 3 |
| `min_retrieval_confidence` | 0.40 |
| Conversation history limit | 20 messages |

`AgentConfig.DECISION_MODEL` and `VISION_MODEL` in `agent_decision.py` are not used; `model_name` controls the model.

## API reference

"Cookie" means the `magic_auth` cookie set at sign-up or login.

| Method | Path | Auth | Description |
|---|---|---|---|
| `POST` | `/auth/signup` | No | `{email, name, password}`; password of 6+ characters |
| `POST` | `/auth/login` | No | `{email, password}` |
| `POST` | `/auth/logout` | No | Clears the cookie |
| `GET` | `/auth/me` | Cookie | Current user |
| `GET` | `/conversations` | Cookie | List conversations |
| `GET` | `/conversations/{id}` | Cookie | Conversation with messages |
| `DELETE` | `/conversations/{id}` | Cookie | Delete a conversation |
| `POST` | `/chat` | Optional | `{query, conversation_id?}`; history is saved when signed in |
| `POST` | `/upload` | Optional | Multipart `image`, `text?`, `conversation_id?`; runs the full agent graph |
| `POST` | `/predict-medical` | No | Multipart `image`; pathology model only |
| `POST` | `/validate` | No | Form `validation_result` (`yes`/`no`), `comments?` |
| `POST` | `/transcribe` | No | Multipart `audio` |
| `POST` | `/translate` | No | `{text, target_lang}` (`en`, `hi`, `kn`) |
| `POST` | `/generate-speech` | No | `{text, voice_id?, language?}`; returns `audio/mpeg` |
| `GET` | `/health` | No | Liveness check |

Example:

```bash
curl -X POST http://localhost:8001/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "What is a meningioma?"}'
```

```json
{
  "status": "success",
  "response": "...",
  "agent": "RAG_AGENT"
}
```

```bash
curl -X POST http://localhost:8001/upload \
  -F "image=@sample_images/chest_x-ray_covid_and_normal/covid-example-01.jpg" \
  -F "text=Please analyse this X-ray"
```

## Data model

```mermaid
erDiagram
    USERS ||--o{ CONVERSATIONS : owns
    CONVERSATIONS ||--o{ MESSAGES : contains
    USERS {
        int id PK
        string email UK
        string name
        string password_hash
        datetime created_at
    }
    CONVERSATIONS {
        int id PK
        int user_id FK
        string title
        datetime created_at
        datetime updated_at
    }
    MESSAGES {
        int id PK
        int conversation_id FK
        string role
        text content
        string agent_type
        string image_url
        string result_image
        datetime created_at
    }
```

## Testing

There is no automated test suite or assertion-based coverage yet. The repository includes manual scripts:

| Script | Purpose |
|---|---|
| `test_api.py` | Smoke test against a running `/chat` |
| `test_blood_tissue_pathology.py` | Pathology classifier demo |
| `test_hf_model.py` | Checks a Hugging Face model that the app no longer uses |

## Docker

`Backend/Dockerfile` needs fixes before use:

- The `python:3.11-slim` base now tracks a Debian release without `libgl1-mesa-glx`. Use `libgl1`, or pin `python:3.11-slim-bookworm`.
- It exposes and health-checks port 8000, while the app defaults to 8001.
- The health check uses `curl`, which is not installed.
- It installs `requirements.txt` without the three missing packages.
- With no `.dockerignore`, `COPY . .` can bake `.env`, uploads and the database into the image.

The GitHub Actions workflow is in `Backend/.github/`, so GitHub does not run it. Move it to `.github/` at the repository root and set the build context to `Backend/`.

## Known limitations

### Result integrity

- **Displayed confidence is random.** Image results, including `/predict-medical`, report a random number between 89% and 92% instead of the model score.
- **Probability tables are altered or synthetic.** Brain and pathology probabilities are rescaled around the random value; chest and skin tables are built from it.
- **"Patterns recognised in the image" is fixed text** chosen by the predicted class. No image feature extraction or explainability method produces it.
- **Decision thresholds have no effect on results**, since the random value is at or above every threshold.
- **Skin analysis always reports a lesion** when inference completes. The raw U-Net output is overlaid without a sigmoid or threshold.
- **Vision models have no out-of-distribution rejection**, so an unrelated image can still receive a class.

### Functional

- All three tabs on the frontend **Imaging** page (brain, chest, skin) call `/predict-medical`, which runs the blood and tissue pathology model. Use **Chat** uploads to reach the other models.
- The chest model distinguishes COVID-19 from normal only. It does not detect pneumonia in general, despite the UI text.
- The agent selector in Chat is visual only.
- Validation answers are not persisted or linked to the result being reviewed.
- RAG source and image links point to port 8000, not 8001.
- Retrieval confidence averages cosine similarity with unbounded cross-encoder scores, so the 0.40 threshold is not calibrated.
- The router prompt lists COVID-19 literature that is not in the committed index.
- `api.rate_limit` and the validation timeout are defined but not enforced.
- The frontend build ignores TypeScript errors.

## Security

Resolve these before any shared or public deployment.

| Severity | Issue | Recommended fix |
|---|---|---|
| Critical | `/data` is served as static files, so `data/magic.db` (emails, password hashes, chats) can be downloaded without login | Remove the mount, or expose only a dedicated public asset folder |
| Critical | All requests share one LangGraph memory thread (`thread_id="1"`), so one user's content can reach another's answers | Use a thread ID per user and conversation |
| Critical | An API key (`sk_` prefix) appears in a comment in `templates/index.html` | Revoke it, remove it, and purge it from Git history |
| High | `magic.db` and uploaded medical images are committed | Remove them, ignore those paths, purge history |
| High | `/uploads` is public, and the skin overlay uses one shared filename | Require auth and use per-request files |
| High | `JWT_SECRET` has a public default | Fail at startup when unset |
| High | Inference, speech and translation endpoints need no auth and have no rate limit | Add authentication and throttling |
| Medium | CORS allows any localhost port; cookies lack `Secure` | Restrict origins and enable HTTPS-only cookies |
| Medium | Error responses expose internal exception text | Return generic messages and log details server-side |

Handling real patient data also requires compliance work (for example under India's DPDP Act or HIPAA) that this project has not done. Text and images are sent to third-party services.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: langchain_google_genai`, `bcrypt` or `jwt` | Install the three packages from step 2 |
| Startup fails while loading the skin model | Check access to Google Drive, or place the file at `agents/image_analysis_agent/skin_lesion_agent/models/checkpointN25_.pth.tar` |
| "Brain tumor classifier model could not be loaded" | Add the missing brain weights |
| Qdrant "already accessed by another instance" | Stop other processes using `data/qdrant_db` |
| Model not found error from Gemini | Set `model_name` to an available model |
| "No voice ID configured" | Set `ELEVEN_LABS_VOICE_ID` |
| Frontend network error | Confirm the backend is on the port in `NEXT_PUBLIC_API_URL` |

## Roadmap

Suggested priorities:

1. Fix the critical security issues.
2. Report real, calibrated model probabilities and remove fixed "evidence" text.
3. Route each Imaging tab to its own model.
4. Publish datasets, training code and per-class evaluation for every checkpoint.
5. Add explainability such as Grad-CAM.
6. Persist clinician validation with an audit trail.
7. Add automated tests, working CI and a corrected Docker setup.

## Contributing

1. Fork the repository and create a feature branch.
2. Keep changes focused and describe how you tested them.
3. Never commit secrets, databases or patient images.
4. Open a pull request.

## License

The license file is [`Backend/LICENSE`](Backend/LICENSE) (Apache License 2.0). Model weights, sample images and research PDFs may carry their own terms; check them before redistributing.
