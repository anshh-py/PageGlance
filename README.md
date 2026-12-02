# PageGlance

### An AI-Powered Browser Assistant for Context-Aware Webpage and Document Understanding

<p align="center">
  <a href="https://addons.mozilla.org/en-GB/firefox/addon/pageglance/"><strong>Firefox Add-on</strong></a> •
  <a href="https://github.com/anshh-py/PageGlance"><strong>GitHub Repository</strong></a> •
  <a href="https://ansh9057-pageglance-backend.hf.space"><strong>Backend API</strong></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI"/>
  <img src="https://img.shields.io/badge/React-20232A?style=for-the-badge&logo=react&logoColor=61DAFB" alt="React"/>
  <img src="https://img.shields.io/badge/TypeScript-3178C6?style=for-the-badge&logo=typescript&logoColor=white" alt="TypeScript"/>
  <img src="https://img.shields.io/badge/PostgreSQL-4169E1?style=for-the-badge&logo=postgresql&logoColor=white" alt="PostgreSQL"/>
  <img src="https://img.shields.io/badge/pgvector-336791?style=for-the-badge&logo=postgresql&logoColor=white" alt="pgvector"/>
  <img src="https://img.shields.io/badge/Hugging_Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face"/>
</p>

---

## Overview

**PageGlance** is a browser-based AI assistant for asking questions about webpages and uploaded documents without manually searching through long content or copying it into a separate AI tool.

It combines a React and TypeScript browser extension with a FastAPI backend and a Retrieval-Augmented Generation (RAG) pipeline. The system extracts and normalizes source content, indexes it, retrieves relevant passages, and generates answers grounded in the retrieved evidence.

Supported ingestion paths include active webpages, PDF and TXT documents, OCR-extracted text, SRT and WebVTT transcripts, and server-side URL imports. A common content-processing workflow connects these source-specific extractors to downstream chunking, indexing, and retrieval.

The retrieval pipeline combines **pgvector semantic search**, **PostgreSQL full-text search**, **Reciprocal Rank Fusion (RRF)**, and optional cross-encoder reranking. Token-aware context construction and citation validation help keep generated answers tied to the evidence selected for the query.

## Live Application & Resources

| Component | Resource | Status |
|---|---|---|
| Firefox Add-on | [PageGlance on Mozilla Add-ons](https://addons.mozilla.org/en-GB/firefox/addon/pageglance/) | v0.1.1 published |
| Backend API | [PageGlance Backend](https://ansh9057-pageglance-backend.hf.space) | Hosted on Hugging Face Spaces |
| GitHub Repository | [anshh-py/PageGlance](https://github.com/anshh-py/PageGlance) | Source code |
| GitHub Releases | [PageGlance Releases](https://github.com/anshh-py/PageGlance/releases) | Chrome package and release assets |

**Browser distribution:** Firefox v0.1.1 is published on Mozilla Add-ons. Chrome v0.1.1 has a packaged build for manual installation; it is not published on the Chrome Web Store.

---

## Key Features

### Context-aware webpage Q&A
- Ask natural-language questions about the active webpage.
- Extract page content through the browser extension.
- Retrieve relevant passages and generate source-grounded answers.
- Stream responses through Server-Sent Events (SSE).

### PDF and TXT document intelligence
- Upload and index PDF and TXT documents.
- Extract text and process scanned PDFs using OCR.
- Query an individual document or a selected set of documents.
- Retrieve relevant passages rather than passing entire documents to the LLM.

### OCR and transcript ingestion
- Extract text from image-based content using OCR.
- Process SRT, WebVTT, and TXT transcripts.
- Preserve relevant source metadata and transcript timing during processing.
- Feed extracted content into the common indexing and retrieval workflow.

### URL import and extraction fallback
- Import content from external URLs through the backend.
- Validate URLs before fetching.
- Classify extraction failures and handle supported fallback paths.
- Keep source-specific extraction separate from common downstream processing.

### Hybrid retrieval
- **Semantic retrieval:** pgvector cosine-similarity search using dense embeddings.
- **Lexical retrieval:** PostgreSQL full-text search for exact terms and keyword matches.
- **Rank fusion:** Reciprocal Rank Fusion combines semantic and lexical rankings.
- **Optional reranking:** A cross-encoder can refine retrieved candidates.
- **Scoped retrieval:** Restricts search to the active page or selected document collection.

### Grounded generation and citations
- Construct model context from retrieved passages.
- Preserve source metadata and citation identifiers for selected chunks.
- Validate generated citation references against retrieved evidence.
- Abstain when evidence or valid source references are insufficient.

### Token-aware context management
- Budget for system instructions, conversation history, the user question, retrieved context, and reserved output tokens.
- Prioritize relevant passages when the full candidate set does not fit.
- Select complete chunks rather than arbitrarily truncating retrieved text.
- Keep citations associated with the chunks retained in the final context.

### Security and reliability
- Installation bearer-token authentication and per-installation document ownership.
- Shared-database rate limiting.
- SSRF protections for server-side URL ingestion.
- Citation validation and safe abstention.
- XSS-safe Markdown rendering in the extension.
- Document deletion and ownership checks.
- Duplicate-submission safeguards and focused regression coverage.

### Observability
- Optional LangSmith tracing for supported LLM workflows.
- Visibility into retrieval and generation execution.
- Evaluation scripts for retrieval and RAG quality.

---

## System Architecture

PageGlance separates the browser interface, API layer, source-specific ingestion, retrieval, and answer generation.

```mermaid
flowchart TD
    A["User"] --> B["Browser Extension<br/>React + TypeScript"]
    B --> C["FastAPI Backend"]

    C --> D{"Input Type"}
    D --> E["Active Webpage"]
    D --> F["PDF / TXT"]
    D --> G["Image / Scanned PDF"]
    D --> H["SRT / WebVTT / TXT Transcript"]
    D --> I["URL Import"]

    E --> J["Website Extraction"]
    F --> K["Document Processing"]
    G --> L["OCR"]
    H --> M["Transcript Parsing"]
    I --> N["URL Validation & Extraction"]

    J --> O["Universal Content Model"]
    K --> O
    L --> O
    M --> O
    N --> O

    O --> P["Normalization & Metadata"]
    P --> Q["Chunking"]
    Q --> R["Embedding Generation"]
    Q --> S["Lexical Indexing"]

    R --> T["PostgreSQL + pgvector"]
    S --> U["PostgreSQL Full-Text Search"]

    V["User Query"] --> W["Scoped Hybrid Retrieval"]
    T --> W
    U --> W

    W --> X["RRF Fusion"]
    X --> Y["Optional Cross-Encoder Reranking"]
    Y --> Z["Relevant Chunk Selection"]
    Z --> AA["Token-Aware Context Builder"]
    AA --> AB["Groq LLM"]
    AB --> AC["Citation Validation"]
    AC --> AD["Answer + Source References"]
    AD --> B
```

### Request and retrieval flow

1. The extension captures webpage context or the user uploads a supported document.
2. The backend runs the relevant extraction path and normalizes the output into a common content representation.
3. Content is chunked, embedded, and indexed for semantic and lexical retrieval.
4. A query is scoped to the active page or selected document IDs.
5. Semantic and lexical candidates are combined using RRF; optional reranking refines the candidate order.
6. A token-aware context builder selects relevant complete chunks and retains their source metadata.
7. The Groq model generates an answer from the constructed context.
8. Citation validation checks source references before the answer is returned to the extension.

## Retrieval Design

| Stage | Technique | Purpose |
|---|---|---|
| Extraction | Source-specific parsers and OCR | Convert source material into text |
| Normalization | Universal Content Model | Standardize extracted content and metadata |
| Chunking | Chunking with overlap | Create retrievable passages |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | Represent semantic content as vectors |
| Semantic retrieval | pgvector cosine similarity | Retrieve contextually related passages |
| Lexical retrieval | PostgreSQL full-text search | Retrieve keyword-relevant passages |
| Fusion | Reciprocal Rank Fusion | Combine retrieval rankings |
| Reranking | Optional cross-encoder | Refine candidate relevance |
| Context selection | Relevance-based chunk selection | Select useful evidence |
| Context budgeting | Token-aware budget management | Respect model input limits |
| Generation | Groq API | Generate an answer from retrieved context |
| Validation | Citation validation | Check references against retrieved evidence |

### Why hybrid retrieval?

Semantic and lexical retrieval provide complementary relevance signals. Vector search can identify passages with similar meaning even when their wording differs. Full-text search is useful for exact terms, names, technical phrases, and keyword matches. RRF combines their rankings instead of relying on only one retrieval method.

### Context budgeting and citation preservation

The context builder accounts for prompt instructions, conversation history, the user question, retrieved passages, and reserved output capacity. When the full candidate set cannot fit, it prioritizes relevant complete chunks. Citation metadata is retained only for content included in the final context, preventing discarded passages from being cited.

---

## Evaluation

The following figures are reported from local evaluation runs. They are **not measurements of live production traffic or a guarantee of performance under different workloads**. Evaluation scripts and reports are maintained under `backend/evals/` and `backend/evals/reports/`.

### Retrieval evaluation

| Metric | Result |
|---|---:|
| Evaluation dataset | `rag-eval-v2` |
| Evaluation cases | 22 |
| Corpus entries in evaluation dataset | 16 |
| Indexed corpus used for the reported local retrieval run | 1,000 documents / 12,240 chunks |
| Recall@5 | **0.955 (21/22 queries)** |
| Retrieval latency | **p95 below 165 ms** |

Reported retrieval configuration:
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions).
- Semantic search: pgvector cosine similarity.
- Lexical search: PostgreSQL full-text search using the `simple` configuration.
- Fusion: Reciprocal Rank Fusion.
- Optional reranking: `cross-encoder/ms-marco-MiniLM-L-6-v2`.

### End-to-end performance

| Metric | Before | After | Reported change |
|---|---:|---:|---:|
| Warm end-to-end latency (p50) | 4.4 s | 2.8 s | 38% lower |
| Input tokens per query | 2,410 | 1,340 | 44% lower |
| Estimated cost per 1,000 queries | $0.48 | $0.27 | 44% lower |

The cost figures are estimates, not measured billing totals. The reported generation path uses Groq with source-attributed responses and SSE streaming through `/ask/stream`.

### RAG quality — Ragas

| Metric | Result |
|---|---:|
| Faithfulness | 0.83 |
| Answer relevancy | 0.74 |
| Context precision | 0.84 |
| Context recall | 0.85 |

- Dataset: `backend/evals/rag_eval_v2.json` (`rag-eval-v2`, 22 cases, 16 corpus entries).
- Runner: `backend/evals/run_ragas_eval.py`.
- The runner captures samples through `app.evaluation_interface.capture_rag_sample()`.

### Safety and reliability checks

| Check | Reported result |
|---|---:|
| Adversarial prompts blocked | 37/40 (92.5%) |
| Benign edge cases handled | 24/25 |
| Correct abstention | 94% across 52 cases |
| Availability observation | 98% over 14 days |

Security implementation includes installation bearer tokens with hashed token storage, per-owner document scoping, shared-database rate limiting, SSRF-guarded URL import, citation validation, and XSS-safe Markdown rendering.

**Evaluation scope:** These results are local project evaluation figures. The availability observation is limited to the stated 14-day period; it should not be interpreted as a long-term uptime SLA. Live results can vary with provider availability, API rate limits, database state, and deployment conditions.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Languages | Python, TypeScript, JavaScript |
| Browser extension | React, TypeScript, Vite |
| Backend | FastAPI, Pydantic, Uvicorn |
| API architecture | REST, Server-Sent Events |
| LLM provider | Groq API |
| Default generation model | `openai/gpt-oss-20b` |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions) |
| Database | PostgreSQL, SQLAlchemy 2.x |
| Vector search | pgvector |
| Lexical search | PostgreSQL full-text search |
| Retrieval fusion | Reciprocal Rank Fusion |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` (optional) |
| Document processing | PyPDF/pypdf, PyMuPDF, Pillow |
| OCR | Tesseract, pytesseract |
| Transcript processing | SRT, WebVTT, TXT |
| Migrations | Alembic |
| Observability | LangSmith |
| Evaluation | Ragas, pytest |
| Backend hosting | Hugging Face Spaces |
| Database hosting | Neon PostgreSQL |

---

## API

The backend exposes the following core endpoints. Refer to `backend/app/main.py` for the current request and response schemas.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Health check |
| `POST` | `/auth/register` | Register an extension installation token |
| `POST` | `/ask` | Generate an answer with source references |
| `POST` | `/ask/stream` | Stream an answer using SSE |
| `POST` | `/documents/upload` | Upload and index a PDF or TXT document |
| `GET` | `/documents/{document_id}/stats` | Retrieve indexed chunk statistics |
| `POST` | `/ingest/url` | Import and index a URL |
| `DELETE` | `/documents/{document_id}` | Delete an owned document and its chunks |

The streaming endpoint emits events such as `sources`, `token`, `replace`, `done`, and `error`.

API documentation, where enabled:
- Swagger UI: `/docs`
- OpenAPI schema: `/openapi.json`

---

## Security and Ownership

- Each extension installation registers a bearer token through `POST /auth/register`.
- The backend stores a token hash rather than the raw token.
- Protected ingestion, retrieval, statistics, and deletion routes require `Authorization: Bearer <token>`.
- Documents are scoped to an installation-derived owner ID.
- Requests for documents belonging to another installation do not disclose whether those documents exist.
- URL ingestion accepts HTTP/HTTPS URLs and rejects private-network and loopback targets after hostname resolution.
- Shared-database fixed-window counters enforce rate limits across workers; the limiter fails closed with `503` if its counter store is unavailable.
- Extension Markdown is rendered as React elements rather than injected as raw HTML.

---

## Repository Structure

```text
PageGlance/
├── extension/
│   ├── src/
│   │   ├── components/
│   │   └── services/
│   ├── public/
│   ├── manifests/
│   │   ├── chrome.json
│   │   └── firefox.json
│   ├── scripts/
│   ├── package.json
│   └── vite.config.ts
├── backend/
│   ├── app/
│   │   ├── api/
│   │   ├── services/
│   │   ├── retrieval/
│   │   ├── ingestion/
│   │   └── database/
│   ├── alembic/
│   ├── evals/
│   ├── tests/
│   └── requirements.txt
├── deployment/
│   └── huggingface/
├── pageglance_backend/
├── Start_PageGlance.bat
├── .env.example
└── README.md
```

This is a high-level representation; consult the repository for the exact current module layout.

---

## Getting Started

### Prerequisites

- Python 3.10+
- Node.js and npm
- PostgreSQL with pgvector
- Groq API key
- Tesseract OCR for scanned-document processing

### 1. Clone the repository

```bash
git clone https://github.com/anshh-py/PageGlance.git
cd PageGlance
```

### 2. Configure the backend

On Windows:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\activate
pip install -e ".[dev]"
```

Copy the repository's `.env.example` to `.env` and configure the variables required by the backend. At minimum, configure the database connection and Groq API key. Refer to `.env.example` and the backend configuration for the exact variable names.

Never commit `.env` files, API keys, database passwords, or other secrets.

### 3. Run database migrations

From the backend directory, with the database configured:

```bash
alembic upgrade head
```

### 4. Start the backend

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The local API will be available at `http://127.0.0.1:8000`.

### 5. Install and build the extension

Open a separate terminal:

```bash
cd extension
npm install
```

For local backend development, configure the extension API URL using:

```text
VITE_PAGEGLANCE_API_URL=http://127.0.0.1:8000
```

Use the browser-specific scripts defined in `extension/package.json`:

```bash
# Firefox
npm run build:firefox
npm run pack:firefox
npm run verify:firefox

# Chrome
npm run build:chrome
npm run pack:chrome
npm run verify:chrome
```

### 6. Load the extension locally

**Chrome / Chromium**
1. Open `chrome://extensions`.
2. Enable Developer mode.
3. Select **Load unpacked**.
4. Select the generated Chrome build directory.

**Firefox**
1. Open `about:debugging#/runtime/this-firefox`.
2. Select **Load Temporary Add-on**.
3. Select the generated Firefox `manifest.json`.

---

## Deployment

The deployed architecture separates the browser extension, backend API, and persistent database.

| Component | Platform | Responsibility |
|---|---|---|
| Browser extension | Chrome / Firefox | User interface and webpage context |
| Backend API | Hugging Face Spaces | FastAPI service and RAG orchestration |
| Database | Neon PostgreSQL | Persistent document, chunk, and vector data |
| Vector search | pgvector | Semantic retrieval |
| Observability | LangSmith | Optional workflow tracing |

The Hugging Face Space uses a Gradio SDK bundle that mounts the FastAPI application through `gr.mount_gradio_app()`. The repository includes deployment material under `pageglance_backend/` and `deployment/huggingface/`.

Configure deployment secrets in the hosting environment. Common backend variables include:

| Variable | Purpose |
|---|---|
| `DATABASE_URL` | PostgreSQL connection string |
| `DATABASE_SSLMODE` | SSL mode when required by the database provider |
| `DATABASE_POOL_SIZE` | Database connection pool sizing |
| `DATABASE_MAX_OVERFLOW` | Maximum overflow connections |
| `DATABASE_POOL_RECYCLE` | Connection recycle interval |
| `GROQ_API_KEY` | Groq API credential |
| `GROQ_MODEL` | Generation model override |
| `PAGEGLANCE_EMBEDDING_PROVIDER` | Embedding provider configuration |
| `PAGEGLANCE_LOCAL_EMBEDDING_MODEL` | Local embedding model override |
| `PAGEGLANCE_TESSERACT_CMD` | Tesseract executable path |
| `PORT` | Hosting platform port |

See `pageglance_backend/README.md`, `deployment/huggingface/README.md`, and `.env.example` for deployment-specific instructions and the complete configuration.

---

## Engineering Milestones

The project was developed through ten engineering milestones covering ingestion, retrieval, security, compatibility, and release preparation.

| Milestone | Scope |
|---|---|
| M1 | Universal Content Model and ingestion interface |
| M2 | Website extraction |
| M3 | PDF processing engine |
| M4 | Unified document import |
| M5 | Image understanding and OCR |
| M6 | Video, audio, and media transcript ingestion |
| M7 | URL import and extraction fallback |
| M8 | Unified ingestion interface and processing states |
| M9 | Security, privacy, and compatibility hardening |
| M10 | Compatibility test suite and browser release |

**Reported completion: 10/10 planned milestones.**

The work focused on connecting source-specific extraction paths to a common ingestion contract, separating extraction from indexing, improving failure handling, preserving source metadata, strengthening ownership and URL protections, and preparing browser-specific release packages.

---

## Releases

| Browser | Distribution | Status |
|---|---|---|
| Firefox | [Mozilla Add-ons](https://addons.mozilla.org/en-GB/firefox/addon/pageglance/) | v0.1.1 published |
| Chrome | [GitHub Releases](https://github.com/anshh-py/PageGlance/releases) | v0.1.1 packaged for manual installation |

Chrome Web Store publication is not claimed. Chrome users can install the packaged build manually through Developer mode.

---

## Known Limitations

- Evaluation figures are from local runs and a limited evaluation dataset; they do not establish performance across all webpages, documents, or production workloads.
- The reported availability observation covers 14 days only and is not a long-term uptime guarantee.
- Groq API availability and rate limits can affect live generation and evaluation.
- OCR requires Tesseract to be installed and configured in the runtime.
- The local embedding model may need to be downloaded on first use, adding cold-start time.
- PostgreSQL and pgvector must be available and migrated for retrieval workflows.
- Production database backup, migration, and live end-to-end verification require access to the production database and hosting credentials.
- Chrome distribution is currently through a manually installable package, not the Chrome Web Store.

---

## Connect

- GitHub: [@anshh-py](https://github.com/anshh-py)
- Project repository: [PageGlance](https://github.com/anshh-py/PageGlance)

<p align="center">
  <strong>PageGlance — Understand more. Search less. Ask better questions.</strong>
</p>
