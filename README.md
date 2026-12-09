# GitHub Repo Onboarding & Bug Locator

> Try it now : https://shivamdubey2310-minor-project-app-zkhywo.streamlit.app/

An AI-powered developer onboarding and root-cause debugging assistant built with **Streamlit**, **LangChain Text Splitters**, **Google Gemini Embeddings (`gemini-embedding-001`)**, **FAISS**, and **Groq**.

Designed to run completely free within Streamlit Community Cloud's strict memory limits, this application ingests public GitHub repositories in memory without cloning to disk, indexes syntax-aware code chunks with exact line numbers, and provides grounded architectural overviews, multi-turn Q&A, and automated stack-trace root-cause diagnosis.

---

## Table of Contents
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Local Installation & Setup](#local-installation--setup)
- [Usage Guide](#usage-guide)
- [Memory & Rate-Limit Optimizations](#memory--rate-limit-optimizations)
- [Cloud Deployment (Streamlit Community Cloud)](#cloud-deployment-streamlit-community-cloud)

---

## Key Features

1. **Zero-Clone GitHub Ingestion (`src/github_loader.py`)**
   - Dynamically detects the repository's default branch (`main`, `master`, etc.) and pulls the full recursive file tree in a single REST API request.
   - Filters out lockfiles (`package-lock.json`, `poetry.lock`, `yarn.lock`), dependency folders (`node_modules/`, `.venv/`, `dist/`), binaries, and files larger than `100 KB`.
   - Prioritizes high-signal files (`README.md`, manifests, entry points, and `src/`/`app/` modules) up to a 75-file cap, downloading raw text concurrently via `raw.githubusercontent.com` using `httpx.AsyncClient` and `asyncio.Semaphore`.

2. **AST/Syntax-Aware Code Chunking (`src/code_chunker.py`)**
   - Maps file extensions (`.py`, `.js`, `.jsx`, `.ts`, `.tsx`, `.java`, `.cpp`, `.c`, `.go`, `.rs`, `.md`) to LangChain's `Language` enum (`RecursiveCharacterTextSplitter.from_language`) so functions and classes stay intact.
   - Computes exact 1-indexed `start_line` and `end_line` offsets for every chunk so every LLM claim maps back to verifiable source lines.

3. **In-Memory FAISS Vector Store (`src/rag_engine.py`)**
   - Generates 768-dimensional L2-normalized embeddings via Google's `gemini-embedding-001` model (`task_type="RETRIEVAL_DOCUMENT"` and `"RETRIEVAL_QUERY"`).
   - Stores vectors in an in-memory `faiss.IndexFlatIP` cosine-similarity index inside `st.session_state` with query vector caching to eliminate duplicate API calls.

4. **Three Specialized Reasoning Modes**
   - **Mode A — Architecture & Onboarding:** Inspects high-signal manifests, READMEs, and entry points to generate a structured 4-part system overview, dependency breakdown, execution flow, and directory map.
   - **Mode B — Grounded Codebase Q&A:** Multi-turn chat interface (`top_k=6`) enforced by strict anti-hallucination system prompts requiring inline `[file_path: start_line-end_line]` citations—or explicitly replying `"Not found in the indexed files."` when a symbol is absent.
   - **Mode C — Bug & Stack-Trace Locator:** Extracts file paths, function names, and exception types from raw Python/JS/Go/Java tracebacks via regex, combines exact file-path matching with semantic FAISS retrieval, and outputs a **Suspected Root Cause**, **Execution Path**, and unified **`diff` patch**.

---

## System Architecture

```text
GitHub Repository URL
        │
        ▼
[1. GitHub Loader] ──► Single REST Tree Call + Async raw.githubusercontent.com Fetch
        │               (Filters lockfiles/assets, prioritizes top 75 files <= 100 KB)
        ▼
[2. Code Chunker]  ──► LangChain Language-Aware Splitter + Exact Line Tracking
        │               (Preserves function/class boundaries + start_line/end_line)
        ▼
[3. Vector Index]  ──► Gemini Embeddings (gemini-embedding-001, 768-d) ──► In-Memory FAISS
        │               (Cached in st.session_state; raw file buffers freed via gc.collect())
        ▼
[4. Groq Reasoning]
   ├── Tab 1: Onboarding & Architecture Overview
   ├── Tab 2: Grounded Multi-Turn Codebase Q&A + Expandable Source Drawers
   └── Tab 3: Hybrid Stack-Trace Bug Locator + Unified Diff Generator

```

---

## Tech Stack

| Layer | Technology | Role |
| --- | --- | --- |
| **Frontend & Hosting** | Streamlit (`>=1.40.0`) | Interactive multi-tab UI, `st.status()` progress tracking, and `st.session_state` caching |
| **GitHub Ingestion** | `httpx` + `asyncio` | Concurrent raw file retrieval bypassing core REST API rate limits |
| **Code Parsing** | `langchain-text-splitters` | Language-specific AST/syntax boundary splitting with character offset tracking |
| **Embeddings** | `google-genai` (`gemini-embedding-001`) | 768-dimensional Matryoshka embeddings with `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` task types |
| **Vector Search** | `faiss-cpu` + `numpy` | Lightweight, zero-disk in-memory cosine similarity search (`IndexFlatIP`) |
| **LLM Reasoning** | `groq` | High-speed inference for architectural synthesis, grounded Q&A, and diff generation |

---

## Project Structure

```text
github-repo-locator/
├── .streamlit/
│   └── config.toml          # Headless server config & disabled file-watcher for low RAM
├── src/
│   ├── __init__.py
│   ├── github_loader.py     # URL parser, noise filter, priority scorer & async raw downloader
│   ├── code_chunker.py      # Syntax-aware splitter & 1-indexed line-number tracker
│   └── rag_engine.py        # Gemini embedder, FAISS index, hybrid bug retriever & Groq chains
├── app.py                   # Streamlit UI, sidebar controls, session caching & 3-tab workspace
├── requirements.txt         # Pinned lightweight dependencies
├── .env.example             # Template for local environment variables
├── .gitignore
└── README.md

```

---

## Local Installation & Setup

### 1. Clone the Repository & Create a Virtual Environment

```bash
git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
cd <your-repo-name>

python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt

```

### 2. Configure API Keys

Copy `.env.example` to `.env` and add your free-tier API keys:

```bash
cp .env.example .env

```

Edit `.env`:

```env
GEMINI_API_KEY=your_google_gemini_api_key
GROQ_API_KEY=your_groq_api_key
GITHUB_TOKEN=optional_github_personal_access_token

```

* **Google Gemini API Key:** Obtain from [Google AI Studio](https://aistudio.google.com/).
* **Groq API Key:** Obtain from [Groq Console](https://console.groq.com/).
* **GitHub PAT (Optional):** Increases GitHub API quota from `60` to `5,000` requests/hour.

### 3. Run the Application

```bash
streamlit run app.py

```

Open `http://localhost:8501` in your browser.

---

## Usage Guide

1. **Index a Repository:** Paste any public GitHub URL (e.g., `https://github.com/pallets/flask` or `tiangolo/fastapi`) into the sidebar and click **Index Repository**.
2. **Explore Architecture (Tab 1):** Review the generated project purpose, dependency table, entry-point execution flow, and searchable file tree.
3. **Ask the Codebase (Tab 2):** Ask implementation questions in natural language. Expand **Retrieved Source Context** beneath any answer to inspect the exact syntax-highlighted chunks and line numbers used.
4. **Trace Bugs (Tab 3):** Paste a full runtime traceback or error log and click **Locate Bug & Generate Fix** to view extracted trace signals, root-cause analysis, call path, and a unified `diff` patch.

---

## Memory & Rate-Limit Optimizations

* **Zero Disk Footprint:** Files are streamed directly into memory and deleted (`del payload, chunks; gc.collect()`) immediately after the FAISS index is built, keeping peak Python memory under **70 MB**.
* **Quota-Safe Batch Embedding:** Chunks are sized (`3,200` chars) and capped (`45` high-priority chunks) so an entire repository indexes in a single API batch (~2–3 seconds) well within Gemini's free-tier per-minute request quota, with automatic `retryDelay` backoff if throttled.
* **Session-State Caching:** Switching tabs, asking follow-up questions, or analyzing multiple stack traces reuses the cached `CodeVectorStore` without re-fetching GitHub or re-computing embeddings.
* **Server-Side Secret Isolation:** Server secrets are never pre-populated into browser input fields, ensuring visitor HTML never exposes configured API tokens.

---

## Cloud Deployment (Streamlit Community Cloud)

1. Push this repository to a public GitHub repository (ensure `.env` is excluded by `.gitignore`).
2. Visit [share.streamlit.io](https://share.streamlit.io/), click **Create app**, and select your repository and `app.py`.
3. Under **Advanced settings**, select **Python 3.12** and add your secrets in TOML format:
```toml
GEMINI_API_KEY = "your_google_gemini_api_key"
GROQ_API_KEY = "your_groq_api_key"
GITHUB_TOKEN = "optional_read_only_github_pat"

```


4. Click **Deploy**.