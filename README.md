# GitHub Repo Onboarding & Bug Locator

An AI-powered developer onboarding and root-cause debugging assistant built with **Streamlit**, **LangChain Text Splitters**, **Google Gemini Embeddings (`gemini-embedding-001`)**, **FAISS**, and **Groq**.

## Key Features
- **Zero-Clone GitHub Ingestion:** Fetches recursive file trees in a single REST API call and downloads raw source files concurrently via `raw.githubusercontent.com`, filtering out lockfiles, build artifacts, and binaries.
- **AST/Syntax-Aware Code Chunking:** Splits code along class and function boundaries using `RecursiveCharacterTextSplitter.from_language` while tracking exact `start_line` and `end_line` offsets.
- **In-Memory FAISS Vector Search:** Stores L2-normalized 768-dimensional Gemini embeddings inside `st.session_state` with query caching and explicit garbage collection for a lightweight memory footprint.
- **Three Specialized Reasoning Modes:**
  1. **Architecture & Onboarding:** Generates a structured summary, tech-stack breakdown, entry-point execution flow, and module map.
  2. **Grounded Codebase Q&A:** Multi-turn chat with strict anti-hallucination guardrails and inline `[file_path: start_line-end_line]` citations.
  3. **Bug & Stack-Trace Locator:** Extracts file paths, function symbols, and exception types from raw stack traces to pinpoint root causes and propose unified `diff` patches.

## Local Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add GEMINI_API_KEY and GROQ_API_KEY in .env
streamlit run app.py