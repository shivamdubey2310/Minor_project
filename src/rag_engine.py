import os
import re
import time
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Optional
import faiss
import numpy as np
from google import genai
from google.genai import types
from groq import Groq
from src.code_chunker import CodeChunk
from src.github_loader import FetchedRepoFile, RepoIngestionPayload

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 768
EMBED_BATCH_SIZE = 45
MAX_INDEXED_CHUNKS = 45

PREFERRED_GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-120b",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "qwen/qwen3-32b",
    "moonshotai/kimi-k2-instruct",
    "openai/gpt-oss-20b",
    "llama-3.1-8b-instant",
]

EXCLUDED_MODEL_KEYWORDS = ("whisper", "guard", "allam", "tts", "playai", "distil")


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: CodeChunk
    score: float


class CodeVectorStore:
    """In-memory FAISS cosine-similarity index backed by Gemini embeddings."""

    def __init__(self, chunks: list[CodeChunk], index: faiss.IndexFlatIP) -> None:
        self.chunks = chunks
        self.index = index
        self._query_cache: dict[str, np.ndarray] = {}

    @property
    def total_vectors(self) -> int:
        return self.index.ntotal

    @classmethod
    def build_from_chunks(
        cls,
        chunks: list[CodeChunk],
        gemini_api_key: Optional[str] = None,
    ) -> "CodeVectorStore":
        if not chunks:
            raise ValueError("Cannot build vector store from an empty chunk list.")

        api_key = (gemini_api_key or os.getenv("GEMINI_API_KEY") or "").strip()
        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing. Set it in .env or Streamlit Secrets.")

        selected_chunks = chunks[:MAX_INDEXED_CHUNKS]
        client = genai.Client(api_key=api_key)
        all_vectors: list[list[float]] = []

        texts_to_embed = [
            f"File: {c.file_path} (Lines {c.start_line}-{c.end_line})\n{c.content}"
            for c in selected_chunks
        ]

        for start in range(0, len(texts_to_embed), EMBED_BATCH_SIZE):
            batch = texts_to_embed[start : start + EMBED_BATCH_SIZE]
            batch_embeddings = _embed_with_retry(
                client=client,
                contents=batch,
                task_type="RETRIEVAL_DOCUMENT",
            )
            all_vectors.extend(batch_embeddings)

        matrix = np.ascontiguousarray(all_vectors, dtype="float32")
        faiss.normalize_L2(matrix)

        index = faiss.IndexFlatIP(EMBEDDING_DIM)
        index.add(matrix)

        return cls(chunks=selected_chunks, index=index)

    def search(
        self,
        query: str,
        top_k: int = 6,
        gemini_api_key: Optional[str] = None,
        min_score: float = 0.25,
    ) -> list[RetrievedChunk]:
        if not query.strip() or self.index.ntotal == 0:
            return []

        cache_key = query.strip()
        if cache_key in self._query_cache:
            q_mat = self._query_cache[cache_key]
        else:
            api_key = (gemini_api_key or os.getenv("GEMINI_API_KEY") or "").strip()
            client = genai.Client(api_key=api_key)
            query_vecs = _embed_with_retry(
                client=client,
                contents=[cache_key],
                task_type="RETRIEVAL_QUERY",
            )
            q_mat = np.ascontiguousarray(query_vecs, dtype="float32")
            faiss.normalize_L2(q_mat)
            self._query_cache[cache_key] = q_mat

        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(q_mat, k)

        results: list[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or float(score) < min_score:
                continue
            results.append(RetrievedChunk(chunk=self.chunks[int(idx)], score=float(score)))

        return results


def _extract_retry_seconds(error_text: str, default_wait: float = 62.0) -> float:
    match = re.search(r"retry in\s+(\d+(?:\.\d+)?)s", error_text, re.IGNORECASE)
    if match:
        return float(match.group(1)) + 1.5
    return default_wait


def _embed_with_retry(
    client: genai.Client,
    contents: list[str],
    task_type: str,
    max_retries: int = 4,
) -> list[list[float]]:
    config = types.EmbedContentConfig(
        task_type=task_type,
        output_dimensionality=EMBEDDING_DIM,
    )

    for attempt in range(max_retries):
        try:
            response = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=contents,
                config=config,
            )
            return [emb.values for emb in response.embeddings]
        except Exception as exc:
            err_msg = str(exc)
            is_rate_limit = (
                "429" in err_msg
                or "RESOURCE_EXHAUSTED" in err_msg
                or "quota" in err_msg.lower()
            )
            if is_rate_limit and attempt < max_retries - 1:
                wait_sec = _extract_retry_seconds(err_msg)
                print(f"[Gemini Rate Limit] Waiting {wait_sec:.1f}s for quota window reset...")
                time.sleep(wait_sec)
                continue
            raise


def _get_groq_client_and_model(groq_api_key: Optional[str] = None) -> tuple[Groq, str]:
    api_key = (groq_api_key or os.getenv("GROQ_API_KEY") or "").strip()
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing. Set it in .env or Streamlit Secrets.")

    client = Groq(api_key=api_key)
    available_ids = {
        m.id
        for m in client.models.list().data
        if getattr(m, "active", True)
        and not any(bad in m.id.lower() for bad in EXCLUDED_MODEL_KEYWORDS)
    }

    for candidate in PREFERRED_GROQ_MODELS:
        if candidate in available_ids:
            return client, candidate

    if available_ids:
        return client, sorted(available_ids)[0]

    raise RuntimeError("No active chat models available on this Groq API key.")


def _select_onboarding_files(files: list[FetchedRepoFile], max_chars: int = 14000) -> str:
    priority_names = {
        "readme.md",
        "pyproject.toml",
        "requirements.txt",
        "package.json",
        "dockerfile",
        "docker-compose.yml",
        "docker-compose.yaml",
        "makefile",
        "main.py",
        "app.py",
        "server.py",
        "index.js",
        "index.ts",
        "main.go",
        "main.rs",
    }

    ranked = sorted(
        files,
        key=lambda f: (
            0 if PurePosixPath(f.file_path).name.lower() in priority_names else 1,
            len(PurePosixPath(f.file_path).parts),
            f.file_path,
        ),
    )

    sections: list[str] = []
    used_chars = 0

    for repo_file in ranked:
        if used_chars >= max_chars:
            break
        remaining = max_chars - used_chars
        snippet = repo_file.content[: min(len(repo_file.content), 3500, remaining)]
        block = f"--- FILE: {repo_file.file_path} ({repo_file.language}) ---\n{snippet}\n"
        sections.append(block)
        used_chars += len(block)

    return "\n".join(sections)


def generate_onboarding_overview(
    payload: RepoIngestionPayload,
    groq_api_key: Optional[str] = None,
) -> str:
    """Mode A: Generate a structured architecture, tech-stack, and entry-point guide via Groq."""
    client, model_id = _get_groq_client_and_model(groq_api_key)

    indexed_paths = "\n".join(f"- {f.file_path}" for f in payload.files)
    key_file_excerpts = _select_onboarding_files(payload.files)

    system_prompt = (
        "You are a Principal Software Architect onboarding a developer onto an unfamiliar repository. "
        "Rely strictly on the provided file tree and source excerpts. Do not invent files, endpoints, "
        "or libraries not present in the context. Format your output cleanly in Markdown with these exact sections:\n"
        "### 1. Project Purpose & High-Level Summary\n"
        "### 2. Core Tech Stack & Dependencies\n"
        "### 3. Entry Points & Execution Flow\n"
        "### 4. Key Directory & Module Map\n"
        "Cite exact file paths in backticks (e.g., `src/app.py`)."
    )

    user_prompt = (
        f"Repository: {payload.repo_full_name} (branch: {payload.default_branch})\n"
        f"Total Indexed Source Files: {len(payload.files)}\n\n"
        f"=== INDEXED FILE PATHS ===\n{indexed_paths}\n\n"
        f"=== KEY FILE EXCERPTS ===\n{key_file_excerpts}"
    )

    completion = client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=4096,
    )

    return (completion.choices[0].message.content or "").strip() or "Unable to generate onboarding summary."


@dataclass(frozen=True)
class QAResponse:
    answer: str
    sources: list[RetrievedChunk]
    model_used: str


def _format_retrieved_context(retrieved: list[RetrievedChunk]) -> str:
    if not retrieved:
        return "NO MATCHING CODE CHUNKS FOUND."

    blocks: list[str] = []
    for idx, item in enumerate(retrieved, start=1):
        c = item.chunk
        header = (
            f"[Source {idx}] File: {c.file_path} | "
            f"Lines: {c.start_line}-{c.end_line} | Language: {c.language}"
        )
        blocks.append(f"{header}\n```{c.language}\n{c.content}\n```")

    return "\n\n".join(blocks)


def answer_codebase_question(
    question: str,
    vector_store: CodeVectorStore,
    repo_name: str,
    chat_history: Optional[list[dict[str, str]]] = None,
    gemini_api_key: Optional[str] = None,
    groq_api_key: Optional[str] = None,
    top_k: int = 6,
) -> QAResponse:
    """Mode B: Answer codebase questions strictly grounded in top-k retrieved FAISS chunks."""
    if not question.strip():
        raise ValueError("Question cannot be empty.")

    retrieved = vector_store.search(
        query=question,
        top_k=top_k,
        gemini_api_key=gemini_api_key,
        min_score=0.25,
    )

    client, model_id = _get_groq_client_and_model(groq_api_key)

    if not retrieved:
        return QAResponse(
            answer="Not found in the indexed files.",
            sources=[],
            model_used=model_id,
        )

    formatted_context = _format_retrieved_context(retrieved)

    system_prompt = (
        f"You are a Senior Staff Engineer answering questions about the `{repo_name}` repository. "
        "Follow these strict grounding rules:\n"
        "1. Answer EXCLUSIVELY using the retrieved code chunks provided below.\n"
        "2. Every technical claim, function reference, or behavior MUST include an inline citation "
        "in the exact format `[file_path: start_line-end_line]` (for example, `[src/flask/app.py: 852-926]`).\n"
        "3. If the answer or referenced symbol is NOT present in the retrieved chunks, reply ONLY with: "
        "\"Not found in the indexed files.\" Do not guess or rely on outside knowledge.\n"
        "4. Keep explanations clear, concise, and backed by short inline code references where helpful."
    )

    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]

    if chat_history:
        for msg in chat_history[-4:]:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role in {"user", "assistant"} and content.strip():
                messages.append({"role": role, "content": content})

    user_prompt = (
        f"=== RETRIEVED CODE CONTEXT ===\n{formatted_context}\n\n"
        f"=== DEVELOPER QUESTION ===\n{question}"
    )
    messages.append({"role": "user", "content": user_prompt})

    completion = client.chat.completions.create(
        model=model_id,
        messages=messages,
        temperature=0.1,
        max_tokens=4096,
    )

    answer_text = (completion.choices[0].message.content or "").strip()
    if not answer_text:
        answer_text = "Not found in the indexed files."

    return QAResponse(
        answer=answer_text,
        sources=retrieved,
        model_used=model_id,
    )


@dataclass(frozen=True)
class BugDiagnosis:
    report_markdown: str
    extracted_signals: list[str]
    sources: list[RetrievedChunk]
    model_used: str


def _extract_traceback_signals(traceback_text: str) -> tuple[list[str], list[str], str]:
    py_files = re.findall(r'File\s+"([^"]+)"', traceback_text)
    py_funcs = re.findall(r",\s+line\s+\d+,\s+in\s+([A-Za-z_][A-Za-z0-9_]*)", traceback_text)

    generic_files = re.findall(
        r"([A-Za-z0-9_./\\-]+\.(?:py|js|jsx|ts|tsx|java|go|rs|cpp|c))(?::\d+)?",
        traceback_text,
    )
    js_funcs = re.findall(r"\bat\s+([A-Za-z0-9_.$]+)\s+\(", traceback_text)

    error_lines = [
        line.strip()
        for line in traceback_text.splitlines()
        if re.search(
            r"(?:Error|Exception|Panic|Traceback|FATAL|Unhandled|TypeError|ValueError|KeyError|AttributeError)",
            line,
        )
    ]

    normalized_paths: list[str] = []
    for raw_p in py_files + generic_files:
        clean_p = raw_p.replace("\\", "/").strip()
        parts = [p for p in clean_p.split("/") if p and p not in {".", ".."}]
        if parts:
            tail = "/".join(parts[-3:])
            if tail not in normalized_paths:
                normalized_paths.append(tail)

    symbols: list[str] = []
    for sym in py_funcs + js_funcs:
        if sym not in {"<module>", "<lambda>"} and sym not in symbols:
            symbols.append(sym)

    signals_summary = normalized_paths[:4] + symbols[:4]
    headline = error_lines[-1] if error_lines else traceback_text.strip().splitlines()[-1]
    clean_query = f"{headline} {' '.join(symbols[:5])} {' '.join(normalized_paths[:3])}".strip()

    return normalized_paths, signals_summary, clean_query[:800]


def _hybrid_bug_retrieval(
    traceback_text: str,
    vector_store: CodeVectorStore,
    gemini_api_key: Optional[str] = None,
    top_k: int = 6,
) -> tuple[list[RetrievedChunk], list[str]]:
    file_tails, signals, clean_query = _extract_traceback_signals(traceback_text)

    merged: dict[str, RetrievedChunk] = {}

    for chunk in vector_store.chunks:
        for tail in file_tails:
            if chunk.file_path.endswith(tail) or tail.endswith(chunk.file_path):
                merged[chunk.chunk_id] = RetrievedChunk(chunk=chunk, score=0.99)
                break

    semantic_hits = vector_store.search(
        query=clean_query,
        top_k=top_k,
        gemini_api_key=gemini_api_key,
        min_score=0.22,
    )
    for hit in semantic_hits:
        if hit.chunk.chunk_id not in merged:
            merged[hit.chunk.chunk_id] = hit

    ranked = sorted(merged.values(), key=lambda r: r.score, reverse=True)[:top_k]
    return ranked, signals


def locate_bug_from_traceback(
    traceback_text: str,
    vector_store: CodeVectorStore,
    repo_name: str,
    gemini_api_key: Optional[str] = None,
    groq_api_key: Optional[str] = None,
) -> BugDiagnosis:
    """Mode C: Trace a stack trace/error log to exact repository lines and generate a diff patch."""
    if not traceback_text.strip():
        raise ValueError("Please paste an error log or stack trace.")

    retrieved, signals = _hybrid_bug_retrieval(
        traceback_text=traceback_text,
        vector_store=vector_store,
        gemini_api_key=gemini_api_key,
        top_k=6,
    )

    client, model_id = _get_groq_client_and_model(groq_api_key)

    if not retrieved:
        return BugDiagnosis(
            report_markdown="No matching source files from this stack trace were found in the indexed repository.",
            extracted_signals=signals,
            sources=[],
            model_used=model_id,
        )

    formatted_context = _format_retrieved_context(retrieved)

    system_prompt = (
        f"You are a Principal Debugging Engineer analyzing a failure in `{repo_name}`. "
        "Rely strictly on the provided retrieved code chunks and the user's stack trace. "
        "Do not invent functions, variables, or files absent from the context. "
        "Structure your response in Markdown with these exact 3 sections:\n"
        "### 1. Suspected Root Cause\n"
        "- Identify the exact file, function, and line range `[file_path: start_line-end_line]` where the bug originates and explain why it fails.\n"
        "### 2. Execution Path\n"
        "- Trace the step-by-step call chain leading to the crash using `[file_path: start_line-end_line]` citations.\n"
        "### 3. Suggested Fix\n"
        "- Provide a minimal, concrete `diff` block showing the exact code change needed to fix the issue safely."
    )

    user_prompt = (
        f"=== ERROR LOG / STACK TRACE ===\n{traceback_text.strip()}\n\n"
        f"=== RETRIEVED REPOSITORY CODE ===\n{formatted_context}"
    )

    completion = client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
        max_tokens=4096,
    )

    report = (completion.choices[0].message.content or "").strip()
    if not report:
        report = "Model returned an empty response. Please try again."

    return BugDiagnosis(
        report_markdown=report,
        extracted_signals=signals,
        sources=retrieved,
        model_used=model_id,
    )