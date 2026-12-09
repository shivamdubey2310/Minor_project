import gc
import os
from collections import Counter
from typing import Optional
import streamlit as st
from dotenv import load_dotenv
from src.code_chunker import chunk_repository
from src.github_loader import ingest_github_repo, parse_github_url
from src.rag_engine import (
    BugDiagnosis,
    CodeVectorStore,
    RetrievedChunk,
    answer_codebase_question,
    generate_onboarding_overview,
    locate_bug_from_traceback,
)

load_dotenv()

st.set_page_config(
    page_title="GitHub Repo Onboarding & Bug Locator",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _get_secret_or_env(key: str) -> str:
    """Safely read API keys from Streamlit Cloud secrets or local environment variables."""
    env_val = os.getenv(key, "").strip()
    if env_val:
        return env_val
    try:
        return str(st.secrets.get(key, "")).strip()
    except Exception:
        return ""


def _init_session_state() -> None:
    defaults = {
        "indexed_repo_key": None,
        "repo_meta": None,
        "vector_store": None,
        "onboarding_md": "",
        "chat_messages": [],
        "last_diagnosis": None,
        "traceback_draft": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _render_source_drawer(sources: list[RetrievedChunk], label: str = "Retrieved Source Context") -> None:
    """Render an expandable drawer showing exact file paths, line ranges, and syntax-highlighted code."""
    if not sources:
        return

    with st.expander(f"{label} ({len(sources)} chunks)", expanded=False):
        for idx, item in enumerate(sources, start=1):
            c = item.chunk
            st.markdown(
                f"**{idx}. `{c.file_path}`** — Lines `{c.start_line}–{c.end_line}` "
                f"*(similarity: `{item.score:.3f}`)*"
            )
            st.code(c.content, language=c.language if c.language != "text" else None, line_numbers=False)


def _run_indexing_pipeline(
    repo_url: str,
    github_token: Optional[str],
    gemini_key: str,
    groq_key: str,
) -> None:
    """Ingest, chunk, embed, and generate onboarding overview—then free raw file buffers."""
    owner, repo = parse_github_url(repo_url)
    normalized_key = f"{owner}/{repo}".lower()

    with st.status(f"Indexing `{owner}/{repo}`...", expanded=True) as status:
        st.write("1/4 Fetching repository file tree & source files via GitHub API...")
        payload = ingest_github_repo(
            repo_url=repo_url,
            github_token=github_token or None,
        )
        if not payload.files:
            raise ValueError("No supported source code files found in this repository.")

        st.write(f"2/4 Splitting {len(payload.files)} files along AST/syntax boundaries...")
        chunks = chunk_repository(payload)
        if not chunks:
            raise ValueError("Repository files did not yield any indexable code chunks.")

        st.write("3/4 Generating Gemini embeddings & building in-memory FAISS index...")
        vector_store = CodeVectorStore.build_from_chunks(
            chunks=chunks,
            gemini_api_key=gemini_key,
        )

        st.write("4/4 Synthesizing repository architecture & onboarding summary...")
        onboarding_md = generate_onboarding_overview(
            payload=payload,
            groq_api_key=groq_key,
        )

        lang_counts = Counter(
            f.language for f in payload.files if f.language not in {"markdown", "text", "json", "yaml", "toml"}
        )
        top_languages = [lang for lang, _ in lang_counts.most_common(3)]
        file_tree_paths = [f.file_path for f in payload.files]

        st.session_state["indexed_repo_key"] = normalized_key
        st.session_state["repo_meta"] = {
            "repo_full_name": payload.repo_full_name,
            "default_branch": payload.default_branch,
            "files_indexed": len(payload.files),
            "total_candidates": payload.total_filtered_candidates,
            "truncated": payload.truncated,
            "total_chunks": len(chunks),
            "vectors_indexed": vector_store.total_vectors,
            "top_languages": top_languages or ["N/A"],
            "file_paths": file_tree_paths,
        }
        st.session_state["vector_store"] = vector_store
        st.session_state["onboarding_md"] = onboarding_md
        st.session_state["chat_messages"] = []
        st.session_state["last_diagnosis"] = None
        st.session_state["traceback_draft"] = ""

        del payload
        del chunks
        gc.collect()

        status.update(
            label=f"Indexed `{owner}/{repo}` ({vector_store.total_vectors} vectors ready)",
            state="complete",
            expanded=False,
        )


def render_sidebar() -> tuple[str, str]:
    with st.sidebar:
        st.header("Repository Setup")

        repo_url = st.text_input(
            "GitHub Repository URL",
            placeholder="https://github.com/pallets/flask",
            help="Supports full HTTPS URLs, .git URLs, or owner/repo shorthand.",
        )

        # Keep value="" so server secrets are NEVER rendered into visitor HTML
        github_pat_input = st.text_input(
            "GitHub PAT (Optional)",
            type="password",
            value="",
            placeholder="Uses server token if configured",
            help="Boosts GitHub API quota from 60 to 5,000 requests/hour.",
        )

        with st.expander("API Keys Override (Optional)", expanded=False):
            gemini_input = st.text_input(
                "Gemini API Key",
                type="password",
                value="",
                placeholder="Uses server key if configured",
            )
            groq_input = st.text_input(
                "Groq API Key",
                type="password",
                value="",
                placeholder="Uses server key if configured",
            )

        # Resolve effective keys server-side (user override takes priority over server secrets)
        effective_github_pat = github_pat_input.strip() or _get_secret_or_env("GITHUB_TOKEN")
        effective_gemini_key = gemini_input.strip() or _get_secret_or_env("GEMINI_API_KEY")
        effective_groq_key = groq_input.strip() or _get_secret_or_env("GROQ_API_KEY")

        index_clicked = st.button("Index Repository", type="primary", use_container_width=True)

        if index_clicked:
            if not repo_url.strip():
                st.error("Please enter a GitHub repository URL.")
            elif not effective_gemini_key or not effective_groq_key:
                st.error("Both GEMINI_API_KEY and GROQ_API_KEY are required.")
            else:
                try:
                    _run_indexing_pipeline(
                        repo_url=repo_url.strip(),
                        github_token=effective_github_pat,
                        gemini_key=effective_gemini_key,
                        groq_key=effective_groq_key,
                    )
                except Exception as exc:
                    st.error(f"Indexing failed: {exc}")
        meta = st.session_state.get("repo_meta")
        if meta:
            st.divider()
            st.subheader("Indexed Metrics")
            st.caption(f"**Repo:** `{meta['repo_full_name']}` (`{meta['default_branch']}`)")

            col1, col2 = st.columns(2)
            col1.metric("Files Indexed", meta["files_indexed"])
            col2.metric("FAISS Vectors", meta["vectors_indexed"])

            st.caption(f"**Top Languages:** {', '.join(meta['top_languages'])}")
            if meta["truncated"]:
                st.info(
                    f"Prioritized top {meta['files_indexed']} of {meta['total_candidates']} "
                    "matching source files to stay fast and lightweight."
                )

    return effective_gemini_key, effective_groq_key


def render_onboarding_tab(meta: dict) -> None:
    st.markdown(st.session_state["onboarding_md"])

    st.divider()
    with st.expander(f"Indexed File Tree ({meta['files_indexed']} prioritized files)", expanded=False):
        filter_text = st.text_input(
            "Filter file paths",
            placeholder="e.g. app.py or src/",
            key="file_tree_filter",
        )
        paths = meta["file_paths"]
        if filter_text.strip():
            q = filter_text.strip().lower()
            paths = [p for p in paths if q in p.lower()]

        st.code("\n".join(paths) if paths else "No matching files.", language="text")


def render_qa_tab(meta: dict, vector_store: CodeVectorStore, gemini_key: str, groq_key: str) -> None:
    st.caption(
        f"Ask architectural or implementation questions about `{meta['repo_full_name']}`. "
        "Answers are strictly grounded in retrieved chunks with exact line citations."
    )

    # Render conversation history
    for msg in st.session_state["chat_messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                _render_source_drawer(msg["sources"])

    user_question = st.chat_input(f"Ask a question about {meta['repo_full_name']}...")
    if user_question:
        st.session_state["chat_messages"].append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Searching FAISS index & reasoning..."):
                try:
                    qa_result = answer_codebase_question(
                        question=user_question,
                        vector_store=vector_store,
                        repo_name=meta["repo_full_name"],
                        chat_history=st.session_state["chat_messages"][:-1],
                        gemini_api_key=gemini_key,
                        groq_api_key=groq_key,
                        top_k=6,
                    )
                    st.markdown(qa_result.answer)
                    _render_source_drawer(qa_result.sources)

                    st.session_state["chat_messages"].append(
                        {
                            "role": "assistant",
                            "content": qa_result.answer,
                            "sources": qa_result.sources,
                        }
                    )
                except Exception as exc:
                    st.error(f"Query failed: {exc}")


def render_bug_locator_tab(meta: dict, vector_store: CodeVectorStore, gemini_key: str, groq_key: str) -> None:
    st.caption(
        "Paste a Python traceback, Node.js error stack, or runtime log. "
        "Hybrid retrieval matches file paths, function symbols, and semantic context to pinpoint the root cause."
    )

    col_left, col_right = st.columns([3, 1])
    with col_right:
        if st.button("Load Sample Traceback", use_container_width=True):
            sample_file = meta["file_paths"][0] if meta["file_paths"] else "src/main.py"
            st.session_state["traceback_draft"] = (
                f'Traceback (most recent call last):\n'
                f'  File "/app/{sample_file}", line 42, in handle_request\n'
                f'    result = process_payload(request.json)\n'
                f"AttributeError: 'NoneType' object has no attribute 'get'"
            )

    traceback_input = st.text_area(
        "Error Log / Stack Trace",
        key="traceback_draft",
        height=180,
        placeholder="Paste full traceback or error log here...",
    )

    analyze_clicked = st.button("Locate Bug & Generate Fix", type="primary")
    if analyze_clicked:
        if not traceback_input.strip():
            st.warning("Please paste a stack trace or error log before running analysis.")
        else:
            with st.spinner("Extracting stack-trace signals & tracing root cause..."):
                try:
                    diagnosis = locate_bug_from_traceback(
                        traceback_text=traceback_input,
                        vector_store=vector_store,
                        repo_name=meta["repo_full_name"],
                        gemini_api_key=gemini_key,
                        groq_api_key=groq_key,
                    )
                    st.session_state["last_diagnosis"] = diagnosis
                except Exception as exc:
                    st.error(f"Bug analysis failed: {exc}")

    diagnosis: Optional[BugDiagnosis] = st.session_state.get("last_diagnosis")
    if diagnosis:
        st.divider()
        if diagnosis.extracted_signals:
            signals_badges = " ".join(f"`{sig}`" for sig in diagnosis.extracted_signals)
            st.markdown(f"**Extracted Trace Signals:** {signals_badges}")

        st.markdown(diagnosis.report_markdown)
        _render_source_drawer(diagnosis.sources, label="Matched Source Code Context")


def main() -> None:
    _init_session_state()
    gemini_key, groq_key = render_sidebar()

    st.title("GitHub Repo Onboarding & Bug Locator")
    st.caption(
        "AST-aware code chunking + Gemini embeddings + FAISS in-memory search + Groq reasoning"
    )

    meta = st.session_state.get("repo_meta")
    vector_store: Optional[CodeVectorStore] = st.session_state.get("vector_store")

    if not meta or vector_store is None:
        st.info("Enter a public GitHub repository URL in the sidebar and click **Index Repository** to begin.")
        return

    tab1, tab2, tab3 = st.tabs(
        [
            "Architecture & Onboarding",
            "Ask the Codebase",
            "Bug & Stack-Trace Locator",
        ]
    )

    with tab1:
        render_onboarding_tab(meta)

    with tab2:
        render_qa_tab(meta, vector_store, gemini_key, groq_key)

    with tab3:
        render_bug_locator_tab(meta, vector_store, gemini_key, groq_key)


if __name__ == "__main__":
    main()