from dataclasses import dataclass
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter
from src.github_loader import FetchedRepoFile, RepoIngestionPayload

# Map our normalized language names to LangChain's Language enum
LANGUAGE_ENUM_MAP: dict[str, Language] = {
    "python": Language.PYTHON,
    "javascript": Language.JS,
    "jsx": Language.JS,
    "typescript": Language.TS,
    "tsx": Language.TS,
    "java": Language.JAVA,
    "cpp": Language.CPP,
    "c": Language.C,
    "go": Language.GO,
    "rust": Language.RUST,
    "markdown": Language.MARKDOWN,
}

DEFAULT_CHUNK_SIZE = 3200
DEFAULT_CHUNK_OVERLAP = 300
MIN_CHUNK_CHARS = 120  # Skip tiny license/import-only fragments

@dataclass(frozen=True)
class CodeChunk:
    chunk_id: str
    content: str
    file_path: str
    language: str
    start_line: int
    end_line: int
    repo_name: str


def _build_splitter(
    language: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> RecursiveCharacterTextSplitter:
    """Return a language-aware splitter when supported, or a generic recursive splitter."""
    lc_lang = LANGUAGE_ENUM_MAP.get(language)
    if lc_lang is not None:
        return RecursiveCharacterTextSplitter.from_language(
            language=lc_lang,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_start_index=True,
        )
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )


def _compute_line_range(full_text: str, chunk_text: str, start_char: int) -> tuple[int, int]:
    """Convert a 0-based character offset into 1-indexed (start_line, end_line)."""
    safe_start = max(0, min(start_char, len(full_text)))
    start_line = full_text.count("\n", 0, safe_start) + 1
    end_line = start_line + chunk_text.count("\n")
    return start_line, end_line


def chunk_single_file(
    repo_file: FetchedRepoFile,
    repo_name: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[CodeChunk]:
    """Split a single source file into syntax-aware chunks with exact line numbers."""
    splitter = _build_splitter(
        language=repo_file.language,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    docs = splitter.create_documents([repo_file.content])

    chunks: list[CodeChunk] = []
    fallback_cursor = 0

    for idx, doc in enumerate(docs):
        text = doc.page_content
        if len(text.strip()) < MIN_CHUNK_CHARS:
            continue

        start_idx = doc.metadata.get("start_index", -1)
        if start_idx is None or start_idx < 0:
            found = repo_file.content.find(text, fallback_cursor)
            start_idx = found if found != -1 else fallback_cursor
        fallback_cursor = start_idx + max(1, len(text) - chunk_overlap)

        start_line, end_line = _compute_line_range(repo_file.content, text, start_idx)
        chunks.append(
            CodeChunk(
                chunk_id=f"{repo_file.file_path}::L{start_line}-L{end_line}::{idx}",
                content=text,
                file_path=repo_file.file_path,
                language=repo_file.language,
                start_line=start_line,
                end_line=end_line,
                repo_name=repo_name,
            )
        )

    return chunks


def chunk_repository(
    payload: RepoIngestionPayload,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[CodeChunk]:
    """Chunk every ingested repository file into metadata-rich CodeChunk objects."""
    all_chunks: list[CodeChunk] = []
    for repo_file in payload.files:
        file_chunks = chunk_single_file(
            repo_file=repo_file,
            repo_name=payload.repo_full_name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        all_chunks.extend(file_chunks)
    return all_chunks
