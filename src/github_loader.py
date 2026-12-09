import asyncio
import os
import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Optional
from urllib.parse import quote
import httpx

GITHUB_API_BASE = "https://api.github.com"
GITHUB_RAW_BASE = "https://raw.githubusercontent.com"

ALLOWED_EXTENSIONS = {
    ".py", ".js", ".jsx", ".ts", ".tsx",
    ".java", ".cpp", ".c", ".h", ".hpp",
    ".go", ".rs", ".sql", ".md",
    ".yml", ".yaml", ".json", ".toml",
}

ALLOWED_EXACT_FILENAMES = {
    "Dockerfile",
    "Makefile",
    "requirements.txt",
    "pyproject.toml",
    "package.json",
    "docker-compose.yml",
    "docker-compose.yaml",
}

IGNORED_DIR_PARTS = {
    "node_modules", ".git", "venv", ".venv", "env",
    "__pycache__", "dist", "build", ".next", ".nuxt",
    "migrations", "coverage", ".pytest_cache", ".mypy_cache",
    "vendor", "target", ".idea", ".vscode", "assets", "static", "public",
}

IGNORED_FILENAMES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "Cargo.lock",
    "go.sum",
}

EXTENSION_LANGUAGE_MAP = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "jsx",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".java": "java",
    ".cpp": "cpp",
    ".c": "c",
    ".h": "c",
    ".hpp": "cpp",
    ".go": "go",
    ".rs": "rust",
    ".sql": "sql",
    ".md": "markdown",
    ".yml": "yaml",
    ".yaml": "yaml",
    ".json": "json",
    ".toml": "toml",
}

MAX_FILE_BYTES = 100 * 1024  # 100 KB cap per file
DEFAULT_MAX_FILES = 75
MAX_CONCURRENT_DOWNLOADS = 15


@dataclass(frozen=True)
class RepoFileMeta:
    path: str
    size: int
    priority: int


@dataclass
class RepoTreeResult:
    owner: str
    repo: str
    default_branch: str
    total_tree_items: int
    total_filtered_candidates: int
    selected_files: list[RepoFileMeta]
    truncated: bool


@dataclass
class FetchedRepoFile:
    file_path: str
    content: str
    language: str
    size: int
    line_count: int


@dataclass
class RepoIngestionPayload:
    owner: str
    repo: str
    repo_full_name: str
    default_branch: str
    total_tree_items: int
    total_filtered_candidates: int
    truncated: bool
    files: list[FetchedRepoFile]
    failed_paths: list[str]


def parse_github_url(url: str) -> tuple[str, str]:
    """Extract (owner, repo) from HTTPS, SSH, or shorthand GitHub URLs."""
    cleaned = url.strip().rstrip("/")
    if cleaned.endswith(".git"):
        cleaned = cleaned[:-4]

    patterns = [
        r"^https?://(?:www\.)?github\.com/([^/]+)/([^/]+)(?:/.*)?$",
        r"^git@github\.com:([^/]+)/([^/]+)$",
        r"^([^/\s]+)/([^/\s]+)$",
    ]

    for pattern in patterns:
        match = re.match(pattern, cleaned)
        if match:
            return match.group(1), match.group(2)

    raise ValueError(f"Invalid GitHub repository URL: '{url}'")


def _build_headers(github_token: Optional[str] = None, for_raw: bool = False) -> dict[str, str]:
    token = (github_token or os.getenv("GITHUB_TOKEN") or "").strip()
    headers = {
        "User-Agent": "github-repo-onboarding-locator",
    }
    if not for_raw:
        headers["Accept"] = "application/vnd.github+json"
        headers["X-GitHub-Api-Version"] = "2022-11-28"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def detect_language(path: str) -> str:
    pure_path = PurePosixPath(path)
    if pure_path.name == "Dockerfile":
        return "dockerfile"
    if pure_path.name == "Makefile":
        return "makefile"
    return EXTENSION_LANGUAGE_MAP.get(pure_path.suffix.lower(), "text")


def _is_valid_source_file(path: str, size: int) -> bool:
    if size <= 0 or size > MAX_FILE_BYTES:
        return False

    pure_path = PurePosixPath(path)
    filename = pure_path.name

    if filename in IGNORED_FILENAMES or filename.endswith(".min.js") or filename.endswith(".min.css"):
        return False

    if any(part in IGNORED_DIR_PARTS for part in pure_path.parts[:-1]):
        return False

    if filename in ALLOWED_EXACT_FILENAMES:
        return True

    return pure_path.suffix.lower() in ALLOWED_EXTENSIONS


def _score_file_priority(path: str) -> int:
    pure_path = PurePosixPath(path)
    filename = pure_path.name.lower()
    parts = [p.lower() for p in pure_path.parts]

    if filename in {"readme.md", "requirements.txt", "pyproject.toml", "package.json", "dockerfile"}:
        return 0
    if filename in {"main.py", "app.py", "server.py", "index.js", "index.ts", "main.go", "main.rs"}:
        return 1
    if any(p in {"src", "app", "api", "core", "services", "routes", "models", "lib"} for p in parts[:-1]):
        return 2
    if len(parts) == 1:
        return 3
    if any("test" in p for p in parts):
        return 5
    return 4


def fetch_filtered_repo_tree(
    repo_url: str,
    github_token: Optional[str] = None,
    max_files: int = DEFAULT_MAX_FILES,
) -> RepoTreeResult:
    """Resolve default branch and fetch a filtered, prioritized list of source files."""
    owner, repo = parse_github_url(repo_url)
    headers = _build_headers(github_token, for_raw=False)

    with httpx.Client(headers=headers, timeout=15.0, follow_redirects=True) as client:
        repo_resp = client.get(f"{GITHUB_API_BASE}/repos/{owner}/{repo}")
        if repo_resp.status_code == 404:
            raise FileNotFoundError(f"Repository '{owner}/{repo}' not found or is private.")
        if repo_resp.status_code == 403:
            raise PermissionError("GitHub API rate limit exceeded. Provide a GitHub PAT in the sidebar.")
        repo_resp.raise_for_status()

        default_branch = repo_resp.json().get("default_branch", "main")

        tree_resp = client.get(
            f"{GITHUB_API_BASE}/repos/{owner}/{repo}/git/trees/{default_branch}",
            params={"recursive": "1"},
        )
        if tree_resp.status_code == 403:
            raise PermissionError("GitHub API rate limit exceeded while fetching file tree.")
        tree_resp.raise_for_status()

        tree_items = tree_resp.json().get("tree", [])

    candidates: list[RepoFileMeta] = []
    for item in tree_items:
        if item.get("type") != "blob":
            continue
        path = item.get("path", "")
        size = item.get("size", 0)
        if _is_valid_source_file(path, size):
            candidates.append(
                RepoFileMeta(
                    path=path,
                    size=size,
                    priority=_score_file_priority(path),
                )
            )

    candidates.sort(key=lambda f: (f.priority, len(PurePosixPath(f.path).parts), f.path))
    selected = candidates[:max_files]

    return RepoTreeResult(
        owner=owner,
        repo=repo,
        default_branch=default_branch,
        total_tree_items=len(tree_items),
        total_filtered_candidates=len(candidates),
        selected_files=selected,
        truncated=len(candidates) > max_files,
    )


async def _download_single_raw_file(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    owner: str,
    repo: str,
    branch: str,
    file_meta: RepoFileMeta,
) -> tuple[Optional[FetchedRepoFile], Optional[str]]:
    encoded_branch = quote(branch, safe="/")
    encoded_path = quote(file_meta.path, safe="/")
    raw_url = f"{GITHUB_RAW_BASE}/{owner}/{repo}/{encoded_branch}/{encoded_path}"

    async with semaphore:
        try:
            resp = await client.get(raw_url)
            if resp.status_code != 200:
                return None, file_meta.path

            # Skip binary blobs that slipped past extension checks
            if b"\x00" in resp.content[:1024]:
                return None, file_meta.path

            text = resp.content.decode("utf-8", errors="replace")
            if not text.strip():
                return None, file_meta.path

            return (
                FetchedRepoFile(
                    file_path=file_meta.path,
                    content=text,
                    language=detect_language(file_meta.path),
                    size=len(resp.content),
                    line_count=text.count("\n") + 1,
                ),
                None,
            )
        except httpx.HTTPError:
            return None, file_meta.path


async def _download_files_batch(
    tree_result: RepoTreeResult,
    github_token: Optional[str] = None,
) -> tuple[list[FetchedRepoFile], list[str]]:
    headers = _build_headers(github_token, for_raw=True)
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_DOWNLOADS)
    limits = httpx.Limits(max_connections=MAX_CONCURRENT_DOWNLOADS, max_keepalive_connections=10)

    async with httpx.AsyncClient(
        headers=headers,
        timeout=15.0,
        limits=limits,
        follow_redirects=True,
    ) as client:
        tasks = [
            _download_single_raw_file(
                client=client,
                semaphore=semaphore,
                owner=tree_result.owner,
                repo=tree_result.repo,
                branch=tree_result.default_branch,
                file_meta=meta,
            )
            for meta in tree_result.selected_files
        ]
        results = await asyncio.gather(*tasks)

    fetched: list[FetchedRepoFile] = []
    failed: list[str] = []
    for file_obj, err_path in results:
        if file_obj is not None:
            fetched.append(file_obj)
        elif err_path is not None:
            failed.append(err_path)

    return fetched, failed


def ingest_github_repo(
    repo_url: str,
    github_token: Optional[str] = None,
    max_files: int = DEFAULT_MAX_FILES,
) -> RepoIngestionPayload:
    """Synchronous entry point for Streamlit: fetches tree and downloads all selected files concurrently."""
    tree_result = fetch_filtered_repo_tree(
        repo_url=repo_url,
        github_token=github_token,
        max_files=max_files,
    )

    # Create a dedicated event loop to avoid collisions with Streamlit's runtime loop
    loop = asyncio.new_event_loop()
    try:
        fetched_files, failed_paths = loop.run_until_complete(
            _download_files_batch(tree_result, github_token=github_token)
        )
    finally:
        loop.close()

    return RepoIngestionPayload(
        owner=tree_result.owner,
        repo=tree_result.repo,
        repo_full_name=f"{tree_result.owner}/{tree_result.repo}",
        default_branch=tree_result.default_branch,
        total_tree_items=tree_result.total_tree_items,
        total_filtered_candidates=tree_result.total_filtered_candidates,
        truncated=tree_result.truncated,
        files=fetched_files,
        failed_paths=failed_paths,
    )