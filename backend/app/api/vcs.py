"""
Read-only Git (VCS) status endpoint.

Reports the actual state of the repository that contains the backend:
branch, HEAD commit, working-tree change classification, and recent
commit history. Every value comes from executing `git` against the
repository — nothing is hardcoded.

Safety guarantees:
- Only read commands are ever run: rev-parse, branch --show-current,
  log, status --porcelain. No commit/push/reset/checkout/discard.
- No credentials, tokens, or secrets are included in the response
  (remote URLs are never read).
- Fixed argument lists with shell=False; no user-controlled input
  reaches the command line.
- Failures return a structured error payload instead of raising.
"""
import subprocess
from pathlib import Path

from fastapi import APIRouter

from app.config import settings
from app.api import router as api_router

router = APIRouter(tags=["VCS"])

# backend/app/api/vcs.py -> repo root is three levels up
REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent

GIT_TIMEOUT_SECONDS = 10
RECENT_COMMIT_LIMIT = 10


def _run_git(*args: str) -> str:
    """Run a read-only git command in the repo root; raise on failure."""
    result = subprocess.run(
        ["git", *args],
        cwd=str(REPO_ROOT),
        shell=False,
        capture_output=True,
        text=True,
        timeout=GIT_TIMEOUT_SECONDS,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "git command failed")
    return result.stdout


def _parse_porcelain(output: str) -> dict:
    """Classify `git status --porcelain` lines (v1 format).

    XY codes: X = staged/index, Y = working tree. '??' = untracked.
    """
    modified: list[str] = []
    added: list[str] = []
    deleted: list[str] = []
    untracked: list[str] = []
    for line in output.splitlines():
        if len(line) < 3:
            continue
        code, path = line[:2], line[3:]
        if code == "??":
            untracked.append(path)
            continue
        if "D" in code:
            deleted.append(path)
        elif "A" in code:
            added.append(path)
        elif "M" in code or "R" in code or "C" in code:
            modified.append(path)
    return {
        "modified": modified,
        "added": added,
        "deleted": deleted,
        "untracked": untracked,
    }


@router.get("/vcs/status")
def get_vcs_status():
    """Return live, read-only Git status for the project repository."""
    try:
        repo_path = _run_git("rev-parse", "--show-toplevel").strip()
    except Exception as exc:  # git missing or not a repository
        return {
            "available": False,
            "error": str(exc),
            "repository_path": None,
            "repository_name": None,
            "branch": None,
            "head_hash": None,
            "head_message": None,
            "modified": [],
            "added": [],
            "deleted": [],
            "untracked": [],
            "clean": None,
            "recent_commits": [],
        }

    repo = Path(repo_path)
    try:
        branch = _run_git("branch", "--show-current").strip() or None
        head_hash = _run_git("rev-parse", "--short", "HEAD").strip() or None
        head_full = _run_git("rev-parse", "HEAD").strip() or None
        head_message_raw = _run_git("log", "-1", "--format=%s")
        head_message = head_message_raw.strip() or None
        porcelain = _run_git("status", "--porcelain")
        changes = _parse_porcelain(porcelain)

        log_out = _run_git(
            "log", f"-{RECENT_COMMIT_LIMIT}", "--format=%h%x1f%s%x1f%cI"
        )
        recent_commits = []
        for line in log_out.splitlines():
            parts = line.split("\x1f")
            if len(parts) == 3:
                recent_commits.append(
                    {"hash": parts[0], "message": parts[1], "date": parts[2]}
                )

        is_clean = len(porcelain.strip()) == 0
        return {
            "available": True,
            "error": None,
            "repository_path": repo_path,
            "repository_name": repo.name,
            "branch": branch,
            "head_hash": head_hash,
            "head_full_hash": head_full,
            "head_message": head_message,
            "modified": changes["modified"],
            "added": changes["added"],
            "deleted": changes["deleted"],
            "untracked": changes["untracked"],
            "clean": is_clean,
            "recent_commits": recent_commits,
        }
    except Exception as exc:
        return {
            "available": False,
            "error": str(exc),
            "repository_path": repo_path,
            "repository_name": repo.name,
            "branch": None,
            "head_hash": None,
            "head_message": None,
            "modified": [],
            "added": [],
            "deleted": [],
            "untracked": [],
            "clean": None,
            "recent_commits": [],
        }


# Register with main API router at /api/v1/vcs/status
api_router.include_router(router, prefix=f"/{settings.API_VERSION}", tags=["VCS"])
