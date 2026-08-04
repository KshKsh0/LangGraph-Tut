
from pathlib import Path

WORKSPACE = (
    Path(__file__).resolve().parent / "workspace"
).resolve()

WORKSPACE.mkdir(parents=True, exist_ok=True)

BLOCKED_PATH_PARTS = {
    ".git",
    ".env",
    "__pycache__",
}


def get_safe_path(relative_path: str) -> Path:
    """
    Convert a relative workspace path into an absolute path.

    The function prevents the agent from accessing files outside
    the workspace directory.
    """

    candidate = (WORKSPACE / relative_path).resolve()

    if not candidate.is_relative_to(WORKSPACE):
        raise ValueError(
            "Access denied: the path is outside the workspace."
        )

    relative_parts = candidate.relative_to(WORKSPACE).parts

    if any(part in BLOCKED_PATH_PARTS for part in relative_parts):
        raise ValueError(
            "Access denied: this path is protected."
        )

    return candidate