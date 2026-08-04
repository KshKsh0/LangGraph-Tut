import subprocess
import sys
from pathlib import Path
from helpers.PathProtection import get_safe_path , WORKSPACE ,BLOCKED_PATH_PARTS
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode




@tool
def list_files(directory: str = ".") -> str:
    """
    List files inside a directory in the coding workspace.

    The directory must be relative to the workspace.
    """

    try:
        target_directory = get_safe_path(directory)

        if not target_directory.exists():
            return f"Directory does not exist: {directory}"

        if not target_directory.is_dir():
            return f"Path is not a directory: {directory}"

        files = []

        for path in target_directory.rglob("*"):
            if not path.is_file():
                continue

            relative_path = path.relative_to(WORKSPACE)

            if any(
                part in BLOCKED_PATH_PARTS
                for part in relative_path.parts
            ):
                continue

            files.append(str(relative_path))

            if len(files) >= 200:
                files.append(
                    "... File limit reached. Only the first 200 files are shown."
                )
                break

        if not files:
            return "The directory contains no files."

        return "\n".join(files)

    except (ValueError, OSError) as error:
        return f"Could not list files: {error}"

def read_file(path:str) ->str:
    """
    Read a UTF-8 text file from the coding workspace.

    The path must be relative to the workspace.
    """
    
    try:
        file_path = get_safe_path(path)

        if not file_path.exists():
            return f"File does not exist: {path}"

        if not file_path.is_file():
            return f"Path is not a file: {path}"

        if file_path.stat().st_size > 100_000:
            return (
                f"File is too large to read: {path}. "
                "Maximum supported size is 100,000 bytes."
            )

        return file_path.read_text(
            encoding="utf-8",
            errors="replace",
        )

    except (ValueError, OSError) as error:
        return f"Could not read file: {error}"


@tool
def write_file(path: str, content: str) -> str:
    """
    Create or overwrite a UTF-8 text file in the coding workspace.

    The path must be relative to the workspace.
    """

    try:
        if len(content) > 100_000:
            return (
                "The requested content is too large. "
                "Maximum size is 100,000 characters."
            )

        file_path = get_safe_path(path)

        file_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        file_path.write_text(
            content,
            encoding="utf-8",
        )

        return (
            f"Successfully wrote {len(content)} characters "
            f"to {path}."
        )

    except (ValueError, OSError) as error:
        return f"Could not write file: {error}"


@tool
def replace_in_file(
    path: str,
    old_text: str,
    new_text: str,
) -> str:
    """
    Replace one exact piece of text inside a workspace file.

    The old text must appear exactly once to avoid changing
    the wrong section.
    """

    try:
        file_path = get_safe_path(path)

        if not file_path.exists():
            return f"File does not exist: {path}"

        if not file_path.is_file():
            return f"Path is not a file: {path}"

        content = file_path.read_text(
            encoding="utf-8",
            errors="replace",
        )

        occurrence_count = content.count(old_text)

        if occurrence_count == 0:
            return (
                "The old text was not found. "
                "Read the file again and use the exact text."
            )

        if occurrence_count > 1:
            return (
                f"The old text appears {occurrence_count} times. "
                "Provide a larger, unique section of text."
            )

        updated_content = content.replace(
            old_text,
            new_text,
            1,
        )

        file_path.write_text(
            updated_content,
            encoding="utf-8",
        )

        return f"Successfully updated {path}."

    except (ValueError, OSError) as error:
        return f"Could not update file: {error}"
    
    
    
    
    
@tool
def run_python_tests() -> str:
    """
    Run the Python test suite inside the coding workspace using pytest.
    """

    try:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
            ],
            cwd=str(WORKSPACE),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            check=False,
        )

        stdout = result.stdout.strip()
        stderr = result.stderr.strip()

        output_parts = [
            f"Exit code: {result.returncode}",
        ]

        if stdout:
            output_parts.append(
                f"Standard output:\n{stdout}"
            )

        if stderr:
            output_parts.append(
                f"Error output:\n{stderr}"
            )

        return "\n\n".join(output_parts)

    except subprocess.TimeoutExpired:
        return "Tests stopped because they exceeded 60 seconds."

    except OSError as error:
        return f"Could not run tests: {error}"