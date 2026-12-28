"""Temporary working folder shared by the preprocessing scripts."""
import os
import tempfile
from pathlib import Path

# OpenCV cannot read paths with accented characters on Windows, so the reference code
# needs a working folder with an ASCII-only path. Set APPENDICITIS_WORK_DIR to choose it.
WORK_ROOT = Path(os.environ.get("APPENDICITIS_WORK_DIR", Path(tempfile.gettempdir()) / "appendicitis_work"))

if not str(WORK_ROOT).isascii():
    raise ValueError(f"The working folder has non-ASCII characters: {WORK_ROOT}. "
                     "Set APPENDICITIS_WORK_DIR to another folder.")
