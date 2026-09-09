"""Filesystem helpers for handling uploaded PDFs safely."""

import logging
import os
import uuid

logger = logging.getLogger(__name__)

_ALLOWED_EXTENSION = ".pdf"


def save_upload(content: bytes, original_filename: str, upload_dir: str) -> str:
    """Persist raw upload bytes under a random filename (never trusting the
    client-supplied name for the on-disk path) and return the saved path.
    """
    if not original_filename.lower().endswith(_ALLOWED_EXTENSION):
        raise ValueError(f"Only PDF uploads are supported, got '{original_filename}'.")

    os.makedirs(upload_dir, exist_ok=True)
    safe_path = os.path.join(upload_dir, f"{uuid.uuid4()}{_ALLOWED_EXTENSION}")
    with open(safe_path, "wb") as fh:
        fh.write(content)
    logger.info("Saved upload '%s' -> %s (%d bytes).", original_filename, safe_path, len(content))
    return safe_path
