"""
Turn a Word CV (.docx, .doc or RTF) into a PDF, so the rest of the reader only ever sees PDFs.

LibreOffice does the conversion. The files come from strangers, so each run gets its own folder
and profile (macros off, linked pictures from other servers not fetched), none of our keys in its
environment, and a time limit.
"""

import io
import logging
import os
import shutil
import subprocess
import tempfile
import threading
import zipfile
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

MAX_WORD_BYTES = 25 * 1024 * 1024
MAX_UNPACKED_BYTES = 300 * 1024 * 1024
CONVERT_TIMEOUT_SECONDS = int(os.getenv("WORD_CONVERT_TIMEOUT_SECONDS", "90"))

# LibreOffice settings for every run.
PROFILE_SETTINGS = """<?xml version="1.0" encoding="UTF-8"?>
<oor:items xmlns:oor="http://openoffice.org/2001/registry" xmlns:xs="http://www.w3.org/2001/XMLSchema" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
<item oor:path="/org.openoffice.Office.Common/Security/Scripting"><prop oor:name="MacroSecurityLevel" oor:op="fuse"><value>3</value></prop></item>
<item oor:path="/org.openoffice.Office.Common/Security/Scripting"><prop oor:name="DisableMacrosExecution" oor:op="fuse"><value>true</value></prop></item>
<item oor:path="/org.openoffice.Office.Common/Security/Scripting"><prop oor:name="BlockUntrustedRefererLinks" oor:op="fuse"><value>true</value></prop></item>
<item oor:path="/org.openoffice.Office.Writer/Content/Update"><prop oor:name="Link" oor:op="fuse"><value>0</value></prop></item>
</oor:items>
"""

OLE_HEADER = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"

# One at a time: LibreOffice needs a few hundred MB while it runs.
_convert_lock = threading.Lock()


class WordConversionError(Exception):
    """The file could not be turned into a PDF; the message is safe to show."""


def detect_word_type(content: bytes) -> Optional[str]:
    """'docx', 'doc', 'rtf' or None. Decided by the file itself, because names and types are often wrong."""
    if content[:4] == b"PK\x03\x04":
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                return "docx" if "word/document.xml" in archive.namelist() else None
        except zipfile.BadZipFile:
            return None
    # Old Excel and PowerPoint files share this header; only Word has a "WordDocument" stream.
    if content[:8] == OLE_HEADER and "WordDocument".encode("utf-16-le") in content:
        return "doc"
    # Old programs often save RTF under a .doc name.
    if content[:5] == b"{\\rtf":
        return "rtf"
    return None


def _soffice_path() -> str:
    path = os.getenv("SOFFICE_PATH") or shutil.which("soffice") or shutil.which("libreoffice")
    if not path:
        raise WordConversionError("LibreOffice is not installed")
    return path


def _environment(home: str) -> dict:
    keep = ("PATH", "LANG", "LC_ALL", "SYSTEMROOT", "WINDIR", "TEMP", "TMP")
    env = {key: os.environ[key] for key in keep if key in os.environ}
    blocked = "http://127.0.0.1:9"
    env.update(HOME=home, http_proxy=blocked, https_proxy=blocked, ftp_proxy=blocked, no_proxy="")
    return env


def convert_word_to_pdf(content: bytes) -> bytes:
    """PDF bytes of a Word file. Raises WordConversionError when that is not possible."""
    kind = detect_word_type(content)
    if not kind:
        raise WordConversionError("Not a Word file")
    if len(content) > MAX_WORD_BYTES:
        raise WordConversionError("The Word file is too large")
    if kind == "docx":
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            if sum(item.file_size for item in archive.infolist()) > MAX_UNPACKED_BYTES:
                raise WordConversionError("The Word file is too large when unpacked")

    soffice = _soffice_path()
    with _convert_lock, tempfile.TemporaryDirectory(prefix="word-") as folder:
        source = Path(folder) / f"cv.{kind}"
        source.write_bytes(content)
        settings = Path(folder) / "profile" / "user" / "registrymodifications.xcu"
        settings.parent.mkdir(parents=True)
        settings.write_text(PROFILE_SETTINGS, encoding="utf-8")
        command = [
            soffice,
            f"-env:UserInstallation={(Path(folder) / 'profile').as_uri()}",
            "--headless", "--norestore", "--nolockcheck", "--nodefault",
            "--convert-to", "pdf:writer_pdf_Export",
            "--outdir", folder,
            str(source),
        ]
        try:
            result = subprocess.run(
                command, cwd=folder, env=_environment(folder), timeout=CONVERT_TIMEOUT_SECONDS,
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            )
        except subprocess.TimeoutExpired:
            raise WordConversionError("Converting the Word file took too long")
        pdf_path = source.with_suffix(".pdf")
        pdf = pdf_path.read_bytes() if pdf_path.exists() else b""
    if not pdf.startswith(b"%PDF"):
        logger.warning("[WordToPdf] No PDF came out (exit %s): %s", result.returncode, result.stdout[-300:])
        raise WordConversionError("The Word file is damaged or password-protected")
    logger.info("[WordToPdf] %s of %d bytes became a PDF of %d bytes", kind, len(content), len(pdf))
    return pdf
