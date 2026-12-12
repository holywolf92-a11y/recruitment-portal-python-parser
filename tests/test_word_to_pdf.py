"""Run: python -m unittest tests.test_word_to_pdf   (needs LibreOffice; set SOFFICE_PATH if it is not on PATH)"""
import io
import os
import subprocess
import tempfile
import threading
import unittest
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import docx
import fitz
from PIL import Image

import word_to_pdf
from word_to_pdf import WordConversionError, convert_word_to_pdf, detect_word_type


def sample_docx() -> bytes:
    picture = io.BytesIO()
    Image.new("RGB", (120, 150), (200, 120, 80)).save(picture, "PNG")
    picture.seek(0)
    document = docx.Document()
    document.add_heading("Muhammad Ali Raza", 0)
    document.add_picture(picture)
    document.add_paragraph("Electrician, 5 years in Dubai. Phone +92 300 1112223")
    document.add_paragraph("نام: محمد علی رضا")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Passport"
    table.rows[0].cells[1].text = "AB7654321"
    out = io.BytesIO()
    document.save(out)
    return out.getvalue()


def linked_picture_docx(url: str) -> bytes:
    """A CV whose photo is not inside the file but on some server."""
    content = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(sample_docx())) as source, zipfile.ZipFile(content, "w") as target:
        for name in source.namelist():
            data = source.read(name)
            if name == "word/document.xml":
                data = data.replace(b"r:embed=", b"r:link=")
            if name == "word/_rels/document.xml.rels":
                data = data.replace(b'Target="media/image1.png"', f'Target="{url}" TargetMode="External"'.encode())
                assert url.encode() in data
            target.writestr(name, data)
    return content.getvalue()


def to_old_doc(content: bytes) -> bytes:
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "cv.docx"
        source.write_bytes(content)
        subprocess.run(
            [word_to_pdf._soffice_path(), f"-env:UserInstallation={(Path(folder) / 'p').as_uri()}", "--headless",
             "--convert-to", "doc:MS Word 97", "--outdir", folder, str(source)],
            check=True, timeout=120, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        return (Path(folder) / "cv.doc").read_bytes()


class WordToPdfTest(unittest.TestCase):
    def check_pdf(self, pdf: bytes):
        with fitz.open(stream=pdf, filetype="pdf") as document:
            text = "\n".join(page.get_text() for page in document)
            pictures = sum(len(page.get_images()) for page in document)
        for part in ("Muhammad Ali Raza", "+92 300 1112223", "AB7654321"):
            self.assertIn(part, text)
        self.assertEqual(pictures, 1, "the photo has to survive")

    def test_docx(self):
        content = sample_docx()
        self.assertEqual(detect_word_type(content), "docx")
        self.check_pdf(convert_word_to_pdf(content))

    def test_old_doc(self):
        content = to_old_doc(sample_docx())
        self.assertEqual(detect_word_type(content), "doc")
        self.check_pdf(convert_word_to_pdf(content))

    def test_other_files_are_refused(self):
        other_zip = io.BytesIO()
        with zipfile.ZipFile(other_zip, "w") as archive:
            archive.writestr("xl/workbook.xml", "<x/>")
        for content in (b"", b"%PDF-1.7 ...", other_zip.getvalue(), b"PK\x03\x04broken", word_to_pdf.OLE_HEADER + b"Workbook"):
            self.assertIsNone(detect_word_type(content))
            with self.assertRaises(WordConversionError):
                convert_word_to_pdf(content)

    def test_damaged_and_oversized(self):
        broken = io.BytesIO()
        with zipfile.ZipFile(broken, "w") as archive:
            archive.writestr("word/document.xml", "not xml")
        with self.assertRaises(WordConversionError):
            convert_word_to_pdf(broken.getvalue())
        limit, word_to_pdf.MAX_UNPACKED_BYTES = word_to_pdf.MAX_UNPACKED_BYTES, 1024 * 1024
        self.addCleanup(setattr, word_to_pdf, "MAX_UNPACKED_BYTES", limit)
        bomb = io.BytesIO()
        with zipfile.ZipFile(bomb, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("word/document.xml", b"0" * (word_to_pdf.MAX_UNPACKED_BYTES + 1))
        with self.assertRaises(WordConversionError):
            convert_word_to_pdf(bomb.getvalue())

    def test_rtf_named_doc(self):
        content = rb"{\rtf1\ansi Muhammad Ali Raza\par Phone +92 300 1112223}"
        self.assertEqual(detect_word_type(content), "rtf")
        with fitz.open(stream=convert_word_to_pdf(content), filetype="pdf") as document:
            self.assertIn("+92 300 1112223", document[0].get_text())

    def test_nothing_is_fetched_from_other_servers(self):
        asked = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                asked.append(self.path)
                self.send_error(404)

            do_HEAD = do_OPTIONS = do_PROPFIND = do_GET

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        pdf = convert_word_to_pdf(linked_picture_docx(f"http://127.0.0.1:{server.server_port}/photo.png"))
        self.assertTrue(pdf.startswith(b"%PDF"))
        self.assertEqual(asked, [])

    def test_our_keys_are_not_passed_on(self):
        os.environ["OPENAI_API_KEY"] = "secret"
        self.assertNotIn("OPENAI_API_KEY", word_to_pdf._environment("/tmp"))


if __name__ == "__main__":
    unittest.main()
