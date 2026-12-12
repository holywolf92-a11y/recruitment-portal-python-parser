"""Run: python -m unittest tests.test_unreadable_cv"""
import hashlib
import hmac
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("PYTHON_HMAC_SECRET", "test-secret")
os.environ.setdefault("OPENAI_API_KEY", "test-key")

import fitz
import httpx
from fastapi.testclient import TestClient

import main


def scanned_pdf(width=595, height=842) -> bytes:
    """A page without any text, like a photographed CV."""
    doc = fitz.open()
    doc.new_page(width=width, height=height).draw_rect(fitz.Rect(50, 50, 300, 300), fill=(0.5, 0.5, 0.5))
    return doc.tobytes()


def model_answer(candidate):
    message = SimpleNamespace(content=json.dumps(candidate))
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeHttp:
    """Stands in for httpx.AsyncClient: serves the CV file and plays Google Vision."""

    cv = b""
    vision = []  # one entry per OCR call: text, or an exception
    sent = []

    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def get(self, url, **kwargs):
        return httpx.Response(200, content=self.cv, request=httpx.Request("GET", url))

    async def post(self, url, content=None, headers=None, **kwargs):
        body = json.loads(content)["requests"][0]
        request = httpx.Request("POST", url)
        if body["features"][0]["type"] == "FACE_DETECTION":
            return httpx.Response(200, json={"responses": [{}]}, request=request)
        FakeHttp.sent.append((url, headers, body))
        answer = FakeHttp.vision[min(len(FakeHttp.sent), len(FakeHttp.vision)) - 1]
        if isinstance(answer, Exception):
            raise answer
        return httpx.Response(200, json={"responses": [{"fullTextAnnotation": {"text": answer}}]}, request=request)


class UnreadableCvTest(unittest.TestCase):
    def read(self, cv, vision, answer=None):
        FakeHttp.cv, FakeHttp.vision, FakeHttp.sent = cv, vision, []
        body = json.dumps({"file_url": "https://files.test/cv.pdf", "file_name": "cv.pdf", "attachment_id": "a1"}).encode()
        sign = hmac.new(main.HMAC_SECRET.encode(), body, hashlib.sha256).hexdigest()
        with patch.object(main.httpx, "AsyncClient", FakeHttp), \
                patch.object(main, "GOOGLE_VISION_ENABLED", True), \
                patch.object(main, "GOOGLE_VISION_API_KEY", "vision-key"), \
                patch.object(main, "GOOGLE_APPLICATION_CREDENTIALS_JSON", None), \
                patch.object(main, "OCR_RETRY_WAIT_SECONDS", 0), \
                patch.object(main, "enhance_nationality_with_ai", side_effect=lambda parsed: parsed), \
                patch.object(main, "chat_completion_with_retry", return_value=model_answer(answer or {})) as model:
            response = TestClient(main.app).post("/parse-cv", content=body, headers={"x-signature": sign})
        return response, model

    def test_empty_page_is_never_sent_to_the_model(self):
        response, model = self.read(scanned_pdf(), [""])
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIsNone(response.json()["candidate"]["full_name"])
        model.assert_not_called()

    def test_failed_ocr_is_an_error_and_not_an_empty_cv(self):
        response, model = self.read(scanned_pdf(), [httpx.ReadTimeout("")])
        self.assertEqual(response.status_code, 500)
        self.assertIn("Google Vision", response.text)
        self.assertEqual(len(FakeHttp.sent), main.OCR_ATTEMPTS)
        model.assert_not_called()

    def test_ocr_is_tried_again_after_a_timeout(self):
        text = "Muhammad Ali Raza, Electrician, 5 years in Dubai. Father Name: " * 4
        response, model = self.read(scanned_pdf(), [httpx.ReadTimeout(""), text], {"full_name": "Muhammad Ali Raza", "father_name": "Father Name"})
        self.assertEqual(len(FakeHttp.sent), 2)
        model.assert_called_once()
        self.assertEqual(response.json()["candidate"]["full_name"], "Muhammad Ali Raza")
        # the label of an empty line is not the father's name
        self.assertIsNone(response.json()["candidate"]["father_name"])

    def test_oversized_page_is_sent_small_and_the_key_stays_out_of_the_url(self):
        self.read(scanned_pdf(2512, 3501), [""])
        url, headers, body = FakeHttp.sent[0]
        picture = fitz.Pixmap(main.base64.b64decode(body["image"]["content"]))
        self.assertLessEqual(max(picture.width, picture.height), main.OCR_MAX_SIDE + 1)
        self.assertNotIn("vision-key", url)
        self.assertEqual(headers["X-Goog-Api-Key"], "vision-key")


if __name__ == "__main__":
    unittest.main()
