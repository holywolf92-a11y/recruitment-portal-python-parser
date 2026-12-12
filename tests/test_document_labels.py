"""Run: python -m unittest tests.test_document_labels"""
import asyncio
import base64
import hashlib
import hmac
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("PYTHON_HMAC_SECRET", "test-secret")
os.environ.setdefault("OPENAI_API_KEY", "test-key")

from fastapi.testclient import TestClient

import main

# The types the portal compares with what the person said they uploaded (documentVerificationWorker.ts)
CHECKED_BY_PORTAL = ["passport", "cnic", "driving_license", "police_character_certificate", "certificates",
                     "medical_reports", "photos", "cv_resume"]


class DocumentLabelsTest(unittest.TestCase):
    def setUp(self):
        main._doc_categorization_cache.clear()
        self.prompts = []

    def model(self, category, identity):
        def answer(*args, messages, **kwargs):
            content = messages[-1]["content"]
            self.prompts.append(content if isinstance(content, str) else content[0]["text"])
            text = json.dumps({"category": category, "confidence": 0.95, "extracted_identity": identity})
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])
        return patch.object(main, "chat_completion_with_retry", answer)

    def read(self, category, identity):
        """Send a photo to the address the portal uses."""
        body = json.dumps({"file_content": base64.b64encode(b"photo").decode(), "file_name": "scan.jpg",
                           "mime_type": "image/jpeg"}).encode()
        sign = hmac.new(main.HMAC_SECRET.encode(), body, hashlib.sha256).hexdigest()
        main._doc_categorization_cache.clear()
        with self.model(category, identity):
            response = TestClient(main.app).post("/categorize-document", content=body, headers={"X-HMAC-Signature": sign, "Content-Type": "application/json"})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_every_checked_type_can_be_chosen(self):
        self.read("cnic", {"name": "A"})
        with self.model("cnic", {"name": "A"}):
            asyncio.run(main.categorize_document_with_ai_text("National Identity Card", "card.txt", "text/plain"))
        self.assertEqual(len(self.prompts), 2)
        for prompt in self.prompts:
            self.assertNotIn("DOCUMENT_LABELS", prompt)
            for label in CHECKED_BY_PORTAL:
                self.assertIn(f"- {label}: ", prompt)

    def test_only_a_passport_or_cv_gives_a_passport_expiry(self):
        for field in ("expiry_date", "passport_expiry"):
            for category in ("cnic", "driving_license", "police_character_certificate", "other_documents"):
                answer = self.read(category, {"name": "A", field: "12.06.2031"})
                self.assertEqual(answer["category"], category)
                self.assertIsNone(answer["identity_fields"]["passport_expiry"], category)
                self.assertEqual(answer["identity_fields"]["expiry_date"], "12.06.2031", category)
            for category in ("passport", "cv_resume"):
                fields = self.read(category, {"name": "A", field: "12.06.2031"})["identity_fields"]
                self.assertEqual((fields["passport_expiry"], fields["expiry_date"]), ("12.06.2031", "12.06.2031"), category)


if __name__ == "__main__":
    unittest.main()
