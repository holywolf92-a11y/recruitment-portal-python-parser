"""Run: python -m unittest tests.test_claude_backup

No real calls: a fake HTTP server plays OpenAI and Claude, so the request sent to Claude is checked too.
"""
import base64
import io
import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

import openai
from PIL import Image

import openai_retry
from claude_backup import _to_claude

ANSWER = {"full_name": "Ali Khan"}
NO_CREDIT = (429, {"error": {"message": "You have run out of credits.", "type": "insufficient_credits", "code": "credit_balance_exhausted"}})


def openai_says(text):
    return 200, {"id": "1", "object": "chat.completion", "created": 1, "model": "gpt-4o-mini",
                 "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}]}


def claude_says(text, stop_reason="end_turn"):
    return 200, {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-5-5", "stop_reason": stop_reason,
                 "content": [{"type": "thinking", "thinking": "", "signature": "s"}, {"type": "text", "text": text}],
                 "usage": {"input_tokens": 10, "output_tokens": 5}}


def picture(kind, size=(40, 30), label=None):
    out = io.BytesIO()
    Image.new("RGB", size, "white").save(out, kind)
    return f"data:image/{label or kind.lower()};base64,{base64.b64encode(out.getvalue()).decode()}"


class Server(BaseHTTPRequestHandler):
    answers = {}
    asked = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        who = "claude" if "/v1/messages" in self.path else "openai"
        Server.asked.append((who, body, dict(self.headers)))
        status, answer = self.answers[who]
        data = json.dumps(answer).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


class ClaudeBackupTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def ask(self, openai_answer, claude_answer=claude_says(json.dumps(ANSWER)), key="test", first="", content="Read this CV", system="Only JSON."):
        Server.answers, Server.asked = {"openai": openai_answer, "claude": claude_answer}, []
        client = openai.OpenAI(api_key="test", base_url=f"{self.url}/openai", max_retries=0)
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": key, "ANTHROPIC_BASE_URL": self.url, "CLAUDE_FIRST": first}):
            response = openai_retry.chat_completion_with_retry(
                client=client, base_delay=0, model="gpt-4o-mini", temperature=0.1, max_tokens=500,
                messages=([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}],
            )
        return json.loads(response.choices[0].message.content)

    def who(self):
        return [who for who, _, _ in Server.asked]

    def test_openai_works_so_claude_is_not_asked(self):
        self.assertEqual(self.ask(openai_says('{"full_name": "From OpenAI"}')), {"full_name": "From OpenAI"})
        self.assertEqual(self.who(), ["openai"])

    def test_no_credit_goes_straight_to_claude(self):
        self.assertEqual(self.ask(NO_CREDIT), ANSWER)
        self.assertEqual(self.who(), ["openai", "claude"])
        body, headers = Server.asked[1][1:]
        self.assertEqual(body["model"], "claude-sonnet-5-5")
        self.assertEqual(body["system"], "Only JSON.")
        self.assertEqual(body["messages"], [{"role": "user", "content": [{"type": "text", "text": "Read this CV"}]}])
        self.assertEqual((body["output_config"], body["fallbacks"]), ({"effort": "low"}, "default"))
        self.assertIn("server-side-fallback-2026-07-01", headers["anthropic-beta"])
        # Sonnet 5.5 refuses a request that has any of these.
        self.assertFalse({"temperature", "top_p", "top_k", "thinking", "tool_choice"} & body.keys())

    def test_paper_check_sends_a_picture_and_no_system_text(self):
        content = [{"type": "text", "text": "What paper is this?"}, {"type": "image_url", "image_url": {"url": picture("JPEG")}}]
        self.assertEqual(self.ask(NO_CREDIT, content=content, system=None), ANSWER)
        body = Server.asked[1][1]
        self.assertNotIn("system", body)
        self.assertEqual([part["type"] for part in body["messages"][0]["content"]], ["image", "text"])

    def test_old_no_credit_error_and_refused_key(self):
        for answer in [(429, {"error": {"message": "x", "type": "insufficient_quota", "code": "insufficient_quota"}}), (401, {"error": {"message": "bad key"}})]:
            self.assertEqual(self.ask(answer), ANSWER)
            self.assertEqual(self.who(), ["openai", "claude"])

    def test_openai_down_is_tried_twice(self):
        with patch.object(openai_retry.time, "sleep"):
            self.assertEqual(self.ask((503, {"error": {"message": "down"}})), ANSWER)
        self.assertEqual(self.who(), ["openai", "openai", "claude"])

    def test_wrong_request_is_not_sent_to_claude(self):
        with self.assertRaises(openai.BadRequestError):
            self.ask((400, {"error": {"message": "bad image"}}))
        self.assertEqual(self.who(), ["openai"])

    def test_without_a_claude_key_nothing_changes(self):
        with self.assertRaises(openai_retry.OpenAIQuotaExhausted):
            self.ask(NO_CREDIT, key="")
        self.assertEqual(self.who(), ["openai"])

    def test_both_fail_gives_the_openai_error(self):
        for answer in [(400, {"type": "error", "error": {"type": "invalid_request_error", "message": "credit too low"}}), claude_says("{", "max_tokens"), claude_says("", "refusal")]:
            with self.assertRaises(openai_retry.OpenAIQuotaExhausted):
                self.ask(NO_CREDIT, answer)

    def test_claude_first(self):
        self.assertEqual(self.ask(openai_says("{}"), first="true"), ANSWER)
        self.assertEqual(self.who(), ["claude"])
        self.assertEqual(self.ask(openai_says('{"a": 1}'), claude_says("", "refusal"), first="true"), {"a": 1})
        self.assertEqual(self.who(), ["claude", "openai"])

    def test_words_around_the_json_are_dropped(self):
        self.assertEqual(self.ask(NO_CREDIT, claude_says('Here it is:\n```json\n{"full_name": "Ali Khan"}\n```\nDone.')), ANSWER)

    def test_pictures(self):
        cases = {"good": picture("PNG"), "wrong label": picture("PNG", label="jpeg"), "unknown type": picture("BMP"), "too large": picture("JPEG", (4000, 3000))}
        expected = {"good": ("image/png", (40, 30)), "wrong label": ("image/png", (40, 30)), "unknown type": ("image/jpeg", (40, 30)), "too large": ("image/jpeg", (2576, 1932))}
        for name, url in cases.items():
            content = [{"type": "text", "text": "Read it"}, {"type": "image_url", "image_url": {"url": url, "detail": "high"}}]
            _, turns = _to_claude([{"role": "user", "content": content}])
            image, text = turns[0]["content"]
            self.assertEqual(text, {"type": "text", "text": "Read it"})
            data = Image.open(io.BytesIO(base64.b64decode(image["source"]["data"])))
            self.assertEqual((image["source"]["media_type"], data.size), expected[name], name)
            self.assertEqual(f"image/{data.format.lower()}", image["source"]["media_type"])


if __name__ == "__main__":
    unittest.main()
