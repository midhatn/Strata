"""Cross-conversation and cross-principal reasoning isolation tests (#11459)."""
from __future__ import annotations

import json
import secrets
import sys
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve.server import ByteTokenizer, ChatTemplate, MockEngine, Service, serve  # noqa: E402


class Isolation(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, "x", max_context=8192)
        self.svc = Service(self.engine, self.tok, ChatTemplate(Path(__file__).with_name("chat_template.jinja")))
        self.keys = [secrets.token_hex(16) for _ in range(2)]
        self.svc.api_key = self.keys
        self.httpd = serve(self.svc, port=0)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1/chat/completions"
        self.end = self.engine.script[-1:]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def perform(self, mark, read=False, system="shop", principal=0, explicit=None, role="system", **fields):
        script = self.tok.encode(f"<think>\n{mark}\n</think>\n\n42", parse_special=True)
        self.engine.script = self.engine.scripts[0] = script + self.end
        turns = [dict(role=role, content=system), dict(role="user", content="count")]
        if read:
            msg = dict(role="assistant", content="42")
            if explicit:
                msg["reasoning_content"] = explicit
            turns += [msg, dict(role="user", content="next")]
        req = urllib.request.Request(
            self.url,
            data=json.dumps(dict(messages=turns, **fields)).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.keys[principal]},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            resp.read()
        return self.tok.decode(self.engine.last_prompt)

    def pair(self, a, b):
        self.perform("markerA", **a)
        self.assertNotIn("markerA", self.perform("test", True, **b))
        self.perform("markerB", **b)
        for config, yes, no in [(a, "markerA", "markerB"), (b, "markerB", "markerA")]:
            prompt = self.perform("again", True, **config)
            self.assertIn(yes, prompt)
            self.assertNotIn(no, prompt)

    def test_different_system(self):
        self.pair({"system": "one"}, {"system": "two"})

    def test_different_developer(self):
        self.pair({"role": "developer", "system": "one"}, {"role": "developer", "system": "two"})

    def test_different_principals(self):
        self.pair({"principal": 0}, {"principal": 1})

    def test_chat(self):
        self.pair({"strata_conversation_id": "a"}, {"strata_conversation_id": "b"})

    def test_conflicting_same_prefix_is_poisoned(self):
        self.perform("secret1", system="same", strata_conversation_id="shared")
        self.perform("secret2", system="same", strata_conversation_id="shared")
        prompt = self.perform("probe", True, system="same", strata_conversation_id="shared")
        self.assertNotIn("secret1", prompt)
        self.assertNotIn("secret2", prompt)


if __name__ == "__main__":
    unittest.main()
