"""Pure-CPU unit and HTTP integration tests for Wave S66-E serve/ fixes:

1. /v1/kv/prefetch end-to-end wiring (text-mode stdin str write under wlock,
   session_id/cache_key/header -> _session_last_rid tracking via generate_dsv41_multi,
   engine-restart invalidation, bounded LRU, and PREFETCHED stdout consumption in _pump).
2. Cleanroom allowlisted nameless built-in/hosted typed tools without HTTP 400
   across /v1/chat/completions, /v1/messages, /v1/responses, and /tokenize,
   while failing closed (HTTP 400) on unknown types and malformed function tools.
3. Prefix-preserving tool_choice="none" (ALL-59) across OpenAI/Anthropic/Responses/
   /tokenize and DsmlOutputParser (exact KV prefix parity + parse_tools=False +
   dialect opener logit_bias ban).
4. High-concurrency serve/ performance & hardening: compiled regex _has_tag cache,
   scaled _PrefixTokenMemo budget for --parallel servers, _in_inline_code guard in
   dead_markup_tail, is_string_array union fix, Vision 70% CPU cap, and #11349
   budget_wrapped finish="length".
"""
from __future__ import annotations

import io
import json
import os
import queue
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

TERM = Path(__file__).resolve().parents[1]
if str(TERM) not in sys.path:
    sys.path.insert(0, str(TERM))
if str(TERM / "tools") not in sys.path:
    sys.path.insert(0, str(TERM / "tools"))

from serve import dsml, frontend, responses as responses_api, server  # noqa: E402
from serve.server_parts import core as server_core  # noqa: E402


TEMPLATE = Path(__file__).resolve().parent / "chat_template.jinja"


class _ByteTokenizer:
    """Minimal byte-level tokenizer with special token ids for pure-CPU HTTP tests."""

    SPECIALS = (
        "<|im_start|>", "<|im_end|>", "<think>", "</think>",
        "<tool_call>", "</tool_call>", dsml.DSML,
    )

    def __init__(self):
        self.special_tokens = {s: 256 + i for i, s in enumerate(self.SPECIALS)}
        self.tokens = [bytes([i]).decode("latin-1") for i in range(256)] + list(self.SPECIALS)
        self.control_tokens = tuple(self.SPECIALS)
        self.max_special_len = max(len(s) for s in self.SPECIALS)

    def encode(self, text: str, parse_special: bool = True) -> list[int]:
        if not parse_special:
            return list(text.encode("utf-8"))
        out: list[int] = []
        i = 0
        n = len(text)
        while i < n:
            matched = None
            for s, tid in self.special_tokens.items():
                if text.startswith(s, i):
                    matched = (s, tid)
                    break
            if matched is not None:
                out.append(matched[1])
                i += len(matched[0])
            else:
                out.extend(text[i].encode("utf-8"))
                i += 1
        return out

    def decode(self, ids: list[int]) -> str:
        raw = bytearray()
        for t in ids:
            if 256 <= t < 256 + len(self.SPECIALS):
                raw.extend(self.SPECIALS[t - 256].encode("utf-8"))
            elif 0 <= t < 256:
                raw.append(t)
        return raw.decode("utf-8", errors="replace")


class _ScriptEngine(server.MockEngine):
    """Mock engine recording prompts and sampling dicts for HTTP route tests."""

    def __init__(self, tok: _ByteTokenizer, reply: str, *, logit_bias: bool = False):
        super().__init__(tok, reply, max_context=8192)
        self.reply = reply
        self.prompts: list[list[int]] = []
        self.samplings: list[dict] = []
        self.info = {"logit_bias": 1} if logit_bias else {}

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        self.samplings.append(dict(sampling or {}))
        toks = self.tok.encode(self.reply, parse_special=True) + self.tok.encode("<|im_end|>", parse_special=True)
        for t in toks[:max_new or len(toks)]:
            if cancel.is_set():
                return
            yield t
        self.last = {"finish": "stop", "timings": {"cache_n": 0}}


class _HttpFixture(unittest.TestCase):
    reply = "</think>\n\nHello from mock."
    logit_bias = False

    def setUp(self):
        self.tok = _ByteTokenizer()
        self.engine = _ScriptEngine(self.tok, self.reply, logit_bias=self.logit_bias)
        self.svc = server.Service(self.engine, self.tok, frontend.ChatTemplate(TEMPLATE), "test-model")
        self.httpd = server.serve(self.svc, host="127.0.0.1", port=0)
        self.port = self.httpd.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)

    def post(self, path: str, body: object, headers: dict[str, str] | None = None):
        hdrs = {"Content-Type": "application/json", **(headers or {})}
        if path == "/v1/messages":
            hdrs.setdefault("anthropic-version", "2023-06-01")
        raw = body if isinstance(body, (bytes, bytearray)) else json.dumps(body).encode("utf-8")
        req = urllib.request.Request(self.base + path, data=raw, headers=hdrs, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.status, json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode("utf-8"))


class TestS66KvPrefetch(unittest.TestCase):
    """End-to-end verification of all 4 /v1/kv/prefetch fixes."""

    def test_engine_prefetch_writes_str_to_text_pipe_under_wlock(self):
        eng = server.StrataEngine.__new__(server.StrataEngine)
        locked_during_write = []

        class TrackingLock:
            def __init__(self):
                self._held = False

            def __enter__(self):
                self._held = True
                return self

            def __exit__(self, *exc):
                self._held = False

        class TextStdin(io.StringIO):
            encoding = "utf-8"

            def write(self, s):
                assert isinstance(s, str), f"expected str for text-mode pipe, got {type(s)}"
                locked_during_write.append(eng.wlock._held)
                return super().write(s)

        class FakeProc:
            def __init__(self):
                self.stdin = TextStdin()

            def poll(self):
                return None

        eng.wlock = TrackingLock()
        eng.proc = FakeProc()
        eng.ended = False

        self.assertTrue(eng.prefetch(42))
        self.assertEqual(eng.proc.stdin.getvalue(), "PREFETCH 42\n")
        self.assertEqual(locked_during_write, [True])
        # Invalid/boolean rids rejected safely without touching stdin
        self.assertFalse(eng.prefetch(True))
        self.assertFalse(eng.prefetch(-1))
        self.assertEqual(eng.proc.stdin.getvalue(), "PREFETCH 42\n")

    def test_engine_prefetch_supports_binary_pipe_and_dead_engine(self):
        eng = server.StrataEngine.__new__(server.StrataEngine)

        class FakeBinProc:
            def __init__(self):
                self.stdin = io.BytesIO()

            def poll(self):
                return None

        eng.wlock = threading.Lock()
        eng.proc = FakeBinProc()
        eng.ended = False
        self.assertTrue(eng.prefetch(7))
        self.assertEqual(eng.proc.stdin.getvalue(), b"PREFETCH 7\n")

        eng.ended = True
        self.assertFalse(eng.prefetch(8))

    def test_pump_consumes_prefetched_without_leaking_to_lines_or_stale_frames(self):
        eng = server.StrataEngine.__new__(server.StrataEngine)

        class FakeProc:
            def __init__(self, lines):
                self.stdout = iter(lines)
                self.returncode = 0

            def poll(self):
                return 0

        eng.proc = FakeProc([
            "PREFETCHED 19 3 18783\n",
            "PREFETCHED 20 -1 0\n",
        ])
        eng.lines = queue.Queue()
        eng.slot_q = [queue.Queue()]
        eng.slot_busy = [False]
        eng.dsv41_multi = 4
        eng._dsv41_rids = {}
        eng.log = None
        eng.stale_frames = 0
        eng.ended = False
        eng._last_output_at = 0.0
        eng.last_err = ""
        eng._warm_q = queue.Queue(maxsize=4)

        eng._pump()

        self.assertEqual(eng._prefetch_count, 2)
        self.assertEqual(eng._last_prefetch, (20, -1, 0))
        self.assertEqual(eng.stale_frames, 0)
        # Only EOF sentinel (None) should appear in lines queue
        drained = []
        while not eng.lines.empty():
            drained.append(eng.lines.get_nowait())
        self.assertEqual(drained, [None])

    def test_http_prefetch_and_session_rid_tracking_e2e(self):
        """Real subprocess mock dsv41 multi engine -> /v1/chat/completions -> /v1/kv/prefetch by session_id."""
        mock_engine_py = f"""#!{sys.executable}
import sys
print("READY 8192 multi=4", flush=True)
for raw in sys.stdin:
    line = raw.strip()
    if line.startswith("GEN ") or line.startswith("GENB "):
        rid = -1
        for tok in line.split():
            if tok.startswith("rid="):
                rid = int(tok.split("=", 1)[1])
        print(f"T {{rid}} 259", flush=True)
        print(f"T {{rid}} 104", flush=True)
        print(f"T {{rid}} 105", flush=True)
        print(f"DONE {{rid}} 3 10 1.0 1.0 stop 0 0 0 0 0", flush=True)
    elif line.startswith("PREFETCH "):
        rid = int(line.split()[1])
        print(f"PREFETCHED {{rid}} 1 4096", flush=True)
    elif line == "QUIT":
        break
"""
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "strata-dsv41-mock"
            script.write_text(mock_engine_py, encoding="utf-8")
            script.chmod(0o755)
            tok = _ByteTokenizer()
            eng = server.StrataEngine(str(script), [], cwd=td)
            self.assertTrue(eng.dsv41_engine)
            self.assertEqual(eng.dsv41_multi, 4)
            svc = server.Service(eng, tok, frontend.ChatTemplate(TEMPLATE), "dsv41-test")
            httpd = server.serve(svc, host="127.0.0.1", port=0)
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                def post(path, body, headers=None):
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}{path}",
                        data=json.dumps(body).encode("utf-8"),
                        headers={"Content-Type": "application/json", **(headers or {})},
                        method="POST",
                    )
                    try:
                        with urllib.request.urlopen(req, timeout=15) as r:
                            return r.status, json.loads(r.read().decode("utf-8"))
                    except urllib.error.HTTPError as e:
                        return e.code, json.loads(e.read().decode("utf-8"))

                # 1. Unknown session_id before any turn -> 202 not_found
                st, b = post("/v1/kv/prefetch", {"session_id": "sess-alpha"})
                self.assertEqual(st, 202)
                self.assertEqual(b, {"status": "not_found", "rid": -1})

                # 2. Chat completion with prompt_cache_key records session -> rid=1
                st, b = post("/v1/chat/completions", {
                    "model": "dsv41-test", "max_tokens": 8, "prompt_cache_key": "sess-alpha",
                    "messages": [{"role": "user", "content": "hello"}],
                })
                self.assertEqual(st, 200, b)
                self.assertEqual(svc.lookup_session_rid("sess-alpha"), 1)

                # 3. Chat completion with X-DSH-Session-Id header records session -> rid=2
                st, b = post("/v1/chat/completions", {
                    "model": "dsv41-test", "max_tokens": 8,
                    "messages": [{"role": "user", "content": "hello 2"}],
                }, headers={"X-DSH-Session-Id": "sess-beta"})
                self.assertEqual(st, 200, b)
                self.assertEqual(svc.lookup_session_rid("sess-beta"), 2)

                # 4. POST /v1/kv/prefetch by session_id and by header both succeed and engine receives PREFETCH
                st, b = post("/v1/kv/prefetch", {"session_id": "sess-alpha"})
                self.assertEqual(st, 202)
                self.assertEqual(b, {"status": "queued", "rid": 1})

                st, b = post("/v1/kv/prefetch", {}, headers={"X-DSH-Session-Id": "sess-beta"})
                self.assertEqual(st, 202)
                self.assertEqual(b, {"status": "queued", "rid": 2})

                # Wait briefly for pump thread to consume both PREFETCHED lines
                deadline = time.monotonic() + 3.0
                while getattr(eng, "_prefetch_count", 0) < 2 and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertEqual(getattr(eng, "_prefetch_count", 0), 2)
                self.assertEqual(getattr(eng, "_last_prefetch", None), (2, 1, 4096))
                self.assertEqual(getattr(eng, "stale_frames", 0), 0)

                # 5. Bool rid and non-object body handled safely
                st, b = post("/v1/kv/prefetch", {"rid": True})
                self.assertEqual((st, b), (202, {"status": "not_found", "rid": -1}))
                st, _ = post("/v1/kv/prefetch", [1, 2, 3])
                self.assertEqual(st, 400)

                # 6. Engine restart (gen bump) invalidates old session rids
                eng.gen += 1
                self.assertIsNone(svc.lookup_session_rid("sess-alpha"))
                st, b = post("/v1/kv/prefetch", {"session_id": "sess-alpha"})
                self.assertEqual((st, b), (202, {"status": "not_found", "rid": -1}))
            finally:
                httpd.shutdown()
                httpd.server_close()
                t.join(timeout=5)
                eng.close()

    def test_session_rid_lru_bounded(self):
        tok = _ByteTokenizer()
        svc = server.Service(server.MockEngine(tok, "</think>\n\nok"), tok, frontend.ChatTemplate(TEMPLATE), "m")
        svc._SESSION_RID_MAX = 4
        for i in range(6):
            svc.record_session_rid(f"s{i}", i + 1, engine_gen=1)
        self.assertEqual(len(svc._session_last_rid), 4)
        self.assertIsNone(svc.lookup_session_rid("s0"))
        self.assertIsNone(svc.lookup_session_rid("s1"))
        self.assertEqual(svc.lookup_session_rid("s5"), 6)


class TestS66BuiltinTypedTools(_HttpFixture):
    """Cleanroom allowlisted nameless built-in/hosted typed tools without HTTP 400."""

    FN_TOOL = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Lookup weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
    }
    ANTH_TOOL = {
        "name": "get_weather",
        "description": "Lookup weather",
        "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
    }

    def test_allowlisted_builtin_tools_accepted_and_omitted_on_chat_and_messages(self):
        builtins = [
            {"type": "web_search"},
            {"type": "web_search_preview"},
            {"type": "web_search_2025_08_26"},
            {"type": "web_search_preview_2025_03_11"},
            {"type": "computer_use_preview", "display_width": 1024, "display_height": 768},
            {"type": "code_interpreter", "container": {"type": "auto"}},
            {"type": "file_search"},
            {"type": "image_generation"},
            {"type": "local_shell"},
            {"type": "shell"},
            {"type": "apply_patch"},
            {"type": "mcp", "server_label": "docs"},
            {"type": "tool_search"},
            {"type": "bash_20250124"},
            {"type": "text_editor_20250728"},
        ]
        # Only built-in tools -> HTTP 200, no tools declared in prompt
        for path in ("/v1/chat/completions", "/v1/messages"):
            self.engine.prompts.clear()
            st, b = self.post(path, {
                "model": "test-model", "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}],
                "tools": builtins,
            })
            self.assertEqual(st, 200, (path, b))
            prompt = self.tok.decode(self.engine.prompts[-1])
            self.assertNotIn("<tools>", prompt)

        # Mixed built-in + callable function tool -> HTTP 200, only function tool offered
        for path, fn_tool in (("/v1/chat/completions", self.FN_TOOL), ("/v1/messages", self.ANTH_TOOL)):
            self.engine.prompts.clear()
            st, b = self.post(path, {
                "model": "test-model", "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "web_search"}, fn_tool, {"type": "computer_use_preview"}],
            })
            self.assertEqual(st, 200, (path, b))
            prompt = self.tok.decode(self.engine.prompts[-1])
            self.assertIn("get_weather", prompt)
            self.assertNotIn("computer_use_preview", prompt)

        # /v1/responses also accepts shell / apply_patch / dated web_search cleanly
        tools, _, skipped = responses_api.request_tools({
            "tools": [{"type": "shell"}, {"type": "apply_patch"}, {"type": "web_search_2025_08_26"}],
        })
        self.assertIsNone(tools)
        self.assertEqual(skipped, ["shell", "apply_patch", "web_search_2025_08_26"])

    def test_named_anthropic_versioned_tool_preserved(self):
        named_builtin = {"type": "web_search_20250305", "name": "web_search", "input_schema": {"type": "object"}}
        self.assertFalse(frontend.is_builtin_typed_tool(named_builtin))
        st, b = self.post("/v1/messages", {
            "model": "test-model", "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [named_builtin],
        })
        self.assertEqual(st, 200, b)
        self.assertIn("web_search", self.tok.decode(self.engine.prompts[-1]))

    def test_unknown_types_and_malformed_functions_still_fail_closed_400(self):
        bad_cases = [
            [{"type": "unknown_widget_xyz"}],
            [{"type": "web_search_evil"}],
            [{"type": "function"}],
            [{"type": "function", "function": {}}],
            [{"type": "function", "function": {"name": ""}}],
            [{}],
            [{"description": "missing name"}],
        ]
        for path in ("/v1/chat/completions", "/v1/messages"):
            for bad in bad_cases:
                with self.subTest(path=path, tools=bad):
                    st, b = self.post(path, {
                        "model": "test-model", "max_tokens": 16,
                        "messages": [{"role": "user", "content": "hi"}],
                        "tools": bad,
                    })
                    self.assertEqual(st, 400, (path, bad, b))


class TestS66PrefixPreservingToolChoiceNone(_HttpFixture):
    """ALL-59: tool_choice='none' keeps identical KV prefix while disabling tool parsing & banning openers."""

    reply = "</think>\n\n<tool_call>\n<function=search>\n<parameter=q>\nhello\n</parameter>\n</function>\n</tool_call>"
    logit_bias = True

    def test_openai_and_anthropic_tool_choice_none_preserve_exact_prefix_and_disable_parsing(self):
        oa_tools = [{"type": "function", "function": {"name": "search", "description": "search web",
                                                      "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}]
        self.engine.prompts.clear()
        self.engine.samplings.clear()
        st1, b1 = self.post("/v1/chat/completions", {
            "model": "test-model", "max_tokens": 256, "tools": oa_tools, "tool_choice": "auto",
            "messages": [{"role": "user", "content": "find docs"}],
        })
        st2, b2 = self.post("/v1/chat/completions", {
            "model": "test-model", "max_tokens": 256, "tools": oa_tools, "tool_choice": "none",
            "messages": [{"role": "user", "content": "find docs"}],
        })
        self.assertEqual((st1, st2), (200, 200))
        # Exact token-for-token KV prefix parity!
        self.assertEqual(self.engine.prompts[0], self.engine.prompts[1])
        # auto parsed tool_call; none kept markup as plain text and banned CALL_START via logit_bias
        self.assertEqual(b1["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(b2["choices"][0]["finish_reason"], "stop")
        self.assertNotIn("tool_calls", b2["choices"][0]["message"])
        self.assertIn("<tool_call>", b2["choices"][0]["message"]["content"])
        call_tid = self.tok.special_tokens["<tool_call>"]
        self.assertEqual(self.engine.samplings[1].get("logit_bias", {}).get(call_tid), -100.0)

        # /tokenize agrees on token count between auto and none
        st_ta, ta = self.post("/tokenize", {"model": "test-model", "tools": oa_tools, "tool_choice": "auto",
                                            "messages": [{"role": "user", "content": "find docs"}]})
        st_tn, tn = self.post("/tokenize", {"model": "test-model", "tools": oa_tools, "tool_choice": "none",
                                            "messages": [{"role": "user", "content": "find docs"}]})
        self.assertEqual((st_ta, st_tn), (200, 200))
        self.assertEqual(ta["tokens"], tn["tokens"])

        # Anthropic {"type": "none"} preserves exact prompt too
        an_tools = [{"name": "search", "description": "search web",
                     "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}}}]
        self.engine.prompts.clear()
        st3, _ = self.post("/v1/messages", {
            "model": "test-model", "max_tokens": 256, "tools": an_tools, "tool_choice": {"type": "auto"},
            "messages": [{"role": "user", "content": "find docs"}],
        })
        st4, b4 = self.post("/v1/messages", {
            "model": "test-model", "max_tokens": 256, "tools": an_tools, "tool_choice": {"type": "none"},
            "messages": [{"role": "user", "content": "find docs"}],
        })
        self.assertEqual((st3, st4), (200, 200))
        self.assertEqual(self.engine.prompts[0], self.engine.prompts[1])
        self.assertEqual(b4["stop_reason"], "end_turn")

    def test_dsml_output_parser_parse_tools_false_and_openers(self):
        self.assertEqual(dsml.DsmlOutputParser.tool_call_openers(), (dsml.DSML,))
        tool = [{"name": "search", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}]
        raw = f"</think>\n\n<{dsml.DSML}function_calls>\n<{dsml.DSML}invoke name=\"search\">\n</{dsml.DSML}invoke>\n</{dsml.DSML}function_calls>"
        p_off = dsml.DsmlOutputParser(thinking=True, tools=tool, parse_tools=False)
        evs = p_off.feed(raw) + p_off.finish("stop")
        self.assertFalse(any(e.kind in ("tool_call", "tool_start") for e in evs))
        self.assertIn(dsml.DSML, "".join(e.text for e in evs if e.kind == "content"))
        self.assertTrue(p_off.clean)


class TestS66HighConcurrencyPerfAndHardening(unittest.TestCase):
    """Tests for _has_tag regex cache, scaled _PrefixTokenMemo, inline backticks, union schema, CPU Vision cap."""

    def test_has_tag_regex_cache_exact_parity(self):
        tags = {f"<|tok_{i}|>": f"\ue000{i}\ue001" for i in range(1300)}
        clean_msgs = [{"role": "user", "content": "regular coding prompt without special tokens " * 50}]
        dirty_msgs = [{"role": "user", "content": "mentions <|tok_999|> inline"}]
        self.assertFalse(frontend._has_tag(clean_msgs, tags))
        self.assertTrue(frontend._has_tag(dirty_msgs, tags))
        # Second call hits cached pattern
        self.assertIn(tuple(tags), frontend._HAS_TAG_MATCHER_CACHE)
        # Mixed leading chars (e.g. 1,200+ "<...>" tags + fullwidth "｜DSML｜") must stay bit-exact
        mixed = {f"<|ctl_{i}|>": f"M{i}" for i in range(64)}
        mixed["｜DSML｜"] = "MDSML"
        self.assertFalse(frontend._has_tag("plain code with < and > but no control tag", mixed))
        self.assertTrue(frontend._has_tag("prefix ｜DSML｜ suffix", mixed))
        self.assertTrue(frontend._has_tag([{"k": "<|ctl_42|>"}], mixed))
        singles, groups = frontend._tag_matcher(mixed)
        self.assertIn("｜DSML｜", singles)
        self.assertEqual([ch for ch, _ in groups], ["<"])
        marked, changed = frontend.mark_json_literals({"k": "plain"}, tags)
        self.assertFalse(changed)
        self.assertEqual(marked, {"k": "plain"})
        marked2, changed2 = frontend.mark_json_literals({"<|tok_5|>": "v"}, tags)
        self.assertTrue(changed2)
        self.assertIn("\ue0005\ue001", marked2)

    def test_prefix_memo_limits_scale_with_parallel_slots_and_env(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_PREFIX_MEMO_MAX_ENTRIES", None)
            os.environ.pop("STRATA_PREFIX_MEMO_MAX_TOKENS", None)
            self.assertEqual(server._prefix_memo_limits(None), (256, 2_000_000))
            self.assertEqual(server._prefix_memo_limits(1), (256, 2_000_000))
            self.assertEqual(server._prefix_memo_limits(128), (512, 8_388_608))
            self.assertEqual(server._prefix_memo_limits(256), (1024, 16_000_000))
            self.assertEqual(server._prefix_memo_limits(1024), (2048, 16_000_000))
        with mock.patch.dict(os.environ, {
            "STRATA_PREFIX_MEMO_MAX_ENTRIES": "777",
            "STRATA_PREFIX_MEMO_MAX_TOKENS": "9000000",
        }):
            self.assertEqual(server._prefix_memo_limits(256), (777, 9_000_000))

        # Service.__init__ wires scaled limits from engine --parallel
        tok = _ByteTokenizer()
        eng = server.MockEngine(tok, "</think>\n\nok")
        eng.spawn = ("strata-dsv41", ["--parallel", "256"], None, None)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_PREFIX_MEMO_MAX_ENTRIES", None)
            os.environ.pop("STRATA_PREFIX_MEMO_MAX_TOKENS", None)
            svc = server.Service(eng, tok, frontend.ChatTemplate(TEMPLATE), "m")
            self.assertEqual(svc._prefix_memo.max_entries, 1024)
            self.assertEqual(svc._prefix_memo.max_tokens, 16_000_000)

    def test_inline_backtick_guard_in_dead_markup_tail_and_hold(self):
        # Inline backtick `<tool_call>` at start of line or mid-line is prose, NOT dead markup
        self.assertIsNone(server_core.dead_markup_tail("`<tool_call>`"))
        self.assertIsNone(server_core.dead_markup_tail("Use `<tool_call>` in prose"))
        # Real unquoted line-start `<tool_call>` still triggers
        self.assertIsNotNone(server_core.dead_markup_tail("hello\n<tool_call>\n<function=bad>"))
        hold = server_core.ToolMarkupHold(armed=True)
        evs = hold.push([frontend.Event("content", "`<tool_call>`")])
        self.assertEqual(len(evs), 1)
        self.assertEqual(hold.held, [])

    def test_is_string_array_rejects_mixed_unions(self):
        self.assertTrue(frontend.is_string_array({"type": "array", "items": {"type": "string"}}))
        self.assertFalse(frontend.is_string_array({
            "type": "array",
            "items": {"anyOf": [{"type": "string"}, {"type": "object"}]},
        }))
        self.assertFalse(frontend.is_string_array({
            "type": "array",
            "items": {"type": ["string", "integer"]},
        }))

    def test_vision_70pct_cpu_thread_cap(self):
        self.assertEqual(server.Vision.default_cpu_threads(1), 1)
        self.assertEqual(server.Vision.default_cpu_threads(2), 1)
        self.assertEqual(server.Vision.default_cpu_threads(4), 2)
        self.assertEqual(server.Vision.default_cpu_threads(12), 8)
        self.assertEqual(server.Vision.default_cpu_threads(64), 44)
        self.assertTrue(server.Vision._is_cpu_args(["strata-vision", "--mmproj", "m"]))
        self.assertFalse(server.Vision._is_cpu_args(["strata-vision", "--gpu"]))
        self.assertFalse(server.Vision._is_cpu_args(["strata-vision-hip", "--mmproj", "m"]))
        with mock.patch.object(server.Vision, "default_cpu_threads", return_value=12):
            args = server.Vision.reader_args({"exe": "strata-vision", "mmproj": "m", "model": "t", "gpu": False})
            self.assertIn("--threads", args)
            self.assertEqual(args[args.index("--threads") + 1], "12")
            gargs = server.Vision.reader_args({"exe": "strata-vision", "mmproj": "m", "model": "t", "gpu": True})
            self.assertNotIn("--threads", gargs)

    def test_budget_wrapped_without_visible_answer_reports_length(self):
        tok = _ByteTokenizer()

        class EmptyAfterWrapEngine(server.MockEngine):
            def __init__(self, tok):
                super().__init__(tok, "ok", max_context=4096)
                self.calls = 0

            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                self.calls += 1
                if self.calls == 1:
                    for t in self.tok.encode("still thinking hard " * 20, parse_special=True):
                        if cancel.is_set():
                            return
                        yield t
                # Second pass after wrap-up immediately emits stop with no visible text
                self.last = {"finish": "stop", "timings": {"cache_n": 0}}

        eng = EmptyAfterWrapEngine(tok)
        svc = server.Service(eng, tok, frontend.ChatTemplate(TEMPLATE), "m")
        ids = tok.encode("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n", parse_special=True)
        done = None
        for kind, payload in svc.run(ids, True, None, 200, {"reasoning_budget_tokens": 10}, threading.Event()):
            if kind == "done":
                done = payload
        self.assertIsNotNone(done)
        self.assertEqual(done["finish"], "length")


if __name__ == "__main__":
    unittest.main()
