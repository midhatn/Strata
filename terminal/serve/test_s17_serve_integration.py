"""Tests for Wave S17 serve/harness integration:
1. Per-request `reasoning_soft_landing: true|false` override + `thinking_budget` (adaptiveThinking handshake).
2. UDS `Host` header normalization (`127.0.0.1:8080`, `localhost:8080`, `[::1]:8080`, `unix` allowed; foreign host 403).
3. `POST /v1/sessions/warm` + `StrataEngine.warm_prompt()` (fake subprocess `WARM` CSV & `ids_bin=` parity,
   auto-unlink after `OK WARM`, `warmed`/`miss`/`skipped:busy|unloaded|unsupported`, media stripping, auth/400/404).
4. Coalesced non-blocking background `maybe_sync_rest_workspace(..., background=True)`.
5. `DsmlTranslator` prose whitespace preservation after bare `</invoke>` or unclosed `<calls>` (Strata#11612).
"""
from __future__ import annotations

import array
import http.client
import json
import os
import socket
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

SERVE_DIR = Path(__file__).resolve().parent
TERMINAL_DIR = SERVE_DIR.parent
for p in (str(TERMINAL_DIR), str(TERMINAL_DIR / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

import strata_tokenizer as ST  # noqa: E402
from serve import dsml, dsv41_kind, frontend, responses, server  # noqa: E402
from serve.frontend import Event, ToolCall  # noqa: E402


def _make_mini_tok() -> ST.Tokenizer:
    b2u = ST.bytes_to_unicode()
    tokens = [b2u[i] for i in range(256)]
    ttypes = [1] * 256
    for sp in (
        "<\uff5cbegin\u2581of\u2581sentence\uff5c>",
        "<\uff5cend\u2581of\u2581sentence\uff5c>",
        "<\uff5cSystem\uff5c>",
        "<\uff5cUser\uff5c>",
        "<\uff5cAssistant\uff5c>",
        "<think>",
        "</think>",
    ):
        tokens.append(sp)
        ttypes.append(3)
    return ST.Tokenizer(tokens, [], ttypes, "deepseek3")


class _SoftLandingStubEngine:
    max_context = 16384
    dsv41_engine = True
    info = {"multi": 1}

    def __init__(self, tok: ST.Tokenizer):
        self.tok = tok
        self.prompts_seen: list[list[int]] = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, prefill_only=False):
        self.prompts_seen.append(list(ids))
        pass_idx = len(self.prompts_seen)
        if pass_idx == 1:
            # Emit 400 bytes of thinking ending sentences so soft-landing note triggers at 85% of budget=300
            text = "Step one done. " * 30
            for tid in self.tok.encode(text, parse_special=False):
                yield tid
        elif pass_idx == 2:
            # After landing note injected, finish thinking and emit answer
            text = "Wrapping up now.</think>Final answer."
            for tid in self.tok.encode(text, parse_special=True):
                yield tid
        else:
            for tid in self.tok.encode("Final answer.", parse_special=False):
                yield tid


FAKE_WARM_ENGINE_SCRIPT = textwrap.dedent(
    """\
    #!{py}
    import array, json, os, sys
    from pathlib import Path

    # Marker bytes checked by zero-subprocess binary probes:
    # GENIB REST_ADD OK WARM 0 (probe markers)
    log_path = Path(os.environ["FAKE_ENGINE_LOG"])
    mode = os.environ.get("FAKE_WARM_MODE", "hit")

    def note(msg):
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(msg + "\\n")

    print("INFO multi=4", flush=True)
    print("READY 16384 stop multi=4", flush=True)
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        if line == "QUIT":
            break
        if line.startswith("WARM "):
            arg = line[5:]
            if arg.startswith("ids_bin="):
                bp = arg[8:]
                a = array.array("i")
                a.frombytes(Path(bp).read_bytes())
                if sys.byteorder != "little":
                    a.byteswap()
                ids = a.tolist()
                note(f"WARM_BIN len={{len(ids)}} first={{ids[0]}} last={{ids[-1]}} path={{bp}}")
            else:
                ids = [int(x) for x in arg.split(",") if x]
                note(f"WARM_CSV len={{len(ids)}} first={{ids[0]}} last={{ids[-1]}}")
            if mode == "miss":
                print("OK WARM 0 -1", flush=True)
            else:
                print(f"OK WARM {{len(ids)}} 2", flush=True)
            continue
        if line.startswith("REST_ADD "):
            pth = line[9:]
            sz = Path(pth).stat().st_size if Path(pth).exists() else 0
            note(f"REST_ADD bytes={{sz}}")
            print(f"OK REST_ADD {{sz // 4}}", flush=True)
            continue
    """
)


class WaveS17ServeIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tok = _make_mini_tok()
        self.tpl = frontend.ChatTemplate(dsml.FIXTURE_TEMPLATE)

    def tearDown(self):
        frontend.use_family(None)

    def test_per_request_reasoning_soft_landing_override(self):
        # Server default reasoning_soft_landing is False; per-request True must trigger REASONING_LANDING_NOTE!
        eng = _SoftLandingStubEngine(self.tok)
        svc = server.Service(eng, self.tok, self.tpl, model_name="deepseek-v4.1-flash")
        svc.set_family("deepseek41")
        self.assertFalse(svc.reasoning_soft_landing)

        req = {
            "model": "deepseek-v4.1-flash",
            "reasoning_soft_landing": True,
            "thinking_budget": 300,
            "max_tokens": 2048,
        }
        ids, thinking, max_new = svc.prepare(
            [{"role": "user", "content": "check soft landing"}], None, {}, 2048, req=req,
        )
        self.assertTrue(thinking)
        events = list(svc.run(ids, thinking, None, max_new, req, threading.Event()))
        self.assertGreaterEqual(len(eng.prompts_seen), 2, "soft landing must inject landing note for pass 2")
        second_prompt_text = self.tok.decode(eng.prompts_seen[1])
        self.assertIn("tokens of thinking left", second_prompt_text)
        # Confirm answer came out cleanly
        answers = "".join(ev.text for kind, ev in events if kind == "event" and ev.kind == "content")
        self.assertIn("Final answer.", answers)

        # Conversely: when server default is True, per-request False disables soft landing
        eng2 = _SoftLandingStubEngine(self.tok)
        svc2 = server.Service(eng2, self.tok, self.tpl, model_name="deepseek-v4.1-flash")
        svc2.set_family("deepseek41")
        svc2.reasoning_soft_landing = True
        req2 = {
            "model": "deepseek-v4.1-flash",
            "reasoning_soft_landing": False,
            "thinking_budget": 300,
            "max_tokens": 2048,
        }
        ids2, thinking2, max_new2 = svc2.prepare(
            [{"role": "user", "content": "disable soft landing"}], None, {}, 2048, req=req2,
        )
        list(svc2.run(ids2, thinking2, None, max_new2, req2, threading.Event()))
        self.assertGreaterEqual(len(eng2.prompts_seen), 2)
        second_text_2 = self.tok.decode(eng2.prompts_seen[1])
        self.assertNotIn("tokens of thinking left", second_text_2)

    @unittest.skipUnless(hasattr(socket, "AF_UNIX") and server.UnixServer is not None, "AF_UNIX unavailable")
    def test_uds_host_header_port_and_ipv6_normalization(self):
        eng = _SoftLandingStubEngine(self.tok)
        svc = server.Service(eng, self.tok, self.tpl, model_name="deepseek-v4.1-flash")
        svc.set_family("deepseek41")
        with tempfile.TemporaryDirectory() as td:
            sock_path = Path(td) / "uds-host.sock"
            uds = server.serve_uds(svc, sock_path)
            try:
                class _UnixConn(http.client.HTTPConnection):
                    def connect(self_c):
                        self_c.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                        self_c.sock.settimeout(self_c.timeout)
                        self_c.sock.connect(str(sock_path))

                for ok_host in ("127.0.0.1:8080", "localhost:8080", "[::1]:8080", "unix:80", "localhost"):
                    c = _UnixConn("localhost", timeout=5)
                    try:
                        c.request("GET", "/health", headers={"Host": ok_host})
                        r = c.getresponse()
                        r.read()
                        self.assertEqual(r.status, 200, f"expected 200 over UDS for Host={ok_host!r}")
                    finally:
                        c.close()

                # Foreign host still rejected with 403 DNS-rebinding guard when no API key
                c_bad = _UnixConn("localhost", timeout=5)
                try:
                    c_bad.request("GET", "/health", headers={"Host": "evil.example:8080"})
                    r_bad = c_bad.getresponse()
                    r_bad.read()
                    self.assertEqual(r_bad.status, 403)
                finally:
                    c_bad.close()
            finally:
                uds.shutdown()
                uds.server_close()

    def test_sessions_warm_endpoint_csv_bin_busy_unloaded_media_and_auth(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            exe = d / "strata-dsv41-fake"
            log = d / "fake.log"
            exe.write_text(FAKE_WARM_ENGINE_SCRIPT.format(py=sys.executable), encoding="utf-8")
            exe.chmod(0o755)
            dsv41_kind._GENB_PROBE_CACHE.clear()

            env = {**os.environ, "FAKE_ENGINE_LOG": str(log), "FAKE_WARM_MODE": "hit"}
            eng = server.StrataEngine(str(exe), ["--model", "m.gguf", "--parallel", "4"], str(d), None, env)
            self.assertTrue(eng.dsv41_engine)
            self.assertTrue(eng.dsv41_warm)
            self.assertTrue(eng.dsv41_genb)
            self.assertTrue(eng.dsv41_rest_add)
            self.assertEqual(eng.dsv41_multi, 4)

            svc = server.Service(eng, self.tok, self.tpl, model_name="deepseek-v4.1-flash")
            svc.set_family("deepseek41")
            httpd = server.serve(svc, host="127.0.0.1", port=0)
            port = httpd.server_address[1]

            def _post(path: str, payload: dict, headers: dict | None = None):
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                try:
                    body = json.dumps(payload).encode("utf-8")
                    hdrs = {"Content-Type": "application/json", **(headers or {})}
                    c.request("POST", path, body=body, headers=hdrs)
                    r = c.getresponse()
                    raw = r.read()
                    return r.status, json.loads(raw.decode("utf-8"))
                finally:
                    c.close()

            try:
                # 1. CSV WARM via OpenAI messages (also warms PromptEncoder!)
                st, res = _post("/v1/sessions/warm", {
                    "model": "deepseek-v4.1-flash",
                    "messages": [
                        {"role": "system", "content": "You are a helpful coding assistant."},
                        {"role": "user", "content": "Open workspace and inspect main.py"},
                    ],
                })
                self.assertEqual(st, 200)
                self.assertEqual(res["status"], "warmed")
                self.assertEqual(res["slot"], 2)
                self.assertGreater(res["restored_tokens"], 10)
                self.assertEqual(res["restored_tokens"], res["prompt_tokens"])
                self.assertIsNone(res["reason"])
                self.assertGreater(len(svc.prompts.entries), 0, "messages warm must also populate PromptEncoder")

                # 2. Binary ids_bin= WARM via raw prompt_ids + verify temp file unlinked after OK WARM
                with mock.patch.dict(os.environ, {"STRATA_DS4_GENB_MIN_TOKS": "8", "STRATA_IDS_BIN_DIR": str(d)}):
                    raw_ids = [0, 128799, 10, 20, 30, 40, 50, 60, 70, 80, 90, 1]
                    st2, res2 = _post("/v1/sessions/warm", {"prompt_ids": raw_ids})
                    self.assertEqual(st2, 200)
                    self.assertEqual(res2["status"], "warmed")
                    self.assertEqual(res2["restored_tokens"], len(raw_ids))
                    self.assertEqual(res2["slot"], 2)

                log_lines = log.read_text(encoding="utf-8").splitlines()
                bin_lines = [ln for ln in log_lines if ln.startswith("WARM_BIN ")]
                self.assertEqual(len(bin_lines), 1)
                bp = bin_lines[0].split("path=", 1)[1]
                self.assertFalse(Path(bp).exists(), "WARM ids_bin file must be unlinked after OK WARM")

                # 3. Messages containing image_url are stripped cleanly without calling PIL/Vision
                st_img, res_img = _post("/v1/sessions/warm", {
                    "messages": [
                        {"role": "system", "content": "Desktop CUA"},
                        {"role": "user", "content": [
                            {"type": "text", "text": "Before screenshot"},
                            {"type": "image_url", "image_url": {"url": "data:image/png;base64,NOT_VALID_BASE64!!!"}},
                            {"type": "text", "text": "After screenshot"},
                        ]},
                    ],
                })
                self.assertEqual(st_img, 200)
                self.assertEqual(res_img["status"], "warmed")

                # 4. Busy slot -> immediate non-blocking skipped/busy
                eng.slot_busy[0] = True
                try:
                    st_b, res_b = _post("/v1/sessions/warm", {"prompt_ids": [1, 2, 3]})
                    self.assertEqual(st_b, 200)
                    self.assertEqual(res_b["status"], "skipped")
                    self.assertEqual(res_b["reason"], "busy")
                finally:
                    eng.slot_busy[0] = False

                # 5. Unloaded engine -> skipped/unloaded without calling svc.load()
                eng.unloaded = True
                try:
                    with mock.patch.object(svc, "load", side_effect=AssertionError("must never trigger load")):
                        st_u, res_u = _post("/v1/sessions/warm", {"prompt_ids": [1, 2, 3]})
                    self.assertEqual(st_u, 200)
                    self.assertEqual(res_u["status"], "skipped")
                    self.assertEqual(res_u["reason"], "unloaded")
                finally:
                    eng.unloaded = False

                # 5b. Unsupported engine & single-slot busy & miss paths
                eng.dsv41_warm = False
                try:
                    st_ns, res_ns = _post("/v1/sessions/warm", {"prompt_ids": [1, 2, 3]})
                    self.assertEqual(st_ns, 200)
                    self.assertEqual(res_ns["status"], "skipped")
                    self.assertEqual(res_ns["reason"], "unsupported")
                finally:
                    eng.dsv41_warm = True

                # Single-slot FIFO busy check
                orig_multi = eng.dsv41_multi
                eng.dsv41_multi = 1
                self.assertTrue(svc.fifo.acquire(blocking=False))
                try:
                    st_fb, res_fb = _post("/v1/sessions/warm", {"prompt_ids": [1, 2, 3]})
                    self.assertEqual(st_fb, 200)
                    self.assertEqual(res_fb["status"], "skipped")
                    self.assertEqual(res_fb["reason"], "busy")
                finally:
                    svc.fifo.release()
                    eng.dsv41_multi = orig_multi

                # /v1/v1/sessions/warm alias works identically
                st_alias, res_alias = _post("/v1/v1/sessions/warm", {"prompt_ids": [1, 2, 3]})
                self.assertEqual(st_alias, 200)
                self.assertEqual(res_alias["status"], "warmed")

                # 6. Bad payload -> 400; negative token id -> 400; wrong model -> 404; missing API key -> 401
                st_400, _ = _post("/v1/sessions/warm", {})
                self.assertEqual(st_400, 400)
                st_neg, _ = _post("/v1/sessions/warm", {"prompt_ids": [1, -5]})
                self.assertEqual(st_neg, 400)
                svc.strict_model = True
                st_404, _ = _post("/v1/sessions/warm", {"model": "wrong-model", "prompt_ids": [1, 2]})
                self.assertEqual(st_404, 404)
                svc.strict_model = False
                svc.api_key = "secret-test-key"
                st_401, _ = _post("/v1/sessions/warm", {"prompt_ids": [1, 2]})
                self.assertEqual(st_401, 401)
                st_ok_auth, _ = _post("/v1/sessions/warm", {"prompt_ids": [1, 2]},
                                      headers={"Authorization": "Bearer secret-test-key"})
                self.assertEqual(st_ok_auth, 200)
                svc.api_key = None

                # 7. Background coalesced REST_ADD sync pushes corpus without blocking caller
                ws_dir = d / "ws_repo"
                ws_dir.mkdir()
                (ws_dir / "code.py").write_text("def fib(n):\n    return n if n < 2 else fib(n-1)+fib(n-2)\n" * 4,
                                                encoding="utf-8")
                with mock.patch.dict(os.environ, {"STRATA_REST_WORKSPACE_ALLOW": str(ws_dir), "STRATA_IDS_BIN_DIR": str(d)}):
                    svc.maybe_sync_rest_workspace(str(ws_dir), ["code.py"], background=True)
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline and eng._last_rest_add == 0:
                        time.sleep(0.02)
                    self.assertGreater(eng._last_rest_add, 16)
                svc.close_rest_corpus()
            finally:
                httpd.shutdown()
                httpd.server_close()
                eng.close()

            # 8. Separate subprocess returning OK WARM 0 -1 -> status="miss", reason=None
            env_miss = {**os.environ, "FAKE_ENGINE_LOG": str(log), "FAKE_WARM_MODE": "miss"}
            eng_m = server.StrataEngine(str(exe), ["--model", "m.gguf", "--parallel", "4"], str(d), None, env_miss)
            try:
                svc_m = server.Service(eng_m, self.tok, self.tpl, model_name="deepseek-v4.1-flash")
                res_m = svc_m.warm_session([1, 2, 3, 4])
                self.assertEqual(res_m["status"], "miss")
                self.assertEqual(res_m["restored_tokens"], 0)
                self.assertEqual(res_m["prompt_tokens"], 4)
                self.assertEqual(res_m["slot"], -1)
                self.assertIsNone(res_m["reason"])
            finally:
                eng_m.close()

    def test_dsml_translator_preserves_prose_whitespace_after_bare_invoke_or_unclosed_calls(self):
        b = "\uff5c"
        # 1. Bare <|DSML|invoke>...</|DSML|invoke> without <|DSML|function_calls> wrapper
        tr = dsml.DsmlTranslator()
        chunks = [
            f'<{b}DSML{b}invoke name="read"><{b}DSML{b}parameter name="path" string="true">a.py</{b}DSML{b}parameter></{b}DSML{b}invoke>',
            "Hello", " ", "world", "\n", "Next", " ", "line",
        ]
        out = "".join(tr.feed(c) for c in chunks) + tr.flush()
        self.assertIn("Hello world\nNext line", out)

        # 2. Unclosed <|DSML|function_calls> followed by prose stays identical across chunk splits
        unclosed = f'<{b}DSML{b}function_calls>\n<{b}DSML{b}invoke name="ls"></{b}DSML{b}invoke>\nDone checking\nSummary ok'
        want_unclosed = '<tool_call>\n<function=ls>\n</function>\n</tool_call>\nDone checking\nSummary ok'
        for chunks2 in (
            [unclosed],
            [unclosed[i:i + 1] for i in range(len(unclosed))],
            [f'<{b}DSML{b}function_calls>\n<{b}DSML{b}invoke name="ls"></{b}DSML{b}invoke>\n', "Done", " ", "checking", "\n", "Summary", " ", "ok"],
        ):
            tr2 = dsml.DsmlTranslator()
            out2 = "".join(tr2.feed(c) for c in chunks2) + tr2.flush()
            self.assertEqual(out2, want_unclosed, chunks2)

        # 3. Normal multi-invoke block still drops layout whitespace between invokes
        tr3 = dsml.DsmlTranslator()
        chunks3 = [
            f'<{b}DSML{b}function_calls>\n',
            f'<{b}DSML{b}invoke name="a"></{b}DSML{b}invoke>',
            '\n  \n',
            f'<{b}DSML{b}invoke name="b"></{b}DSML{b}invoke>',
            f'\n</{b}DSML{b}function_calls>',
            'After', ' ', 'calls',
        ]
        out3 = "".join(tr3.feed(c) for c in chunks3) + tr3.flush()
        self.assertNotIn("</tool_call>\n\n  \n<tool_call>", out3)
        self.assertIn("After calls", out3)

    def test_responses_json_mode_streams_and_orders_prose_after_tool_calls(self):
        req = {"model": "deepseek-v4.1-flash", "input": "test", "text": {"format": {"type": "json_object"}}}
        asm = responses.Assembler(req, "deepseek-v4.1-flash", 10, {}, False, json_mode=True)
        events = asm.start()
        events += asm.feed(Event("content", "before1"))
        events += asm.feed(Event("tool_start", call=ToolCall("exec", {}, id="c1")))
        events += asm.feed(Event("tool_call", call=ToolCall("exec", {"cmd": "ls"}, id="c1")))
        between_ev = asm.feed(Event("content", "between1and2"))
        self.assertTrue(
            any(e["type"] == "response.output_text.delta" and e["delta"] == "between1and2" for e in between_ev),
            between_ev,
        )
        events += between_ev
        events += asm.feed(Event("tool_start", call=ToolCall("exec", {}, id="c2")))
        events += asm.feed(Event("tool_call", call=ToolCall("exec", {"cmd": "pwd"}, id="c2")))
        events += asm.feed(Event("content", "after2"))
        events += asm.finish({"finish": "stop", "completion_tokens": 5})
        final = responses.collect(events)
        summary = [(o["type"], o.get("name") or o["content"][0]["text"]) for o in final["output"]]
        self.assertEqual(summary, [
            ("message", "before1"),
            ("function_call", "exec"),
            ("message", "between1and2"),
            ("function_call", "exec"),
            ("message", "after2"),
        ])

        # Trailing prose after a tool call cut off by length must be marked incomplete
        asm2 = responses.Assembler(req, "deepseek-v4.1-flash", 10, {}, False, json_mode=True)
        ev2 = asm2.start()
        ev2 += asm2.feed(Event("tool_start", call=ToolCall("exec", {}, id="c1")))
        ev2 += asm2.feed(Event("tool_call", call=ToolCall("exec", {"cmd": "ls"}, id="c1")))
        ev2 += asm2.feed(Event("content", "partial trailing"))
        ev2 += asm2.finish({"finish": "length", "completion_tokens": 5})
        final2 = responses.collect(ev2)
        self.assertEqual(final2["status"], "incomplete")
        self.assertEqual(final2["output"][-1]["type"], "message")
        self.assertEqual(final2["output"][-1]["status"], "incomplete")


if __name__ == "__main__":
    unittest.main()
