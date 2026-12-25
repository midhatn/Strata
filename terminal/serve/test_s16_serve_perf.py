"""Tests for Wave S16-Serve-1 multi-agent serving optimizations:
1. O(1) geometric-anchor PromptEncoder (keep=128+, byte-budget eviction, bit-exact parity,
   crowded shared-prefix buckets, plain-span parity, and incremental token_positions()).
2. Fast C-loop and cached user_positions in dsv41_kind.prefix_marks() + prompt_encoder_slots(--parallel N).
3. TCP_NODELAY (disable Nagle), HTTP/1.1 Keep-Alive on non-SSE routes (preserving HTTP/1.0 default compat),
   orjson _json_bytes() SSE serialization, and optional POSIX Unix Domain Socket (--uds / serve_uds).
"""
from __future__ import annotations

import http.client
import json
import os
import socket
import stat
import sys
import tempfile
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
from serve import dsml, dsv41_kind, frontend, server  # noqa: E402
from serve.server_parts import engines as sp_engines  # noqa: E402


def _make_mini_tokenizer() -> ST.Tokenizer:
    # Minimal byte-level BPE tokenizer with special delimiters matching DeepSeek-V4.1 style
    vocab = [chr(i) for i in range(256)]
    # Use bytes_to_unicode mapping for valid byte-level BPE tokens
    b2u = ST.bytes_to_unicode()
    tokens = [b2u[i] for i in range(256)]
    ttypes = [1] * 256
    specials = [
        "<\uff5cbegin\u2581of\u2581sentence\uff5c>",
        "<\uff5cend\u2581of\u2581sentence\uff5c>",
        "<\uff5cSystem\uff5c>",
        "<\uff5cUser\uff5c>",
        "<\uff5cAssistant\uff5c>",
        "<think>",
        "</think>",
    ]
    for sp in specials:
        tokens.append(sp)
        ttypes.append(3)
    return ST.Tokenizer(tokens, [], ttypes, "deepseek3")


class PromptEncoderScaleAndMarksTests(unittest.TestCase):
    def setUp(self):
        self.tok = _make_mini_tokenizer()
        self.u_str = "<\uff5cUser\uff5c>"
        self.a_str = "<\uff5cAssistant\uff5c>"
        self.u_id = self.tok.ids[self.u_str]

    def test_128_agent_hash_indexed_parity_and_incremental_positions(self):
        enc = ST.PromptEncoder(self.tok, keep=128, max_bytes=64 << 20)
        sys_head = "<\uff5cbegin\u2581of\u2581sentence\uff5c><\uff5cSystem\uff5c>" + ("shared policy line\n" * 80)
        turn1 = [
            f"{sys_head}{self.u_str}Agent {i} task:\n" + (f"work item {i} step\n" * 30) + f"{self.a_str}<think>"
            for i in range(64)
        ]
        turn2 = [f"{p}done {i}.\n{self.u_str}follow-up {i}?{self.a_str}<think>" for i, p in enumerate(turn1)]

        for p in turn1:
            ids = enc.encode(p)
            self.assertEqual(ids, self.tok.encode(p, parse_special=True))
            # Prime tracked token positions on turn 1
            pos = enc.token_positions(ids, self.u_id)
            expected = [idx for idx, tid in enumerate(ids) if tid == self.u_id]
            self.assertEqual(pos, expected)

        self.assertEqual(len(enc.entries), 64)
        self.assertGreater(len(enc._index), 0)

        for p in turn2:
            ids = enc.encode(p)
            self.assertGreater(enc.last_reused, len(sys_head), "must reuse agent's own turn-1 suffix")
            self.assertEqual(ids, self.tok.encode(p, parse_special=True))
            pos = enc.token_positions(ids, self.u_id)
            expected = [idx for idx, tid in enumerate(ids) if tid == self.u_id]
            self.assertEqual(pos, expected)

            # Verify dsv41_kind.prefix_marks parity between cached user_positions and C-loop scan
            sh_fast, mk_fast = dsv41_kind.prefix_marks(ids, self.u_id, user_positions=pos)
            sh_scan, mk_scan = dsv41_kind.prefix_marks(ids, self.u_id)
            self.assertEqual((sh_fast, mk_fast), (sh_scan, mk_scan))
            self.assertGreater(sh_fast, 0)
            self.assertEqual(len(mk_fast), 1)
        # Turn 2 of each agent must replace its own Turn-1 entry in place (still 64 entries, never evicted or duplicated)
        self.assertEqual(len(enc.entries), 64)

        # Mutated / brand-new list must safely fall back to full scan instead of stale thread-local cache
        fresh = list(ids) + [self.u_id, 42]
        self.assertEqual(enc.token_positions(fresh, self.u_id),
                         [idx for idx, tid in enumerate(fresh) if tid == self.u_id])

    def test_max_bytes_eviction_and_forget_index_consistency(self):
        enc = ST.PromptEncoder(self.tok, keep=32, max_bytes=40_000)
        prompts = [f"{self.u_str}agent {i} " + ("x" * 1500) + f"\n{self.a_str}" for i in range(12)]
        ids_list = [enc.encode(p) for p in prompts]
        total_est = sum(enc._entry_bytes(e) for e in enc.entries)
        self.assertLessEqual(total_est, 40_000)
        self.assertLess(len(enc.entries), 12)
        # forget() must keep index valid and exact
        enc.forget(ids_list[-1])
        again = enc.encode(prompts[-2] + " more")
        self.assertEqual(again, self.tok.encode(prompts[-2] + " more", parse_special=True))

    def test_prompt_encoder_slots_respects_parallel_without_changing_conversation_slots(self):
        class FakeEngine:
            spawn = ("strata-dsv41", ["--model", "m.gguf", "--parallel", "128"])
            info = {"multi": 128}
            dsv41_multi = 128

        eng = FakeEngine()
        self.assertIsNone(sp_engines.conversation_slots(eng))
        self.assertEqual(sp_engines.prompt_encoder_slots(eng), 128)

        class PlainEngine:
            spawn = ("strata", ["--model", "m.gguf"])
            info = {}

        self.assertIsNone(sp_engines.prompt_encoder_slots(PlainEngine()))

    def test_yoco_safe_restore_hints_client_strip_and_tail_fallback(self):
        u = self.u_id
        # 1. Short multi-turn prompt preserves exact shared + marks behavior (tail=0)
        ids_short = [10] * 400 + [u] + [20] * 50 + [u] + [30] * 50 + [u] + [40] * 20
        sh, mks, tl = dsv41_kind.restore_hints(ids_short, u)
        self.assertEqual((sh, mks, tl), (400, [451, 502], 0))

        # 2. Long cold >4K-suffix single-turn prompt suppresses auto shared (YOCO-safe!) and emits tail=n-512
        ids_long = [10] * 3000 + [u] + [20] * 7000
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_DS4_PREFIX_STOP", None)
            os.environ.pop("STRATA_DS4_SHARED_ALWAYS", None)
            sh2, mks2, tl2 = dsv41_kind.restore_hints(ids_long, u)
            self.assertEqual(sh2, 0, "auto shared >4K from end must be suppressed to preserve YOCO skip")
            self.assertEqual(mks2, [])
            self.assertEqual(tl2, len(ids_long) - 512)

            # With explicit strata_prefix, shared= is preserved and tail= still avoids collision
            sh3, mks3, tl3 = dsv41_kind.restore_hints(ids_long, u, explicit_shared=3000, pin_pos=3000)
            self.assertEqual(sh3, 3000)
            self.assertEqual(tl3, len(ids_long) - 512)

        # 3. Service.prepare() strips client-injected strata_dsv41_* keys unconditionally
        tpl = frontend.ChatTemplate(dsml.FIXTURE_TEMPLATE)
        svc = server.Service(_StubEngine(self.tok), self.tok, tpl, model_name="deepseek-v4.1-flash")
        svc.set_family("deepseek41")
        injected = {
            "strata_dsv41_shared": 99999,
            "strata_dsv41_marks": [111, 222],
            "strata_dsv41_tail": 88888,
            "strata_checkpoint": False,
        }
        svc.prepare([{"role": "user", "content": "hello"}], None, {}, 64, req=injected)
        self.assertNotIn("strata_dsv41_shared", injected)
        self.assertNotIn("strata_dsv41_marks", injected)
        self.assertNotIn("strata_dsv41_tail", injected)

    def test_genb_binary_ids_framing_and_rest_workspace_allowlist(self):
        import array
        import queue as _q

        # 1. Packed int32 GENB write/read parity + dead-PID orphan sweep
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            sample_ids = [0, 128799, 128803, 42, 99999, 1] * 200
            p = dsv41_kind.write_ids_bin(sample_ids, tag="t1", directory=d)
            raw = Path(p).read_bytes()
            self.assertEqual(len(raw), len(sample_ids) * 4)
            arr = array.array("i")
            arr.frombytes(raw)
            if sys.byteorder != "little":
                arr.byteswap()
            self.assertEqual(arr.tolist(), sample_ids)
            dsv41_kind.unlink_quiet(p)
            self.assertFalse(Path(p).exists())

            # Dead-PID orphan file is cleaned up, live current-PID file is preserved
            orphan = d / "strata-ids-99999999-old-1.bin"
            mine = d / f"strata-ids-{os.getpid()}-live-1.bin"
            orphan.write_bytes(b"1234")
            mine.write_bytes(b"5678")
            with mock.patch.object(dsv41_kind, "_pid_alive", side_effect=lambda pid: pid == os.getpid()):
                swept = dsv41_kind.sweep_orphan_ids_bin(d)
            self.assertEqual(swept, 1)
            self.assertFalse(orphan.exists())
            self.assertTrue(mine.exists())

            # 2. Live single-slot StrataEngine GENB wire protocol & auto-unlink on first PP/DONE
            sent_lines: list[str] = []
            seen_bin_payloads: list[list[int]] = []

            class _FakeStdin:
                def write(self_s, s):
                    sent_lines.append(s)
                    if "ids_bin=" in s:
                        bp = s.split("ids_bin=", 1)[1].strip().split()[0]
                        a2 = array.array("i")
                        a2.frombytes(Path(bp).read_bytes())
                        seen_bin_payloads.append(a2.tolist())
                def flush(self_s):
                    pass

            class _FakeProc:
                stdin = _FakeStdin()
                returncode = None
                def poll(self_p):
                    return None

            eng = object.__new__(server.StrataEngine)
            eng.dsv41_engine = True
            eng.dsv41_multi = 0
            eng.dsv41_genb = True
            eng.batch = 0
            eng.proc = _FakeProc()
            eng.ended = False
            eng.closing = False
            eng.can_stop = True
            eng.silence_s = 10.0
            eng.lines = _q.Queue()
            eng.lines.put("PP 1200 1200 1.0 1000.0\n")
            eng.lines.put("T 65\n")
            eng.lines.put("DONE 1 1200 1.0 100.0 stop 0 0 0 0 0\n")
            eng.alive = lambda: True
            eng._parse_done = lambda ln: setattr(eng, "last", {"finish": "stop"})
            eng._raise_if_closed_under = lambda *a, **k: None

            with mock.patch.dict(os.environ, {"STRATA_DS4_GENB_MIN_TOKS": "100", "STRATA_IDS_BIN_DIR": td}):
                out_toks = list(eng.generate(sample_ids, 8, {"strata_dsv41_tail": 688}, threading.Event()))
            self.assertEqual(out_toks, [None, 65])
            self.assertEqual(len(sent_lines), 1)
            self.assertTrue(sent_lines[0].startswith("GENB 8 "), sent_lines[0])
            self.assertIn("tail=688", sent_lines[0])
            self.assertIn("ids_bin=", sent_lines[0])
            self.assertEqual(seen_bin_payloads, [sample_ids])
            bp_sent = sent_lines[0].split("ids_bin=", 1)[1].strip()
            self.assertFalse(Path(bp_sent).exists(), "ids_bin file must be unlinked once engine responds")

            # 3. X-Strata-Workspace / X-Strata-Active-Files sanitization, traversal block, and REST_ADD sync
            ws_ok = d / "repo"
            ws_ok.mkdir()
            f_src = ws_ok / "app.py"
            f_src.write_text("def compute_sum(a, b):\n    return a + b\n" * 4, encoding="utf-8")
            outside = d / "secret.txt"
            outside.write_text("do not read", encoding="utf-8")

            # Traversal rejected by sanitizer
            ws_s, fl_s = dsv41_kind.sanitize_rest_headers(str(ws_ok), f"app.py, ../secret.txt, {outside}")
            self.assertEqual(ws_s, str(ws_ok))
            self.assertNotIn("../secret.txt", fl_s)

            # build_rest_corpus_bin enforces allowlist AND workspace containment AND fingerprint caching
            cache_st: dict = {}
            bpath, ntok = dsv41_kind.build_rest_corpus_bin(
                self.tok, str(ws_ok), ["app.py", str(outside)], [ws_ok], cache_state=cache_st, directory=d,
            )
            self.assertIsNotNone(bpath)
            self.assertGreater(ntok, 16)
            # Second identical call is a 0-ms fingerprint cache hit
            bpath2, ntok2 = dsv41_kind.build_rest_corpus_bin(
                self.tok, str(ws_ok), ["app.py"], [ws_ok], cache_state=cache_st, directory=d,
            )
            self.assertEqual((bpath2, ntok2), (None, 0))
            # Unlisted root is refused
            self.assertEqual(dsv41_kind.build_rest_corpus_bin(self.tok, str(d), ["secret.txt"], [ws_ok], directory=d), (None, 0))


class _StubEngine:
    max_context = 16384
    dsv41_engine = True
    info = {"multi": 1}

    def __init__(self, tok):
        self.tok = tok

    def generate(self, ids, *_args, **_kw):
        for tid in self.tok.encode("</think>ok", parse_special=True):
            yield tid


class HttpKeepAliveNodelayOrjsonAndUdsTests(unittest.TestCase):
    def setUp(self):
        self.tok = _make_mini_tokenizer()
        self.tpl = frontend.ChatTemplate(dsml.FIXTURE_TEMPLATE)
        self.svc = server.Service(_StubEngine(self.tok), self.tok, self.tpl, model_name="deepseek-v4.1-flash")
        self.svc.set_family("deepseek41")
        self.httpd = server.serve(self.svc, host="127.0.0.1", port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def test_json_bytes_matches_stdlib_and_fallback(self):
        obj = {"id": "c1", "text": "hello \u2603", "n": 42, "ok": True}
        self.assertEqual(json.loads(server._json_bytes(obj).decode("utf-8")), obj)
        # Non-str dict key triggers TypeError in orjson and must fall back cleanly to stdlib json
        odd = {1: "one"}
        self.assertEqual(json.loads(server._json_bytes(odd).decode("utf-8")), {"1": "one"})
        with mock.patch.object(server, "_orjson", None):
            self.assertEqual(json.loads(server._json_bytes(obj).decode("utf-8")), obj)

    def test_keepalive_reuses_socket_fast_and_preserves_http10_default(self):
        # 1. Explicit Connection: keep-alive on HTTP/1.1 reuses ONE TCP socket with TCP_NODELAY (no 40ms Nagle stall!)
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            t0 = time.perf_counter()
            sock_id = None
            for i in range(10):
                conn.request("GET", "/health", headers={"Connection": "keep-alive"})
                resp = conn.getresponse()
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.version, 11, "explicit keep-alive must upgrade non-SSE response to HTTP/1.1")
                self.assertEqual((resp.getheader("Connection") or "").lower(), "keep-alive")
                self.assertEqual(body["status"], "ok")
                cur_id = conn.sock.getsockname()
                if sock_id is None:
                    sock_id = cur_id
                else:
                    self.assertEqual(cur_id, sock_id, "must reuse the same local TCP socket across requests")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            # Without TCP_NODELAY, 10 HTTP/1.1 keep-alive calls stall ~400ms (10 x 40ms); with TCP_NODELAY < 50ms!
            self.assertLess(elapsed_ms, 200.0, f"unexpected Nagle delay: {elapsed_ms:.1f} ms for 10 requests")
        finally:
            conn.close()

        # 2. Default server without Connection: keep-alive keeps HTTP/1.0 + Connection: close (test_chunked_body compat)
        with socket.create_connection(("127.0.0.1", self.port), timeout=5) as s:
            s.sendall(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            raw = b""
            while True:
                chunk = s.recv(4096)
                if not chunk:
                    break
                raw += chunk
        self.assertTrue(raw.startswith(b"HTTP/1.0 200"), raw[:40])
        self.assertIn(b"Connection: close\r\n", raw)

        # 3. svc.http_keepalive=True enables HTTP/1.1 Keep-Alive even without explicit Connection: keep-alive header
        self.svc.http_keepalive = True
        conn2 = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn2.request("GET", "/health")
            r1 = conn2.getresponse()
            r1.read()
            self.assertEqual(r1.version, 11)
            self.assertEqual((r1.getheader("Connection") or "").lower(), "keep-alive")
            # SSE route MUST still use HTTP/1.1 chunked + Connection: close
            body = json.dumps({"model": "deepseek-v4.1-flash", "stream": True,
                               "messages": [{"role": "user", "content": "hi"}]}).encode("utf-8")
            conn2.request("POST", "/v1/chat/completions", body=body,
                          headers={"Content-Type": "application/json"})
            r2 = conn2.getresponse()
            sse_raw = r2.read()
            self.assertEqual(r2.status, 200)
            self.assertEqual(r2.version, 11)
            self.assertEqual((r2.getheader("Transfer-Encoding") or "").lower(), "chunked")
            self.assertEqual((r2.getheader("Connection") or "").lower(), "close")
            got_text = "".join(
                json.loads(ln[6:])["choices"][0]["delta"].get("content", "")
                for ln in sse_raw.splitlines() if ln.startswith(b"data: {")
            )
            self.assertEqual(got_text, "ok")
            self.assertIn(b"data: [DONE]\n\n", sse_raw)
        finally:
            conn2.close()

    @unittest.skipUnless(hasattr(socket, "AF_UNIX") and server.UnixServer is not None, "AF_UNIX unavailable")
    def test_unix_domain_socket_listener_http_and_sse_and_cleanup(self):
        with tempfile.TemporaryDirectory() as td:
            sock_path = Path(td) / "strata.sock"
            # Refuses to overwrite an existing regular file
            reg_file = Path(td) / "not-a-socket.txt"
            reg_file.write_text("keep", encoding="utf-8")
            with self.assertRaises(OSError):
                server.serve_uds(self.svc, reg_file)
            self.assertEqual(reg_file.read_text(encoding="utf-8"), "keep")

            uds = server.serve_uds(self.svc, sock_path)
            try:
                mode = stat.S_IMODE(sock_path.lstat().st_mode)
                self.assertEqual(mode, 0o600)

                class _UnixConn(http.client.HTTPConnection):
                    def connect(self_c):
                        self_c.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                        self_c.sock.settimeout(self_c.timeout)
                        self_c.sock.connect(str(sock_path))

                c = _UnixConn("localhost", timeout=10)
                try:
                    c.request("GET", "/health", headers={"Connection": "keep-alive"})
                    r1 = c.getresponse()
                    d1 = json.loads(r1.read().decode("utf-8"))
                    self.assertEqual(r1.status, 200)
                    self.assertEqual(r1.version, 11)
                    self.assertEqual(d1["status"], "ok")

                    body = json.dumps({"model": "deepseek-v4.1-flash", "stream": True,
                                       "messages": [{"role": "user", "content": "ping"}]}).encode("utf-8")
                    c.request("POST", "/v1/chat/completions", body=body,
                              headers={"Content-Type": "application/json"})
                    r2 = c.getresponse()
                    raw = r2.read()
                    self.assertEqual(r2.status, 200)
                    got_text = "".join(
                        json.loads(ln[6:])["choices"][0]["delta"].get("content", "")
                        for ln in raw.splitlines() if ln.startswith(b"data: {")
                    )
                    self.assertEqual(got_text, "ok")
                    self.assertIn(b"data: [DONE]\n\n", raw)
                finally:
                    c.close()
            finally:
                uds.shutdown()
                uds.server_close()
            self.assertFalse(sock_path.exists(), "server_close() must unlink Unix socket")

    def test_keepalive_restores_handler_timeout_on_second_request(self):
        # Verifies Handler.parse_request is NOT shadowed and restores self.timeout after Keep-Alive idle wait
        seen_timeouts: list[float | None] = []
        handler_cls = server.make_handler(self.svc)
        handler_cls.KEEPALIVE_TIMEOUT_S = 2.0
        orig_do_get = handler_cls.do_GET

        def _wrapped_get(self_h):
            seen_timeouts.append(self_h.connection.gettimeout())
            return orig_do_get(self_h)

        handler_cls.do_GET = _wrapped_get
        srv = server.Server(("127.0.0.1", 0), handler_cls)
        srv.svc = self.svc
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=10)
            try:
                for _ in range(2):
                    conn.request("GET", "/health", headers={"Connection": "keep-alive"})
                    r = conn.getresponse()
                    r.read()
                    self.assertEqual(r.status, 200)
                    self.assertEqual(r.version, 11)
            finally:
                conn.close()
        finally:
            srv.shutdown()
            srv.server_close()
        self.assertEqual(len(seen_timeouts), 2)
        self.assertEqual(seen_timeouts[0], handler_cls.timeout)
        self.assertEqual(seen_timeouts[1], handler_cls.timeout, "request #2 must restore full PEER_STALL_S timeout")

    @unittest.skipUnless(hasattr(socket, "AF_UNIX") and server.UnixServer is not None, "AF_UNIX unavailable")
    def test_serve_uds_preserves_existing_tcp_host_names(self):
        # Calling serve_uds() after serve() must union host_names rather than clobbering non-localhost TCP hosts
        self.svc.host_names = set(self.svc.host_names or ()) | {"api.example.test"}
        with tempfile.TemporaryDirectory() as td:
            uds = server.serve_uds(self.svc, Path(td) / "keep-hosts.sock")
            try:
                self.assertIn("api.example.test", self.svc.host_names)
                conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
                try:
                    conn.request("GET", "/health", headers={"Host": "api.example.test"})
                    r = conn.getresponse()
                    r.read()
                    self.assertEqual(r.status, 200, "TCP non-localhost host must remain allowed after serve_uds()")
                finally:
                    conn.close()
            finally:
                uds.shutdown()
                uds.server_close()

    def test_end_headers_forces_close_when_response_lacks_framing(self):
        handler_cls = server.make_handler(self.svc)
        h = object.__new__(handler_cls)
        h._keepalive = True
        h._sse_writer = None
        h.close_connection = False
        h._resp_code = 200
        h.command = "GET"
        h._headers_buffer = [b"HTTP/1.1 200 OK\r\n", b"Content-Type: text/plain\r\n"]
        h.wfile = mock.MagicMock()
        h.send_header = lambda k, v: h._headers_buffer.append(f"{k}: {v}\r\n".encode("latin-1"))
        with mock.patch.object(server.BaseHTTPRequestHandler, "end_headers", lambda self_x: None):
            h.end_headers()
        self.assertFalse(h._keepalive)
        self.assertTrue(h.close_connection)
        self.assertTrue(any(line.lower() == b"connection: close\r\n" for line in h._headers_buffer))

    def test_prompt_encoder_crowded_66k_bucket_short_match_and_thread_safety(self):
        import concurrent.futures
        enc = ST.PromptEncoder(self.tok, keep=128, max_bytes=256 << 20)
        u = "<\uff5cUser\uff5c>"
        a = "<\uff5cAssistant\uff5c>"
        # 66K shared prefix + 25K unique per agent -> 91K falls between 65536 and 98304 milestones!
        shared_66k = "<\uff5cSystem\uff5c>" + ("Shared policy line 0123456789abcdef.\n" * 1800)  # ~66.6K chars
        self.assertGreater(len(shared_66k), 65536)
        n_agents = 32
        t1 = [
            f"{shared_66k}{u}Worker {i:03d} unique body:\n" + (f"agent_{i:03d}_row_{j:04d}_payload_data\n" * 1 for j in range(1)).__class__.__name__[:0]
            + "".join(f"agent_{i:03d}_row_{j:04d}_payload_data\n" for j in range(750))
            + f"{a}<think>"
            for i in range(n_agents)
        ]
        for p in t1:
            enc.encode(p)
        self.assertEqual(len(enc.entries), n_agents)
        # Turn 2 of EVERY agent (including agents #5..#32 past cap=4!) must hit its own ~91K Turn 1!
        for i, p in enumerate(t1):
            p2 = f"{p}ok {i}\n{u}next {i}?{a}<think>"
            ids2 = enc.encode(p2)
            self.assertGreater(enc.last_reused, len(shared_66k) + 20000, f"agent {i} missed its own Turn-1 suffix")
            self.assertEqual(ids2, self.tok.encode(p2, parse_special=True))

        # Shorter 10K prompt sharing prefix with 91K entries must still hit via full milestone indexing
        short_10k = shared_66k[:10000] + f"{u}short query{a}<think>"
        ids_short = enc.encode(short_10k, store=False)
        self.assertGreater(enc.last_reused, 8000, "shorter prompt must hit lower milestone of 91K entry")
        self.assertEqual(ids_short, self.tok.encode(short_10k, parse_special=True))

        # Multi-threaded concurrent encode + token_positions stress test (no dict mutation race)
        u_id = self.tok.ids[u]
        def _worker(idx: int):
            for step in range(3):
                prompt = f"{shared_66k[:4096]}{u}thr {idx} step {step}\n" + ("line\n" * 20) + f"{a}"
                got = enc.encode(prompt)
                pos = enc.token_positions(got, u_id)
                return got == self.tok.encode(prompt, parse_special=True) and pos == [k for k, t in enumerate(got) if t == u_id]

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            results = list(ex.map(_worker, range(16)))
        self.assertTrue(all(results))

    def test_rest_orphan_sweep_and_close_rest_corpus(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            dead_rest = d / "strata-rest-99999999.bin"
            live_rest = d / f"strata-rest-{os.getpid()}.bin"
            dead_rest.write_bytes(b"12345678")
            live_rest.write_bytes(b"87654321")
            with mock.patch.object(dsv41_kind, "_pid_alive", side_effect=lambda pid: pid == os.getpid()):
                swept = dsv41_kind.sweep_orphan_ids_bin(d)
            self.assertEqual(swept, 1)
            self.assertFalse(dead_rest.exists())
            self.assertTrue(live_rest.exists())
            self.svc._rest_cache["path"] = str(live_rest)
            self.svc.close_rest_corpus()
            self.assertFalse(live_rest.exists())


if __name__ == "__main__":
    unittest.main()
