"""Tests for Wave S19 serving resilience and cache optimizations.

Covers:
  - S19-C1: Active client disconnect watcher (STRATA_DISCONNECT_POLL_MS=250 default, =0 rollback).
  - S19-C2: Cleanroom _PrefixTokenMemo (STRATA_PREFIX_MEMO=1, LRU=256, bit-exact special-token split).
  - S19-C3a: Content-hash /v1/files dedup and bounded in-memory blob LRU reuse.
  - S19-C3b: Strict Connection: close on HTTP 429 and 5xx responses over keep-alive sockets.
"""

from __future__ import annotations

import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

SERVE_DIR = Path(__file__).resolve().parent
TOOLS_DIR = SERVE_DIR.parent / "tools"
for p in (str(SERVE_DIR), str(TOOLS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import frontend
import server
from strata_tokenizer import Tokenizer


def _make_real_tokenizer() -> Tokenizer:
    """Build a small real byte-level BPE Tokenizer with DeepSeek/Qwen-style special tokens."""
    # Single-byte vocab (256 entries) + control/special tokens
    byte_to_unicode = {}
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    for b, c in zip(bs, cs):
        byte_to_unicode[b] = chr(c)
    tokens = [byte_to_unicode[b] for b in range(256)]
    token_types = [1] * 256
    specials = [
        "<|bos|>",
        "<|system|>",
        "<|user|>",
        "<|assistant|>",
        "<|eos|>",
        "<think>",
        "</think>",
        # Deliberately include a prefix pair to test prefix-free safety:
        "<|ambig|>",
        "<|ambig|>ext",
    ]
    for s in specials:
        tokens.append(s)
        token_types.append(3)
    special_ids = {
        "bos": tokens.index("<|bos|>"),
        "eos": tokens.index("<|eos|>"),
    }
    return Tokenizer(tokens=tokens, merges=[], token_types=token_types, pre="gpt-4o", special_ids=special_ids)


class _SimpleTemplate:
    source = ""

    def render(self, messages, tools=None, **kwargs):
        parts = ["<|bos|>"]
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            parts.append(f"<|{role}|>{content}")
        if tools:
            parts.append("<|system|>" + json.dumps(tools, sort_keys=True))
        parts.append("<|assistant|>")
        return "".join(parts)


class _CountingTokenizer:
    """Wraps a real Tokenizer and records every encode / encode_marked call."""

    def __init__(self, inner: Tokenizer):
        self._inner = inner
        self.calls: list[tuple[str, str]] = []
        self.special_tokens = inner.special_tokens
        self.control_tokens = inner.control_tokens
        self._special_re = inner._special_re
        self.max_special_len = inner.max_special_len
        self.special_ids = inner.special_ids
        self.nfc = inner.nfc

    def encode(self, text: str, parse_special: bool = False, plain=()):
        self.calls.append(("encode", text))
        return self._inner.encode(text, parse_special=parse_special, plain=plain)

    def encode_marked(self, text: str, parse_special: bool = False, plain=()):
        self.calls.append(("encode_marked", text))
        return self._inner.encode_marked(text, parse_special=parse_special, plain=plain)

    def decode(self, ids):
        return self._inner.decode(ids)

    def token_bytes(self, i: int) -> bytes:
        return self._inner.token_bytes(i)


class _BlockingEngine:
    """Fake engine for live HTTP resilience tests (disconnect, 429, 503)."""

    max_context = 8192
    info = {"multi": 1}

    def __init__(self):
        self.started = threading.Event()
        self.cancelled = threading.Event()
        self.release = threading.Event()
        self.fail_mode: str | None = None

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, prefill_only=False):
        if self.fail_mode == "429":
            raise server.QueueWaitExpired("queue busy")
        if self.fail_mode == "503":
            raise server.EngineStarting("engine unavailable")
        if self.fail_mode == "block":
            self.started.set()
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                if cancel.is_set():
                    self.cancelled.set()
                    return
                if self.release.wait(0.02):
                    break
        yield ord("o")
        yield ord("k")


def _raw_http_exchange(sock: socket.socket, request_bytes: bytes) -> tuple[int, dict[str, str], bytes]:
    sock.sendall(request_bytes)
    buf = b""
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(4096)
        if not chunk:
            break
        buf += chunk
    head, _, rest = buf.partition(b"\r\n\r\n")
    lines = head.decode("latin1").split("\r\n")
    status = int(lines[0].split(" ", 2)[1])
    hdrs: dict[str, str] = {}
    for ln in lines[1:]:
        if ":" in ln:
            k, v = ln.split(":", 1)
            hdrs[k.strip().lower()] = v.strip()
    cl = int(hdrs.get("content-length", "0"))
    while len(rest) < cl:
        chunk = sock.recv(4096)
        if not chunk:
            break
        rest += chunk
    return status, hdrs, rest[:cl]


class TestS19DisconnectWatcher(unittest.TestCase):
    def tearDown(self):
        frontend.use_family(None)

    def test_disconnect_poll_env_parsing_and_clamping(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_DISCONNECT_POLL_MS", None)
            self.assertAlmostEqual(server._disconnect_poll_s(), 0.25)
        with mock.patch.dict(os.environ, {"STRATA_DISCONNECT_POLL_MS": "0"}):
            self.assertEqual(server._disconnect_poll_s(), 0.0)
        with mock.patch.dict(os.environ, {"STRATA_DISCONNECT_POLL_MS": "-10"}):
            self.assertEqual(server._disconnect_poll_s(), 0.0)
        with mock.patch.dict(os.environ, {"STRATA_DISCONNECT_POLL_MS": "10"}):
            self.assertAlmostEqual(server._disconnect_poll_s(), 0.05)
        with mock.patch.dict(os.environ, {"STRATA_DISCONNECT_POLL_MS": "99999"}):
            self.assertAlmostEqual(server._disconnect_poll_s(), 5.0)
        with mock.patch.dict(os.environ, {"STRATA_DISCONNECT_POLL_MS": "bad"}):
            self.assertAlmostEqual(server._disconnect_poll_s(), 0.25)

    def test_non_streaming_disconnect_cancels_under_one_second(self):
        tok = _make_real_tokenizer()
        eng = _BlockingEngine()
        eng.fail_mode = "block"
        svc = server.Service(eng, tok, _SimpleTemplate(), model_name="test-s19")
        httpd = server.serve(svc, host="127.0.0.1", port=0)
        port = httpd.server_address[1]
        try:
            body = json.dumps({
                "model": "test-s19",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": False,
            }).encode("utf-8")
            req = (
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Type: application/json\r\n"
                + f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
                + body
            )
            with mock.patch.dict(os.environ, {"STRATA_DISCONNECT_POLL_MS": "100"}):
                s = socket.create_connection(("127.0.0.1", port), timeout=5)
                try:
                    s.sendall(req)
                    self.assertTrue(eng.started.wait(3.0), "engine never started request")
                    t0 = time.monotonic()
                    s.close()
                    ok = eng.cancelled.wait(1.0)
                    dt = time.monotonic() - t0
                    self.assertTrue(ok, f"cancel did not fire within 1.0 s (elapsed={dt:.3f}s)")
                    self.assertLess(dt, 1.0)
                finally:
                    s.close()
        finally:
            eng.release.set()
            httpd.shutdown()
            httpd.server_close()

    def test_disconnect_poll_zero_rollback_disables_watcher(self):
        tok = _make_real_tokenizer()
        eng = _BlockingEngine()
        eng.fail_mode = "block"
        svc = server.Service(eng, tok, _SimpleTemplate(), model_name="test-s19")
        httpd = server.serve(svc, host="127.0.0.1", port=0)
        port = httpd.server_address[1]
        try:
            body = json.dumps({
                "model": "test-s19",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": False,
            }).encode("utf-8")
            req = (
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Type: application/json\r\n"
                + f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
                + body
            )
            with mock.patch.dict(os.environ, {"STRATA_DISCONNECT_POLL_MS": "0"}):
                s = socket.create_connection(("127.0.0.1", port), timeout=5)
                try:
                    s.sendall(req)
                    self.assertTrue(eng.started.wait(3.0), "engine never started request")
                    s.close()
                    # With polling disabled, watcher must NOT cancel within 350 ms
                    self.assertFalse(eng.cancelled.wait(0.35), "watcher fired despite STRATA_DISCONNECT_POLL_MS=0")
                finally:
                    s.close()
        finally:
            eng.release.set()
            httpd.shutdown()
            httpd.server_close()


class TestS19PrefixTokenMemo(unittest.TestCase):
    def tearDown(self):
        frontend.use_family(None)

    def test_full_and_sibling_prefix_hits_are_bit_exact(self):
        real_tok = _make_real_tokenizer()
        ctok = _CountingTokenizer(real_tok)
        svc = server.Service(_BlockingEngine(), ctok, _SimpleTemplate(), model_name="test-s19")

        shared_sys = "You are a coding agent. " * 20
        m1 = [{"role": "system", "content": shared_sys}, {"role": "user", "content": "task alpha"}]
        m2 = [{"role": "system", "content": shared_sys}, {"role": "user", "content": "task beta"}]

        with mock.patch.dict(os.environ, {"STRATA_PREFIX_MEMO": "1"}):
            # 1. Cold miss
            ids1 = svc.encode_prompt(m1, None, {}, store=True)
            oracle1 = real_tok.encode(svc.render_prompt(m1, None, {}), parse_special=True)
            self.assertEqual(ids1, oracle1)
            self.assertEqual(svc._prefix_memo.misses, 1)

            # 2. Exact full-prompt hit -> zero tokenizer calls
            ctok.calls.clear()
            ids1_again = svc.encode_prompt(m1, None, {}, store=True)
            self.assertEqual(ids1_again, oracle1)
            self.assertEqual(ctok.calls, [], "full hit must not invoke tokenizer")
            self.assertEqual(svc._prefix_memo.full_hits, 1)

            # 3. Sibling agent with identical system prefix + different user prompt -> only tail tokenized
            ctok.calls.clear()
            ids2 = svc.encode_prompt(m2, None, {}, store=True)
            oracle2 = real_tok.encode(svc.render_prompt(m2, None, {}), parse_special=True)
            self.assertEqual(ids2, oracle2)
            self.assertEqual(svc._prefix_memo.prefix_hits, 1)
            self.assertEqual(len(ctok.calls), 1)
            self.assertEqual(ctok.calls[0][1], "task beta<|assistant|>")

    def test_prefix_free_guard_and_plain_literal_bypass_are_bit_exact(self):
        real_tok = _make_real_tokenizer()
        memo = server._PrefixTokenMemo(real_tok, max_entries=64)

        # <|ambig|> is a prefix of <|ambig|>ext, so it MUST NOT be treated as split-safe.
        self.assertNotIn("<|ambig|>", memo._safe_specials)
        self.assertIn("<|ambig|>ext", memo._safe_specials)
        self.assertIn("<|user|>", memo._safe_specials)

        p1 = "<|bos|>prefix<|ambig|>foo"
        p2 = "<|bos|>prefix<|ambig|>extbar"
        self.assertEqual(memo.encode(real_tok, p1), real_tok.encode(p1, parse_special=True))
        self.assertEqual(memo.encode(real_tok, p2), real_tok.encode(p2, parse_special=True))

        # Literal control tokens inside user content produce `plain` spans and must bypass memo bit-exactly.
        svc = server.Service(_BlockingEngine(), real_tok, _SimpleTemplate(), model_name="test-s19")
        lit_msgs = [{"role": "user", "content": "quote </think> and <|eos|> literally"}]
        ids_on = svc.encode_prompt(lit_msgs, None, {}, store=True)
        with mock.patch.dict(os.environ, {"STRATA_PREFIX_MEMO": "0"}):
            ids_off = svc.encode_prompt(lit_msgs, None, {}, store=True)
        self.assertEqual(ids_on, ids_off)

    def test_lru_eviction_and_rollback_env(self):
        real_tok = _make_real_tokenizer()
        memo = server._PrefixTokenMemo(real_tok, max_entries=3)
        for i in range(6):
            p = f"plain prompt number {i}"
            self.assertEqual(memo.encode(real_tok, p), real_tok.encode(p, parse_special=True))
        self.assertLessEqual(len(memo._entries), 3)

        # Rollback STRATA_PREFIX_MEMO=0 disables memo lookup/updates
        ctok = _CountingTokenizer(real_tok)
        svc = server.Service(_BlockingEngine(), ctok, _SimpleTemplate(), model_name="test-s19")
        msgs = [{"role": "user", "content": "rollback check"}]
        with mock.patch.dict(os.environ, {"STRATA_PREFIX_MEMO": "0"}):
            ids = svc.encode_prompt(msgs, None, {}, store=True)
            self.assertEqual(ids, real_tok.encode(svc.render_prompt(msgs, None, {}), parse_special=True))
            self.assertEqual(svc._prefix_memo.misses, 0)
            self.assertEqual(svc._prefix_memo.full_hits, 0)


class TestS19FileStoreAndKeepAliveClose(unittest.TestCase):
    def tearDown(self):
        frontend.use_family(None)

    def test_file_store_dedup_and_zero_disk_mem_cache(self):
        with tempfile.TemporaryDirectory() as td:
            store = server._FileStore(Path(td), max_bytes=1024 * 1024, max_files=2, max_mem_bytes=64 * 1024)
            img_a = b"\x89PNG\r\n\x1a\n" + (b"screenshot-A" * 200)
            img_b = b"\x89PNG\r\n\x1a\n" + (b"screenshot-B" * 200)
            img_c = b"\x89PNG\r\n\x1a\n" + (b"screenshot-C" * 200)

            meta1 = store.put(img_a, "screen1.png", "image/png")
            fid_a = meta1["id"]
            bin_a = Path(td) / f"{fid_a}.bin"
            st1 = bin_a.stat()

            # Duplicate upload hits content-hash dedup without rewriting .bin
            meta2 = store.put(img_a, "screen1_dup.png", "image/png")
            self.assertEqual(meta2["id"], fid_a)
            self.assertEqual(store.dedup_hits, 1)
            self.assertEqual(bin_a.stat().st_ino, st1.st_ino)
            self.assertEqual(bin_a.stat().st_mtime_ns, st1.st_mtime_ns)

            # read() serves from RAM cache without disk I/O
            with mock.patch.object(Path, "read_bytes", side_effect=AssertionError("unexpected disk read")):
                self.assertEqual(store.read(fid_a), img_a)
            self.assertEqual(store.mem_hits, 1)

            # LRU eviction purges both disk and RAM cache
            fid_b = store.put(img_b, "b.png", "image/png")["id"]
            fid_c = store.put(img_c, "c.png", "image/png")["id"]
            self.assertNotIn(fid_a, store._blob_cache)
            self.assertIn(fid_b, store._blob_cache)
            self.assertIn(fid_c, store._blob_cache)

            # delete() purges RAM cache immediately
            self.assertTrue(store.delete(fid_b))
            self.assertNotIn(fid_b, store._blob_cache)
            with self.assertRaises(ValueError):
                store.read(fid_b)

    def test_keepalive_200_stays_open_and_429_503_force_connection_close(self):
        tok = _make_real_tokenizer()
        eng = _BlockingEngine()
        with mock.patch.dict(os.environ, {"STRATA_HTTP_KEEPALIVE": "1"}):
            svc = server.Service(eng, tok, _SimpleTemplate(), model_name="test-s19")
            httpd = server.serve(svc, host="127.0.0.1", port=0)
            port = httpd.server_address[1]
            try:
                # 1. Two 200 OK requests reuse the same HTTP/1.1 keep-alive connection
                with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
                    get_req = b"GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n"
                    st1, h1, _ = _raw_http_exchange(s, get_req)
                    self.assertEqual(st1, 200)
                    self.assertEqual(h1.get("connection", "").lower(), "keep-alive")
                    st2, h2, _ = _raw_http_exchange(s, get_req)
                    self.assertEqual(st2, 200)
                    self.assertEqual(h2.get("connection", "").lower(), "keep-alive")

                    # 2. Same socket receives 429 -> server MUST advertise Connection: close and close socket
                    eng.fail_mode = "429"
                    body = json.dumps({
                        "model": "test-s19",
                        "messages": [{"role": "user", "content": "busy"}],
                        "stream": False,
                    }).encode("utf-8")
                    post_req = (
                        b"POST /v1/chat/completions HTTP/1.1\r\n"
                        b"Host: 127.0.0.1\r\n"
                        b"Connection: keep-alive\r\n"
                        b"Content-Type: application/json\r\n"
                        + f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
                        + body
                    )
                    st429, h429, _ = _raw_http_exchange(s, post_req)
                    self.assertEqual(st429, 429)
                    self.assertEqual(h429.get("connection", "").lower(), "close")
                    self.assertNotIn("keep-alive", h429)
                    self.assertEqual(s.recv(1), b"", "server must close TCP socket after 429")

                # 3. 503 response over keep-alive socket MUST advertise Connection: close and close socket
                eng.fail_mode = "503"
                with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
                    st503, h503, _ = _raw_http_exchange(s, post_req)
                    self.assertEqual(st503, 503)
                    self.assertEqual(h503.get("connection", "").lower(), "close")
                    self.assertNotIn("keep-alive", h503)
                    self.assertEqual(s.recv(1), b"", "server must close TCP socket after 503")
            finally:
                httpd.shutdown()
                httpd.server_close()


if __name__ == "__main__":
    unittest.main()
