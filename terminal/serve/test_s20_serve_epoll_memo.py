"""Tests for Wave S20 serving optimizations:
  - S20-E1: Single Service-owned select.epoll() disconnect watcher (0 per-req threads, <1 ms FIN/RST).
  - S20-E2: xxh3_128 + cached-length L_p O(1) delimiter _PrefixTokenMemo (0 regex scans on hits).
  - S20-E3: Service._note() 100 ms status_lock throttle + _json_bytes() SSE hot paths.
  - S20-E4: DsmlTranslator / DsmlOutputParser self-closing 0-arg <DSML invoke name="..."/>.
"""

from __future__ import annotations

import json
import os
import select
import socket
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

SERVE_DIR = Path(__file__).resolve().parent
TERMINAL_DIR = SERVE_DIR.parent
for p in (str(TERMINAL_DIR), str(SERVE_DIR), str(TERMINAL_DIR / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

import dsml
import frontend
import server
from strata_tokenizer import Tokenizer


def _make_tok() -> Tokenizer:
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
    for s in ("<|bos|>", "<|system|>", "<|user|>", "<|assistant|>", "<|eos|>", "<think>", "</think>", "<|ambig|>", "<|ambig|>ext"):
        tokens.append(s)
        token_types.append(3)
    return Tokenizer(tokens=tokens, merges=[], token_types=token_types, pre="gpt-4o",
                     special_ids={"bos": tokens.index("<|bos|>"), "eos": tokens.index("<|eos|>")})


class _SimpleTmpl:
    source = ""

    def render(self, messages, tools=None, **kwargs):
        return "<|bos|>" + "".join(f"<|{m['role']}|>{m['content']}" for m in messages) + "<|assistant|>"


class _HoldEngine:
    max_context = 8192
    info = {"multi": 32}

    def __init__(self):
        self.started = threading.Event()
        self.cancelled = threading.Event()
        self.release = threading.Event()

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, prefill_only=False):
        self.started.set()
        end = time.monotonic() + 5.0
        while time.monotonic() < end:
            if cancel.is_set():
                self.cancelled.set()
                return
            if self.release.wait(0.01):
                break
        yield ord("o")
        yield ord("k")


class TestS20EpollDisconnectWatcher(unittest.TestCase):
    def tearDown(self):
        frontend.use_family(None)

    @unittest.skipUnless(hasattr(select, "epoll"), "Linux epoll test")
    def test_single_epoll_thread_handles_32_sockets_and_instant_cancel(self):
        tok = _make_tok()
        svc = server.Service(_HoldEngine(), tok, _SimpleTmpl(), model_name="test-s20")
        watcher = svc._disconnect_watcher

        pairs = [socket.socketpair() for _ in range(32)]
        cancels = [threading.Event() for _ in range(32)]
        dones = [threading.Event() for _ in range(32)]
        handles = []
        try:
            threads_before = threading.active_count()
            for i, (srv_sock, _cli_sock) in enumerate(pairs):
                c = cancels[i]
                h = watcher.watch(srv_sock, c, dones[i], c.set, 0.25)
                self.assertIsNotNone(h)
                handles.append(h)
            threads_after = threading.active_count()
            # At most 1 centralized strata-epoll-watch thread created for all 32 sockets!
            self.assertLessEqual(threads_after - threads_before, 1)

            # Pipelined non-EOF bytes on socket 0 must NOT trigger disconnect or spin
            pairs[0][1].sendall(b"GET /next")
            time.sleep(0.05)
            self.assertFalse(cancels[0].is_set())

            # Closing peer socket 7 triggers immediate event-driven cancel (well under 150 ms)
            t0 = time.monotonic()
            pairs[7][1].close()
            self.assertTrue(cancels[7].wait(0.20), "epoll did not fire promptly on peer close")
            self.assertLess(time.monotonic() - t0, 0.20)
            # Other sockets remain untouched
            self.assertFalse(cancels[6].is_set())
            self.assertFalse(cancels[8].is_set())

            # Closing socket 0 after pipelined data ALSO still fires via EPOLLRDHUP/HUP
            pairs[0][1].close()
            self.assertTrue(cancels[0].wait(0.20), "socket with prior unread data must still fire on FIN")
        finally:
            for d, h in zip(dones, handles):
                d.set()
                watcher.unwatch(h)
            for a, b in pairs:
                a.close()
                b.close()
        self.assertEqual(len(watcher._entries), 0)

    def test_http_disconnect_and_unwatch_cleanup(self):
        tok = _make_tok()
        eng = _HoldEngine()
        svc = server.Service(eng, tok, _SimpleTmpl(), model_name="test-s20")
        httpd = server.serve(svc, host="127.0.0.1", port=0)
        port = httpd.server_address[1]
        try:
            body = json.dumps({"model": "test-s20", "messages": [{"role": "user", "content": "hi"}], "stream": False}).encode()
            req = (
                b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                + f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
                + body
            )
            s = socket.create_connection(("127.0.0.1", port), timeout=5)
            try:
                s.sendall(req)
                self.assertTrue(eng.started.wait(3.0))
                t0 = time.monotonic()
                s.close()
                self.assertTrue(eng.cancelled.wait(0.5))
                self.assertLess(time.monotonic() - t0, 0.5)
            finally:
                s.close()
            time.sleep(0.05)
            self.assertEqual(len(svc._disconnect_watcher._entries), 0)
        finally:
            eng.release.set()
            httpd.shutdown()
            httpd.server_close()


class TestS20PrefixMemoFastPath(unittest.TestCase):
    def tearDown(self):
        frontend.use_family(None)

    def test_zero_regex_scans_on_full_and_sibling_hits_and_eviction_cleanup(self):
        tok = _make_tok()
        memo = server._PrefixTokenMemo(tok, max_entries=6)
        shared = "Shared system instructions and schemas. " * 25
        p0 = f"<|bos|><|system|>{shared}<|user|>task 0<|assistant|>"
        p1 = f"<|bos|><|system|>{shared}<|user|>task 1<|assistant|>"
        p2 = f"<|bos|><|system|>{shared}<|user|>task 2<|assistant|>"

        # Cold miss: 1 regex scan
        ids0 = memo.encode(tok, p0, store=True)
        self.assertEqual(ids0, tok.encode(p0, parse_special=True))
        self.assertEqual(memo.misses, 1)
        self.assertEqual(memo.regex_scans, 1)
        self.assertGreater(len(memo._prefix_counts), 0)

        # Full hit: 0 regex scans!
        with mock.patch.object(memo, "_special_re", None):
            ids0_hit = memo.encode(tok, p0, store=True)
        self.assertEqual(ids0_hit, ids0)
        self.assertEqual(memo.full_hits, 1)

        # Sibling prefix hit: 0 full-prompt regex scans, bit-exact!
        ids1 = memo.encode(tok, p1, store=True)
        self.assertEqual(ids1, tok.encode(p1, parse_special=True))
        self.assertEqual(memo.prefix_hits, 1)
        self.assertEqual(memo.regex_scans, 1)

        ids2 = memo.encode(tok, p2, store=True)
        self.assertEqual(ids2, tok.encode(p2, parse_special=True))
        self.assertEqual(memo.prefix_hits, 2)
        self.assertEqual(memo.regex_scans, 1)

        # Evict all prefix entries with plain prompts and confirm _prefix_counts drains to 0
        for i in range(10):
            memo.encode(tok, f"plain unique prompt {i}", store=True)
        self.assertEqual(len(memo._prefix_counts), 0)
        self.assertLessEqual(len(memo._entries), 6)


class TestS20NoteThrottle(unittest.TestCase):
    def tearDown(self):
        frontend.use_family(None)

    def test_note_throttles_status_lock_and_flushes_on_phase_and_finish(self):
        tok = _make_tok()
        svc = server.Service(_HoldEngine(), tok, _SimpleTmpl(), model_name="test-s20")
        st = {"generated": 0, "first_token": None, "phase": "", "tail": ""}
        rate = []
        ev_r = frontend.Event("reasoning", "a")
        ev_c = frontend.Event("content", "b")

        class _CountingLock:
            def __init__(self):
                self._inner = threading.Lock()
                self.acquires = 0

            def __enter__(self):
                self.acquires += 1
                return self._inner.__enter__()

            def __exit__(self, *args):
                return self._inner.__exit__(*args)

        clock = _CountingLock()
        svc.status_lock = clock

        # 50 rapid reasoning tokens in <10 ms: only token 1 should acquire status_lock!
        for i in range(1, 51):
            svc._note(i, [ev_r], st, rate)
        self.assertEqual(clock.acquires, 1)
        self.assertEqual(st["phase"], "thinking")

        # Phase switch reasoning -> content flushes immediately (acquire #2)
        svc._note(51, [ev_c], st, rate)
        self.assertEqual(clock.acquires, 2)
        self.assertEqual(st["phase"], "answering")
        self.assertEqual(st["generated"], 51)
        self.assertEqual(st["tail"], "a" * 50 + "b")

        # More content tokens throttled, then _flush_note commits final count & tail
        for i in range(52, 61):
            svc._note(i, [ev_c], st, rate)
        self.assertEqual(clock.acquires, 2)
        svc._flush_note(st)
        self.assertEqual(clock.acquires, 3)
        self.assertEqual(st["generated"], 60)
        self.assertEqual(st["tail"], "a" * 50 + "b" * 10)


class TestS20DsmlSelfClosingInvoke(unittest.TestCase):
    def tearDown(self):
        frontend.use_family(None)

    def test_self_closing_zero_arg_invoke_streamed_char_by_char(self):
        D = dsml.DSML
        samples = [
            f'<{D} calls>\n<{D} invoke name="submit"/>\n</{D} calls>',
            f'<{D} calls>\n<{D} invoke name="submit" />\n</{D} calls>',
            f'<{D}calls><{D}invoke name="ping"/></{D}calls>',
            f'Sure.<{D} invoke name="done"/>',
        ]
        for text in samples:
            parser = dsml.DsmlOutputParser(
                thinking=False,
                tools=[{"name": n, "input_schema": {"type": "object", "properties": {}}} for n in ("submit", "ping", "done")],
            )
            evs = []
            for ch in text:
                evs.extend(parser.feed(ch))
            evs.extend(parser.finish())
            calls = [e.call for e in evs if e.kind == "tool_call"]
            self.assertEqual(len(calls), 1, f"failed to parse self-closing call in {text!r}: {evs}")
            self.assertEqual(calls[0].arguments, {})

    def test_mixed_self_closing_and_parameterized_parallel_invokes(self):
        D = dsml.DSML
        text = (
            f'<{D} calls>\n'
            f'<{D} invoke name="ping"/>\n'
            f'<{D} invoke name="get_weather">\n'
            f'<{D} parameter name="city" string="true">Tokyo</{D} parameter>\n'
            f'</{D} invoke>\n'
            f'<{D} invoke name="done" />\n'
            f'</{D} calls>'
        )
        parser = dsml.DsmlOutputParser(
            thinking=False,
            tools=[
                {"name": "ping", "input_schema": {"type": "object", "properties": {}}},
                {"name": "get_weather", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}},
                {"name": "done", "input_schema": {"type": "object", "properties": {}}},
            ],
        )
        evs = parser.feed(text) + parser.finish()
        calls = [e.call for e in evs if e.kind == "tool_call"]
        self.assertEqual([(c.name, c.arguments) for c in calls], [
            ("ping", {}),
            ("get_weather", {"city": "Tokyo"}),
            ("done", {}),
        ])


if __name__ == "__main__":
    unittest.main()
