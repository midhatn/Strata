"""Tests for Wave S15B/C serving hardening:
1. Binary-probed `--kv-host-gb` pass-through in `dsv41_kind.engine_args()`.
2. Bounded byte/file caps, dead-PID stale orphan sweep, concurrent DSI2 inflight protection,
   and double-`prepare()` `.dsi` unlink in `ds_pictures.py` & `server.py` (`_FileStore`).
3. `vLLM#77451` DeepSeek-V4.1 leading system message assistant header parity (`chat_template.jinja` == `dsml.render_v41_prompt`).
4. `Strata ISS #6460` `/v1/messages` & `/v1/messages/count_tokens` near-limit unasked-thinking disablement
   even when the server has a default `reasoning_effort` (DeepSeek-V4.1 + generic).
"""
from __future__ import annotations

import http.client
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from PIL import Image

SERVE_DIR = Path(__file__).resolve().parent
TERMINAL_DIR = SERVE_DIR.parent
for p in (str(TERMINAL_DIR), str(TERMINAL_DIR / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

from serve import ds_pictures, dsml, dsv41_kind, frontend, server  # noqa: E402


def _png_bytes(w: int, h: int, color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="PNG")
    return buf.getvalue()


class Dsv41KvHostGbTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        self.model = self.root / "DeepSeek-V4.1-Flash-1214-IQ1_M.gguf"
        self.model.write_bytes(b"gguf")
        self.new_exe = self.root / "strata-dsv41-new"
        self.new_exe.write_bytes(b"\x7fELF...usage [--kv-host-gb GB]...")
        self.old_exe = self.root / "strata-dsv41-old"
        self.old_exe.write_bytes(b"\x7fELF...usage [--ssd-cache GB]...")
        self.wrapper_exe = self.root / "strata-dsv41-wrap.sh"
        self.wrapper_exe.write_text("#!/bin/sh\necho 'usage: --kv-host-gb GB'\n", encoding="utf-8")
        self.wrapper_exe.chmod(self.wrapper_exe.stat().st_mode | stat.S_IXUSR)

    def tearDown(self):
        self.td.cleanup()

    def test_binary_probe_elf_and_wrapper(self):
        self.assertTrue(dsv41_kind.kv_host_gb_supported(str(self.new_exe)))
        self.assertFalse(dsv41_kind.kv_host_gb_supported(str(self.old_exe)))
        self.assertTrue(dsv41_kind.kv_host_gb_supported(str(self.wrapper_exe)))
        self.assertIsNone(dsv41_kind.kv_host_gb_supported(None))
        self.assertIsNone(dsv41_kind.kv_host_gb_supported(str(self.root / "missing")))

    def test_pass_through_and_strip_for_old_binary(self):
        cfg = {
            "arch": "deepseek41",
            "args": ["--model", str(self.model), "--kv-host-gb", "100"],
        }
        new_args = dsv41_kind.engine_args(cfg, exe=str(self.new_exe), announce=False)
        self.assertIn("--kv-host-gb", new_args)
        self.assertEqual(new_args[new_args.index("--kv-host-gb") + 1], "100")

        old_args = dsv41_kind.engine_args(cfg, exe=str(self.old_exe), announce=False)
        self.assertNotIn("--kv-host-gb", old_args)
        self.assertNotIn("100", old_args)

    def test_env_and_conversation_cache_mib_promotion(self):
        # Promote --conversation-cache-mib to --kv-host-gb ONLY when binary supports it
        cfg_mib = {
            "arch": "deepseek41",
            "args": ["--model", str(self.model), "--conversation-cache-mib", "102400"],
        }
        new_args = dsv41_kind.engine_args(cfg_mib, exe=str(self.new_exe), announce=False)
        self.assertNotIn("--conversation-cache-mib", new_args)
        self.assertEqual(new_args[new_args.index("--kv-host-gb") + 1], "100")

        old_args = dsv41_kind.engine_args(cfg_mib, exe=str(self.old_exe), announce=False)
        self.assertNotIn("--conversation-cache-mib", old_args)
        self.assertNotIn("--kv-host-gb", old_args)

        # Promote DS4_KV_HOST_GB from cfg env when supported
        cfg_env = {
            "arch": "deepseek41",
            "args": ["--model", str(self.model)],
            "env": {"DS4_KV_HOST_GB": "80"},
        }
        env_args = dsv41_kind.engine_args(cfg_env, exe=str(self.new_exe), announce=False)
        self.assertEqual(env_args[env_args.index("--kv-host-gb") + 1], "80")

        # Explicit kv_host_gb=0 disables even if --kv-host-gb was in args
        cfg_off = {
            "arch": "deepseek41",
            "args": ["--model", str(self.model), "--kv-host-gb", "100"],
            "kv_host_gb": 0,
        }
        off_args = dsv41_kind.engine_args(cfg_off, exe=str(self.new_exe), announce=False)
        self.assertNotIn("--kv-host-gb", off_args)


class BoundedCacheAndOrphanSweepTests(unittest.TestCase):
    def test_ds_pictures_dead_pid_sweep_preserves_live_pid(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Obtain a guaranteed-dead PID by spawning and waiting on a tiny child
            dead_proc = subprocess.Popen([sys.executable, "-c", "pass"])
            dead_pid = dead_proc.pid
            dead_proc.wait()
            live_pid = os.getpid()

            dead_dsi = root / f"strata-ds-pics-p{dead_pid}-dead1.dsi"
            dead_cache = root / f"strata-ds-cache-p{dead_pid}-dead2.dsi"
            dead_rgb = root / f"strata-ds-rgb-p{dead_pid}-abcd-42x42.rgb"
            live_dsi = root / f"strata-ds-pics-p{live_pid}-live1.dsi"
            unrelated = root / "keep-me.dsi"
            for f in (dead_dsi, dead_cache, dead_rgb, live_dsi, unrelated):
                f.write_bytes(b"data")

            pics = ds_pictures.DsPictures(image_token=999, tmp_dir=root, dsi2=True)
            try:
                self.assertFalse(dead_dsi.exists())
                self.assertFalse(dead_cache.exists())
                self.assertFalse(dead_rgb.exists())
                self.assertTrue(live_dsi.exists())
                self.assertTrue(unrelated.exists())
            finally:
                pics.clear_caches()

    def test_ds_pictures_env_caps_and_inflight_protection(self):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.dict(os.environ, {
                "STRATA_DSI_CACHE_MIB": "2",
                "STRATA_RGB_CACHE_MIB": "1",
                "STRATA_RGB_CACHE_ENTRIES": "2",
            }):
                pics = ds_pictures.DsPictures(image_token=999, tmp_dir=td, dsi2=True)
            try:
                self.assertEqual(pics._dsi_max_bytes, 2 << 20)
                self.assertEqual(pics._rgb_max_bytes, 1 << 20)
                self.assertEqual(pics._rgb_max_entries, 2)
                imgs = [_png_bytes(42, 42, (i * 40, i * 20, 10)) for i in range(4)]
                paths = []
                for im in imgs:
                    _, p = pics.build([1, 999, 2], [im])
                    paths.append(p)
                for p in paths:
                    os.unlink(p)
                # Bounded to <= 2 RGB entries on tmpfs
                self.assertLessEqual(len(pics._rgb_cache), 2)
                self.assertLessEqual(pics._rgb_bytes, 1 << 20)
            finally:
                pics.clear_caches()

    def test_filestore_sweeps_orphans_and_enforces_store_cap(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dead_proc = subprocess.Popen([sys.executable, "-c", "pass"])
            dead_pid = dead_proc.pid
            dead_proc.wait()

            orphan_bin = root / f"file_{'a' * 32}.bin"
            orphan_json = root / f"file_{'b' * 32}.json"
            dead_tmp = root / f"file_{'c' * 32}.bin.{dead_pid}.12345.tmp"
            orphan_bin.write_bytes(b"orphan-blob")
            orphan_json.write_text('{"id":"file_' + "b" * 32 + '"}', encoding="utf-8")
            dead_tmp.write_bytes(b"partial")

            store = server._FileStore(root, max_bytes=200, max_files=10, max_upload_bytes=1024)
            self.assertEqual(store.list()["data"], [])
            self.assertFalse(orphan_bin.exists())
            self.assertFalse(orphan_json.exists())
            self.assertFalse(dead_tmp.exists())

            # Single upload larger than max_bytes rejected with 413
            with self.assertRaises(server.BadBody) as ctx:
                store.put(b"x" * 201, "too_big.bin", "application/octet-stream")
            self.assertEqual(ctx.exception.status, 413)

            # Uploads within cap trigger byte LRU eviction strictly <= max_bytes
            m1 = store.put(b"1" * 120, "one.bin", "application/octet-stream")
            m2 = store.put(b"2" * 120, "two.bin", "application/octet-stream")
            self.assertIsNone(store.get(m1["id"]))
            self.assertEqual(store.read(m2["id"]), b"2" * 120)
            self.assertLessEqual(store._total_bytes, 200)

    def test_prepare_unlinks_previous_embeddings_path(self):
        with tempfile.TemporaryDirectory() as td:
            stale = Path(td) / "first-pass.dsi"
            stale.write_bytes(b"DSI2stale")

            class FakeTok:
                control_tokens = ()

                def encode(self, text, parse_special=True):
                    return [1, 2, 3]

            class FakeEng:
                max_context = 65536
                dsv41_engine = True

            svc = server.Service(FakeEng(), FakeTok(), frontend.ChatTemplate(dsml.FIXTURE_TEMPLATE))
            svc.embeddings.path = str(stale)
            svc.prepare([{"role": "user", "content": "hi"}], None, {"enable_thinking": False}, 64)
            self.assertFalse(stale.exists(), "second prepare() must unlink previous embeddings.path")
            self.assertIsNone(svc.embeddings.path)


class Vllm77451LeadingSystemHeaderTests(unittest.TestCase):
    BOS = "<\uff5cbegin\u2581of\u2581sentence\uff5c>"
    EOS = "<\uff5cend\u2581of\u2581sentence\uff5c>"
    SYS = "<\uff5cSystem\uff5c>"
    USR = "<\uff5cUser\uff5c>"
    ASST = "<\uff5cAssistant\uff5c>"

    @classmethod
    def setUpClass(cls):
        cls.tpl = frontend.ChatTemplate(dsml.FIXTURE_TEMPLATE)

    def _render_both(self, messages, **kwargs):
        py_out = dsml.render_v41_prompt(messages, **kwargs)
        jinja_out = self.tpl.template.render(
            messages=messages,
            tools=kwargs.get("tools"),
            add_generation_prompt=kwargs.get("add_generation_prompt", False),
            **{k: v for k, v in kwargs.items() if k not in ("tools", "add_generation_prompt")},
        )
        self.assertEqual(py_out, jinja_out)
        return py_out

    def test_system_only_generation_headers(self):
        msgs = [{"role": "system", "content": "You are helpful."}]
        self.assertEqual(
            self._render_both(msgs, thinking=False, add_generation_prompt=True),
            f"{self.BOS}{self.SYS}You are helpful.{self.ASST}</think>",
        )
        self.assertEqual(
            self._render_both(msgs, thinking=True, reasoning_effort="low", add_generation_prompt=True),
            f"{self.BOS}{self.SYS}Reasoning Effort: 50 "
            "(range 1-100, the higher the value, the more thorough the reasoning)\n\n"
            f"You are helpful.{self.ASST}<think>",
        )
        self.assertEqual(
            self._render_both(msgs, thinking=False, add_generation_prompt=False),
            f"{self.BOS}{self.SYS}You are helpful.",
        )

    def test_leading_system_before_assistant_gets_header(self):
        msgs = [
            {"role": "system", "content": "policy"},
            {"role": "assistant", "content": "hello"},
        ]
        self.assertEqual(
            self._render_both(msgs, thinking=False, add_generation_prompt=False),
            f"{self.BOS}{self.SYS}policy{self.ASST}</think>hello{self.EOS}",
        )
        self.assertEqual(
            self._render_both(msgs + [{"role": "user", "content": "question"}], thinking=True, add_generation_prompt=True),
            f"{self.BOS}{self.SYS}Reasoning Effort: 75 "
            "(range 1-100, the higher the value, the more thorough the reasoning)\n\n"
            f"policy{self.ASST}</think>hello{self.EOS}"
            f"{self.USR}question{self.ASST}<think>",
        )

    def test_normal_system_then_user_unchanged(self):
        msgs = [
            {"role": "system", "content": "policy"},
            {"role": "user", "content": "hi"},
        ]
        out = self._render_both(msgs, thinking=False, add_generation_prompt=True)
        self.assertEqual(
            out,
            f"{self.BOS}{self.SYS}policy{self.USR}hi{self.ASST}</think>",
        )


class Issue6460ServerDefaultEffortTests(unittest.TestCase):
    """#6460: near-limit unasked thinking on /v1/messages & /v1/messages/count_tokens must still turn off
    when the server supplies a default `reasoning_effort` (e.g. DeepSeek-V4.1 default `reasoning_effort: max`)."""

    def setUp(self):
        self._prev_family = frontend._FAMILY
        frontend.use_family("deepseek41")

    def tearDown(self):
        frontend.use_family(self._prev_family)

    def _run_http(self, server_effort: str, body: dict, path: str = "/v1/messages"):
        captured = []
        tpl = frontend.ChatTemplate(dsml.FIXTURE_TEMPLATE)

        class FakeTok:
            control_tokens = ()

            def encode(self, text, parse_special=True):
                # Repeat tokens proportional to text so ~60K prompt triggers >=85% of 65536 context
                if "<think>" in text:
                    return [1] * (len(text) // 4 + 100)
                return [2] * (len(text) // 4 + 50)

            def decode(self, ids):
                return "summary"

        class FakeEngine:
            max_context = 65536
            dsv41_engine = True
            info = {"multi": 1}

            def generate(self, ids, **kw):
                return iter([])

        svc = server.Service(FakeEngine(), FakeTok(), tpl, model_name="deepseek-v4.1-flash")
        svc.set_family("deepseek41")
        svc.shared = {"reasoning_effort": server_effort}
        svc.load = lambda: None

        orig_prepare = svc.prepare

        def spy_prepare(messages, tools, kw, max_new, force=None, req=None, cancel=None):
            ids, thinking, mn = orig_prepare(messages, tools, kw, max_new, force=force, req=req, cancel=cancel)
            captured.append((dict(kw), thinking, len(ids)))
            return ids, thinking, mn

        svc.prepare = spy_prepare
        fake_events = [
            ("message_start", {"type": "message_start", "message": {"id": "m1", "type": "message", "role": "assistant",
                               "model": "deepseek-v4.1-flash", "content": [], "stop_reason": None,
                               "usage": {"input_tokens": 1, "output_tokens": 1}}}),
            ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}}),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}}),
            ("message_stop", {"type": "message_stop"}),
        ]

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(svc))
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            with mock.patch.object(server, "anthropic_events", return_value=iter(fake_events)):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                conn.request("POST", path, body=json.dumps(body).encode("utf-8"),
                             headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                raw = resp.read()
                conn.close()
                return resp.status, json.loads(raw.decode("utf-8")), captured
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_near_limit_disables_server_inherited_effort_and_matches_count_tokens(self):
        big_prompt = "a" * 240000  # ~60K tokens >= 85% of 65536
        req = {"model": "deepseek-v4.1-flash", "max_tokens": 1024, "messages": [{"role": "user", "content": big_prompt}]}

        st, _, calls = self._run_http("max", req, "/v1/messages")
        self.assertEqual(st, 200)
        self.assertEqual(len(calls), 2, "must re-prepare without thinking when client did not ask for thinking")
        self.assertTrue(calls[0][1])
        self.assertFalse(calls[1][1], "DeepSeek-V4.1 near-limit compaction must disable inherited server effort")
        self.assertEqual(calls[1][0].get("enable_thinking"), False)
        self.assertNotIn("reasoning_effort", calls[1][0])

        # /v1/messages/count_tokens must report the exact same no-thinking prompt token count
        st_c, body_c, _ = self._run_http("max", req, "/v1/messages/count_tokens")
        self.assertEqual(st_c, 200)
        self.assertEqual(body_c["input_tokens"], calls[1][2])

    def test_near_limit_honors_explicit_client_effort_and_short_keeps_server_effort(self):
        big_prompt = "a" * 240000
        explicit_req = {
            "model": "deepseek-v4.1-flash",
            "max_tokens": 1024,
            "output_config": {"effort": "high"},
            "messages": [{"role": "user", "content": big_prompt}],
        }
        st, _, calls = self._run_http("max", explicit_req, "/v1/messages")
        self.assertEqual(st, 200)
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0][1], "explicit client effort must remain enabled even near limit")

        short_req = {"model": "deepseek-v4.1-flash", "max_tokens": 1024, "messages": [{"role": "user", "content": "hi"}]}
        st_s, _, calls_s = self._run_http("max", short_req, "/v1/messages")
        self.assertEqual(st_s, 200)
        self.assertEqual(len(calls_s), 1)
        self.assertTrue(calls_s[0][1], "short request must still inherit server default effort")


if __name__ == "__main__":
    unittest.main()
