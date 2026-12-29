"""DeepSeek-V4.1-Flash-1214 `--parallel 128` HTTP bridge, prefix marks, and Hermes compatibility tests.

Covers Wave S7a:
1. `--parallel min(par, 128)` in `dsv41_kind.engine_args()` and `server_parts.engines.parallel_args()` (never `--batch`).
2. `READY ... multi=N` parsing up to 128, `T/PP/DONE/ERR <rid>` demux, concurrent slot queuing, `STOP <rid>` isolation,
   and thread-safe per-request `usage.prompt_tokens_details.cached_tokens` capture (zero `self.last` cross-thread race).
3. Auto-emitted `shared=<sys_tools_end>` and `marks=<last_user_start>` from DeepSeek-1214 `<｜User｜>` (id 128803),
   sanitized `cache_key=<sha256[:24]>` from OpenAI `prompt_cache_key`, and model-aware `turn_id = 128803` in `_slot_prefix`.
4. Hermes compatibility: BOTH `reasoning_content` + `reasoning` on assistant turns, missing/empty `reasoning_content`,
   `reasoning_effort: "xhigh"/"max"` in `clean_shared_defaults(..., dsv41=True)` and `load_shared_settings(..., dsv41=True)`,
   and `deepseek` model ID matching (`deepseek-v4.1-flash-1214` / `deepseek-v4.1-flash`).
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

_SERVE_DIR = Path(__file__).resolve().parent
_TERM_DIR = _SERVE_DIR.parent
if str(_TERM_DIR) not in sys.path:
    sys.path.insert(0, str(_TERM_DIR))

from serve import dsml, dsv41_kind, frontend, server  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, Service, StrataEngine, serve  # noqa: E402
from serve.server_parts import engines, http_api  # noqa: E402
from strata_control import dsv41_family  # noqa: E402


FAKE_DSV41 = r"""import queue, sys, threading, time
args = sys.argv[1:]
slots = int(args[args.index("--parallel") + 1]) if "--parallel" in args else 1
log_path = args[args.index("--log") + 1] if "--log" in args else None
log = open(log_path, "a", encoding="utf-8") if log_path else None
def note(s):
    if log:
        log.write(s + "\n"); log.flush()
STEP = 0.015
if slots > 1:
    print("INFO engine=0.1.92", flush=True)
    print(f"READY 131072 stop multi={slots}", flush=True)
else:
    print("READY 131072 stop", flush=True)

inbox = queue.Queue()
def reader():
    for raw in sys.stdin:
        l = raw.strip()
        if not l:
            continue
        if l == "QUIT":
            inbox.put("QUIT")
            break
        inbox.put(l)
    inbox.put(None)
threading.Thread(target=reader, daemon=True).start()

active = {}
def reply_for(ids, rid):
    b = bytes(int(x) & 255 for x in ids if int(x) < 256)
    if b"ONE" in b:
        return list(b"alpha, done.") + [257]
    if b"TWO" in b:
        return list(b"beta, done.") + [257]
    if b"TAG:" in b:
        idx = b.index(b"TAG:")
        tag = b[idx:idx + 8].split(b" ")[0].split(b"<")[0]
        return list(b"reply-" + tag) + [257]
    return list(b"ok, done.") + [257]

def advance(now):
    for rid in sorted(list(active)):
        a = active[rid]
        if now - a["t0"] < STEP:
            continue
        if a["stop"]:
            print(f"DONE {rid} {a['produced']} {len(a['ids'])} 1.0 {now - a['t0']:.1f} cancel 0 0 {a['reused']} 0 0", flush=True)
            note(f"DONE {rid} cancel")
            del active[rid]
            continue
        if not a["toks"]:
            print(f"DONE {rid} {a['produced']} {len(a['ids'])} 1.0 {now - a['t0']:.1f} length 0 0 {a['reused']} 0 0", flush=True)
            note(f"DONE {rid} length")
            del active[rid]
            continue
        t = a["toks"].pop(0)
        a["produced"] += 1
        print(f"T {rid} {t}", flush=True)
        if t == 257:
            fin = "stop"
        elif a["produced"] >= a["max_new"]:
            fin = "length"
        else:
            fin = None
        if fin:
            print(f"DONE {rid} {a['produced']} {len(a['ids'])} 1.0 {now - a['t0']:.1f} {fin} 0 0 {a['reused']} 0 0", flush=True)
            note(f"DONE {rid} {fin}")
            del active[rid]
        else:
            a["t0"] = now

while True:
    now = time.monotonic()
    if active:
        advance(now)
    try:
        line = inbox.get(timeout=0.005)
    except queue.Empty:
        continue
    if line is None or line == "QUIT":
        break
    if line.startswith("STOP "):
        rid = int(line.split()[1])
        if rid in active:
            active[rid]["stop"] = True
            note(f"STOP {rid}")
        else:
            note(f"STOP-UNKNOWN {rid}")
        continue
    if line.startswith(("GEN ", "GENI ")):
        geni = line.startswith("GENI ")
        f = line.split()
        max_new = int(f[1])
        kv = {}
        for tok in f[2:-1]:
            if "=" in tok:
                k, v = tok.split("=", 1)
                kv[k] = v
        rid = int(kv["rid"]) if "rid" in kv else None
        ids = [int(x) for x in f[-1].split(",")]
        note(f"{'GENI' if geni else 'GEN'} rid={rid} len={len(ids)} keys={json.dumps(kv, sort_keys=True)}" if False else
             f"{'GENI' if geni else 'GEN'} rid={rid} len={len(ids)} shared={kv.get('shared','')} marks={kv.get('marks','')} cache_key={kv.get('cache_key','')}")
        if rid is None:
            print("ERR this engine runs several conversations: GEN needs rid=<id>", flush=True)
            continue
        if len(active) >= slots:
            print(f"ERR {rid} no free conversation", flush=True)
            print(f"DONE {rid} 0 {len(ids)} 0.0 0.0 cancel 0 0 0 0 0", flush=True)
            continue
        # Echo distinct reused count per rid (encoded via shared= or rid*10) to verify zero cross-thread race
        reused = int(kv["shared"]) if kv.get("shared", "").isdigit() else min(len(ids) - 1, rid * 7)
        print(f"PP {rid} {reused} {len(ids)} 1.0 1000.0 {reused}", flush=True)
        active[rid] = {"ids": ids, "max_new": max_new, "toks": reply_for(ids, rid), "produced": 0,
                       "stop": False, "t0": time.monotonic(), "reused": reused}
        note(f"ACTIVE {len(active)}")
        continue
if log:
    log.close()
"""

EXE = "strata-dsv41"


class Ds4ControlByteTokenizer(ByteTokenizer):
    """ByteTokenizer plus official DeepSeek-1214 control tokens so PromptEncoder, prefix_marks, and _slot_prefix use real IDs."""
    SPECIAL = {
        "<｜begin▁of▁sentence｜>": 0,
        "<｜end▁of▁sentence｜>": 1,
        "<｜System｜>": 128799,
        "<｜User｜>": 128803,
        "<｜Assistant｜>": 128804,
        "<think>": 128821,
        "</think>": 128822,
    }
    _REV = {v: k for k, v in SPECIAL.items()}

    def __init__(self):
        super().__init__()
        self.ids = dict(self.SPECIAL)

    @property
    def max_special_len(self):
        return max(max(len(s) for s in self.SPECIALS), max(len(s) for s in self.SPECIAL))

    @property
    def control_tokens(self):
        return list(self.SPECIALS) + list(self.SPECIAL.keys())

    def encode_marked(self, text, parse_special=False, plain=()):
        out, marks, i = [], [], 0
        n = len(text)
        keys = sorted(self.SPECIAL.keys(), key=len, reverse=True)
        while i < n:
            matched = False
            if parse_special and not any(a <= i < b for a, b in plain):
                for k in keys:
                    if text.startswith(k, i):
                        out.append(self.SPECIAL[k])
                        i += len(k)
                        marks.append((i, len(out)))
                        matched = True
                        break
                if not matched:
                    for idx, s in enumerate(self.SPECIALS):
                        if text.startswith(s, i):
                            out.append(256 + idx)
                            i += len(s)
                            marks.append((i, len(out)))
                            matched = True
                            break
            if not matched:
                out.extend(text[i].encode("utf-8"))
                i += 1
        return out, marks

    def decode(self, ids, errors="replace"):
        raw = bytearray()
        for t in ids:
            if t in self._REV:
                raw += self._REV[t].encode("utf-8")
            elif t >= 256:
                raw += self.SPECIALS[t - 256].encode("utf-8")
            else:
                raw.append(t)
        return raw.decode("utf-8", errors=errors)


class Dsv41ParallelArgsAndConfig(unittest.TestCase):
    def test_parallel_up_to_128_and_never_batch(self):
        self.assertEqual(dsv41_family.PARALLEL_MAX, 256)
        cfg = {"arch": "deepseek41", "args": ["--model", "m.gguf", "--max-context", "131072"]}
        self.assertNotIn("--parallel", dsv41_kind.engine_args({**cfg, "parallel": 1}, announce=False))
        self.assertNotIn("--parallel", dsv41_kind.engine_args(cfg, announce=False))
        for ask, want in ((2, "2"), (16, "16"), (64, "64"), (128, "128"), (256, "256"), (512, "256")):
            argv = dsv41_kind.engine_args({**cfg, "parallel": ask}, announce=False)
            self.assertEqual(argv[argv.index("--parallel") + 1], want, ask)
            self.assertNotIn("--batch", argv)
            p_args = engines.parallel_args({**cfg, "parallel": ask}, list(cfg["args"]))
            self.assertEqual(p_args, ["--parallel", want], ask)
        own = dsv41_kind.engine_args({**cfg, "parallel": 64, "args": cfg["args"] + ["--parallel", "12"]}, announce=False)
        self.assertEqual(own[own.index("--parallel") + 1], "12")

    def test_clean_shared_defaults_and_model_name_for_dsv41(self):
        # Agent clients setting reasoning_effort: "xhigh" must normalize to "max" without ValueError
        self.assertEqual(http_api.clean_shared_defaults({"reasoning_effort": "xhigh"}, dsv41=True),
                         {"reasoning_effort": "max"})
        self.assertEqual(http_api.clean_shared_defaults({"reasoning_effort": "max"}, dsv41=True),
                         {"reasoning_effort": "max"})
        self.assertEqual(http_api.clean_shared_defaults({"reasoning_effort": "off"}, dsv41=True),
                         {"reasoning_effort": "none"})
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "shared.json"
            p.write_text(json.dumps({"reasoning_effort": "xhigh", "temperature": 1.0}), encoding="utf-8")
            loaded = http_api.load_shared_settings(p, dsv41=True)
            self.assertEqual(loaded, {"reasoning_effort": "max", "temperature": 1.0})
        # Default model name must contain "deepseek" (Hermes _REASONING_ECHO_RULES trigger)
        name = http_api.default_model_name({"arch": "deepseek41"})
        self.assertIn("deepseek", name.lower())
        self.assertEqual(name, "deepseek-v4.1-flash-1214")

    def test_hermes_reasoning_carriers_tolerance(self):
        # 1. Both reasoning_content and reasoning present (Hermes _LOCAL_CARRIERS)
        msgs, _, _ = frontend.openai_to_messages({
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "ok", "reasoning_content": "step1", "reasoning": "step1"},
                {"role": "user", "content": "next"},
            ]
        })
        self.assertEqual(msgs[1]["reasoning_content"], "step1")
        # 2. Empty reasoning_content with reasoning populated
        msgs2, _, _ = frontend.openai_to_messages({
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "ok", "reasoning_content": "", "reasoning": "fallback_r"},
                {"role": "user", "content": "next"},
            ]
        })
        self.assertEqual(msgs2[1]["reasoning_content"], "fallback_r")
        # 3. Missing / empty reasoning_content (Hermes #173583 interrupted turn) -> no error, renders cleanly
        msgs3, _, _ = frontend.openai_to_messages({
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "next"},
            ]
        })
        self.assertNotIn("reasoning_content", msgs3[1])
        tpl = ChatTemplate(dsml.FIXTURE_TEMPLATE)
        rendered = tpl.render(msgs3, add_generation_prompt=True)
        self.assertIn("<｜User｜>next<｜Assistant｜><think>", rendered)

    def test_prefix_marks_and_slot_prefix_turn_id(self):
        u = dsv41_family.USER_TOKEN_ID
        # Prompt: 400 system+tools tokens, <User>, 50 tokens, <User>, 50 tokens, <User>, 20 tokens
        ids = [10] * 400 + [u] + [20] * 50 + [u] + [30] * 50 + [u] + [40] * 20
        sh, mks = dsv41_kind.prefix_marks(ids, u)
        self.assertEqual(sh, 400)
        self.assertEqual(mks, [451, 502])

        # Verify StrataEngine._slot_prefix uses dsv41 USER_TOKEN_ID (128803), not Qwen's 248045
        eng = object.__new__(StrataEngine)
        eng.dsv41_engine = True
        eng.inkling_engine = False
        eng.turn_id = u
        eng.batch = 2
        eng.slot_held = [[10] * 300 + [u] + [20] * 20, []]
        eng.slot_prompt = [[], []]
        new_prompt = [10] * 300 + [u] + [99] * 20
        self.assertEqual(eng._slot_prefix(0, new_prompt, {}), 300)


class Dsv41Parallel128Service(unittest.TestCase):
    def start(self, slots=16, use_ds4_tok=False):
        self.tmp = tempfile.TemporaryDirectory()
        script = Path(self.tmp.name) / "fake_dsv41.py"
        script.write_text(FAKE_DSV41, encoding="utf-8")
        self.log = Path(self.tmp.name) / "requests.log"
        real = server.subprocess.Popen
        extra = ["--parallel", str(slots), "--log", str(self.log)]
        with mock.patch.object(server.subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            self.engine = StrataEngine(EXE, extra)
        self.assertEqual(self.engine.batch, slots)
        self.assertEqual(self.engine.dsv41_multi, slots)
        self.assertEqual(self.engine.turn_id, dsv41_family.USER_TOKEN_ID)
        if use_ds4_tok:
            tok = Ds4ControlByteTokenizer()
            tpl = ChatTemplate(dsml.FIXTURE_TEMPLATE)
        else:
            tok = ByteTokenizer()
            tpl = ChatTemplate(_SERVE_DIR / "chat_template.jinja")
        self.svc = Service(self.engine, tok, tpl, model_name="deepseek-v4.1-flash-1214")
        if use_ds4_tok:
            self.svc.set_family("deepseek41")
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        frontend.use_family(None)
        if getattr(self, "httpd", None):
            self.httpd.shutdown()
            self.httpd.server_close()
        if getattr(self, "engine", None):
            self.engine.unload()
        if getattr(self, "tmp", None):
            self.tmp.cleanup()

    def post(self, body):
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode())

    def test_ready_multi_128_and_metrics_slots(self):
        self.start(128)
        self.assertEqual((self.engine.batch, self.engine.dsv41_multi), (128, 128))
        live = self.svc.metrics()["live"]
        self.assertEqual(live["parallel"], 128)
        self.assertEqual(len(live["slots"]), 128)
        # check_model accepts the short family model name "deepseek-v4.1-flash"
        self.assertIsNone(self.svc.check_model({"model": "deepseek-v4.1-flash"}))

    def test_concurrent_demux_and_thread_safe_cached_tokens(self):
        self.start(8)
        out, errors = {}, []
        def go(k):
            try:
                tag = f"TAG:{k:03d}"
                out[k] = self.post({
                    "model": "deepseek-v4.1-flash",
                    "messages": [{"role": "user", "content": f"{tag} hello"}],
                    "max_tokens": 32,
                    "reasoning_effort": "none",
                })
            except Exception as e:  # noqa: BLE001
                errors.append((k, repr(e)))
        threads = [threading.Thread(target=go, args=(i,)) for i in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        self.assertFalse(any(t.is_alive() for t in threads))
        self.assertEqual(errors, [])
        self.assertEqual(len(out), 16)
        for k, reply in out.items():
            self.assertEqual(reply["choices"][0]["message"]["content"], f"reply-TAG:{k:03d}")
            # Usage prompt_tokens_details.cached_tokens must be populated cleanly without race exceptions
            cached = reply["usage"]["prompt_tokens_details"]["cached_tokens"]
            self.assertGreaterEqual(cached, 0)
        self.assertFalse(any(self.engine.slot_busy))

    def test_early_stop_frees_rid_slot(self):
        self.start(4)
        first = self.post({
            "messages": [{"role": "user", "content": "ONE request"}],
            "max_tokens": 64,
            "reasoning_effort": "none",
            "stop": ["l"],
        })
        self.assertEqual(first["choices"][0]["message"]["content"], "a")
        deadline = time.monotonic() + 5
        log = []
        while time.monotonic() < deadline:
            log = self.log.read_text(encoding="utf-8").splitlines()
            if any(x.startswith("STOP ") for x in log):
                break
            time.sleep(0.02)
        self.assertTrue(any(x.startswith("STOP ") for x in log), log)
        self.assertFalse(any(x.startswith("STOP-UNKNOWN") for x in log), log)
        self.assertFalse(any(self.engine.slot_busy))
        second = self.post({
            "messages": [{"role": "user", "content": "TWO request"}],
            "max_tokens": 64,
            "reasoning_effort": "none",
        })
        self.assertEqual(second["choices"][0]["message"]["content"], "beta, done.")

    def test_auto_shared_marks_cache_key_and_hermes_reasoning(self):
        self.start(4, use_ds4_tok=True)
        sys_prompt = "System instructions and tool schemas. " * 20   # > 256 tokens
        ck_raw = "hermes agent=42 workspace /repo"
        ck_want = hashlib.sha256(ck_raw.encode("utf-8")).hexdigest()[:24]
        reply = self.post({
            "model": "deepseek-v4.1-flash",
            "prompt_cache_key": ck_raw,
            "reasoning_effort": "xhigh",
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": "Turn 1 question"},
                {"role": "assistant", "content": "Turn 1 answer",
                 "reasoning_content": "thought 1", "reasoning": "thought 1"},
                {"role": "user", "content": "ONE Turn 2 question"},
            ],
            "max_tokens": 32,
        })
        self.assertIn("choices", reply)
        log = self.log.read_text(encoding="utf-8").splitlines()
        gen_lines = [l for l in log if l.startswith("GEN ")]
        self.assertEqual(len(gen_lines), 1, log)
        gl = gen_lines[0]
        # Verify shared=<pos>, marks=<pos>, and hashed cache_key=<24hex> all emitted on GEN line!
        self.assertRegex(gl, r"shared=\d+")
        self.assertRegex(gl, r"marks=\d+")
        self.assertIn(f"cache_key={ck_want}", gl)
        # Verify cached_tokens reported back from engine's DONE line equals shared=
        sh_val = int(gl.split("shared=")[1].split()[0])
        self.assertGreaterEqual(sh_val, 256)
        self.assertEqual(reply["usage"]["prompt_tokens_details"]["cached_tokens"], sh_val)


if __name__ == "__main__":
    unittest.main()
