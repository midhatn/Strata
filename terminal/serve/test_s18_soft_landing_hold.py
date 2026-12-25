"""Tests for Wave S18-F (hold=N:ID + hold_brake=M on strata-dsv41):
1. READY ... stop hold holdb multi=N advertises can_hold & can_hold_batch cleanly.
2. reasoning_soft_landing=True sends hold=(budget+grace):think_end_id and
   hold_brake=(note_at-thought) on Pass 1, hold_brake=(budget-thought) on Pass 2,
   and neither on Pass 3 (answer).
3. Simulated DSpark multi-token drafting engine verifies that with hold + hold_brake:
   - Draft bursts run at full width before hold_brake, clamp exactly onto hold_brake,
     and drop to 1-tok exact steps inside the sentence-search window.
   - Pass 2 (after landing note) and Pass 3 (after wrap-up) achieve 100.0% in-place
     KV prefix continuation (reused == len(prompt + seg) or len - 1, zero re-prefill
     back to prompt_end!).
   - Natural </think> inside a burst immediately clears hold/brake so the answer
     resumes full DSpark drafting without stopping early.
   - Reaching budget+grace with no sentence end terminates cleanly with finish="hold"
     and exact 100% KV reuse on wrap-up.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import textwrap
import threading
import unittest
from pathlib import Path

SERVE_DIR = Path(__file__).resolve().parent
TERMINAL_DIR = SERVE_DIR.parent
for p in (str(TERMINAL_DIR), str(TERMINAL_DIR / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

import strata_tokenizer as ST  # noqa: E402
from serve import dsml, dsv41_kind, frontend, server  # noqa: E402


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


# Fake strata-dsv41 subprocess mirroring ds4_main.cpp hold + hold_brake + DSpark burst + exact KV tracking
FAKE_HOLD_ENGINE = textwrap.dedent(
    """\
    #!{py}
    import array, json, os, sys
    from pathlib import Path

    # Probe markers: GENIB REST_ADD OK WARM 0
    log_path = Path(os.environ["FAKE_HOLD_LOG"])
    scenario = os.environ.get("FAKE_HOLD_SCENARIO", "soft_land_sentence")
    THINK_END_ID = 262  # </think> in _make_mini_tok()
    DRAFT_BLOCK = 6

    def note(obj):
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(obj) + "\\n")

    print("INFO multi=4", flush=True)
    print("READY 16384 stop hold holdb multi=4", flush=True)

    # Track single-slot KV tokens in the simulated engine (mirrors m.tokens())
    kv_tokens = []
    pass_idx = 0

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        if line == "QUIT":
            break
        if line.startswith("STOP"):
            continue
        if not line.startswith(("GEN ", "GENB ")):
            continue
        parts = line.split()
        max_new = int(parts[1])
        rid = 1
        hold_n = 0
        hold_end = -1
        hold_brake = 0
        ids = []
        for tok in parts[2:]:
            if "=" not in tok:
                ids = [int(x) for x in tok.split(",") if x]
                break
            k, v = tok.split("=", 1)
            if k == "rid":
                rid = int(v)
            elif k == "hold" and ":" in v:
                a, b = v.split(":", 1)
                hold_n, hold_end = int(a), int(b)
            elif k == "hold_brake":
                hold_brake = int(v)
            elif k == "ids_bin":
                a = array.array("i")
                a.frombytes(Path(v).read_bytes())
                if sys.byteorder != "little":
                    a.byteswap()
                ids = a.tolist()

        pass_idx += 1
        # Exact LCP vs resident KV state (mirrors ds4_main.cpp:1471 & L1538)
        n_state = len(kv_tokens)
        c = 0
        while c < n_state and c < len(ids) and kv_tokens[c] == ids[c]:
            c += 1
        continued = (n_state > 0 and c == n_state and n_state < len(ids))
        reused = n_state if continued else 0
        # Prefill new suffix into kv_tokens
        kv_tokens = list(ids)

        if scenario == "soft_land_sentence":
            if pass_idx == 1:
                stream_ids = list(("Step one done. " * 30).encode("ascii"))
            elif pass_idx == 2:
                stream_ids = list(("Finishing plan now. " * 15).encode("ascii"))
            else:
                stream_ids = list(b"Final answer ok.")
        elif scenario == "soft_land_grace_hold":
            if pass_idx == 1:
                # No sentence end anywhere in pass 1 -> engine must stop cleanly at hold_n (budget+grace) with finish="hold"
                stream_ids = list(("abcdefg " * 60).encode("ascii"))
            else:
                stream_ids = list(b"Wrapped answer.")
        elif scenario == "natural_think_end":
            # Emits </think> at token 20 (well before hold_n=332), then 40 answer tokens
            stream_ids = list(b"Quick thought done.") + [THINK_END_ID] + list(b"Natural answer stays fast with DSpark!")
        else:
            stream_ids = list(b"ok")

        # Simulate HoldState exactly as ds4_hold_s18.hpp
        hold_active = (hold_n > 0 and hold_end >= 0)
        hold_rem = hold_n if hold_active else 0
        brake = hold_brake if hold_active and hold_brake > 0 else 0
        produced = 0
        finish = "stop" if pass_idx >= 3 or scenario == "natural_think_end" else "length"
        cursor = 0
        max_burst_after_brake = 0
        max_burst_after_think_end = 0
        saw_think_end = False

        # First sampled token (not yet fed into kv_tokens)
        tok = stream_ids[cursor]
        cursor += 1
        got = []
        while True:
            print(f"T {{rid}} {{tok}}", flush=True)
            produced += 1
            if hold_active:
                if tok == hold_end:
                    hold_active = False
                    saw_think_end = True
                    hold_rem = 0
                    brake = 0
                else:
                    hold_rem -= 1
                    if hold_rem <= 0:
                        hold_active = False
                        finish = "hold"
                        break
            if produced >= max_new or (not got and cursor >= len(stream_ids)):
                if not got and cursor >= len(stream_ids):
                    finish = "stop"
                break
            if not got:
                raw_room = min(max_new - produced, len(stream_ids) - cursor)
                if hold_active:
                    cap = min(raw_room, hold_rem)
                    if brake > 0:
                        cap = 1 if produced >= brake else min(cap, brake - produced)
                    room = max(1, cap)
                else:
                    room = raw_room
                burst = min(room, 1 + DRAFT_BLOCK)
                if hold_active and brake > 0 and produced >= brake:
                    max_burst_after_brake = max(max_burst_after_brake, burst)
                if saw_think_end:
                    max_burst_after_think_end = max(max_burst_after_think_end, burst)
                # Feed `tok` + `burst-1` drafts into kv_tokens, sample `next`
                kv_tokens.append(tok)
                for _ in range(burst - 1):
                    dt = stream_ids[cursor]
                    cursor += 1
                    kv_tokens.append(dt)
                    got.append(dt)
                nxt = stream_ids[cursor]
                cursor += 1
                got.append(nxt)
                got.reverse()
            tok = got.pop()
            # Stop simulation right at sentence end for soft_land_sentence pass 1 & 2 to mimic server.py STOP <rid>
            if scenario == "soft_land_sentence" and hold_active and brake > 0 and produced >= brake and tok == ord("."):
                # Server breaks on '.' right after we print it; emit '.' and step 1 token (simulating 1-step IPC overlap)
                print(f"T {{rid}} {{tok}}", flush=True)
                produced += 1
                kv_tokens.append(tok)
                finish = "cancel"
                break

        note({{
            "pass": pass_idx,
            "rid": rid,
            "prompt_len": len(ids),
            "prev_kv_len": n_state,
            "lcp": c,
            "continued": continued,
            "reused": reused,
            "hold_n": hold_n,
            "hold_end": hold_end,
            "hold_brake": hold_brake,
            "produced": produced,
            "finish": finish,
            "kv_len_after": len(kv_tokens),
            "max_burst_after_brake": max_burst_after_brake,
            "max_burst_after_think_end": max_burst_after_think_end,
        }})
        print(f"DONE {{rid}} {{produced}} {{len(ids)}} 2.0 5.0 {{finish}} 0 0 {{reused}} 0 0", flush=True)
    """
)


class WaveS18SoftLandingHoldTests(unittest.TestCase):
    def setUp(self):
        self.tok = _make_mini_tok()
        self.tpl = frontend.ChatTemplate(dsml.FIXTURE_TEMPLATE)

    def tearDown(self):
        frontend.use_family(None)

    def _run_scenario(self, scenario: str, req_extra: dict):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            exe = d / "strata-dsv41-hold-fake"
            log = d / "hold.jsonl"
            exe.write_text(FAKE_HOLD_ENGINE.format(py=sys.executable), encoding="utf-8")
            exe.chmod(0o755)
            dsv41_kind._GENB_PROBE_CACHE.clear()
            env = {**os.environ, "FAKE_HOLD_LOG": str(log), "FAKE_HOLD_SCENARIO": scenario}
            eng = server.StrataEngine(str(exe), ["--model", "m.gguf", "--parallel", "4"], str(d), None, env)
            try:
                self.assertTrue(eng.dsv41_engine)
                self.assertTrue(eng.can_hold)
                self.assertTrue(eng.can_hold_batch)
                self.assertEqual(eng.dsv41_multi, 4)

                svc = server.Service(eng, self.tok, self.tpl, model_name="deepseek-v4.1-flash")
                svc.set_family("deepseek41")
                req = {
                    "model": "deepseek-v4.1-flash",
                    "reasoning_soft_landing": True,
                    "thinking_budget": 300,
                    "max_tokens": 2048,
                    **req_extra,
                }
                ids, thinking, max_new = svc.prepare(
                    [{"role": "user", "content": "check hold and soft landing"}], None, {}, 2048, req=req,
                )
                self.assertTrue(thinking)
                events = list(svc.run(ids, thinking, None, max_new, req, threading.Event()))
                recs = [json.loads(ln) for ln in log.read_text(encoding="utf-8").splitlines() if ln.strip()]
                return events, recs
            finally:
                eng.close()

    def test_soft_landing_passes_preserve_100pct_kv_and_brake_drafts(self):
        events, recs = self._run_scenario("soft_land_sentence", {})
        self.assertEqual(len(recs), 3, f"expected 3 passes (note + wrap + answer), got {recs}")

        # Pass 1: hold = budget(300) + grace(32) = 332, hold_brake = note_at(172)
        p1, p2, p3 = recs
        self.assertEqual(p1["hold_n"], 332)
        self.assertEqual(p1["hold_end"], 262)
        self.assertEqual(p1["hold_brake"], 172)
        self.assertLessEqual(p1["max_burst_after_brake"], 1)

        # Pass 2 (after landing note): 100% in-place KV continuation (0 thinking tokens discarded!)
        self.assertTrue(p2["continued"], f"Pass 2 lost KV continuation: {p2}")
        self.assertEqual(p2["reused"], p2["prev_kv_len"])
        self.assertGreater(p2["reused"], p1["prompt_len"] + 150)
        self.assertGreater(p2["hold_n"], 0)
        self.assertGreater(p2["hold_brake"], 0)
        self.assertLessEqual(p2["max_burst_after_brake"], 1)

        # Pass 3 (answer after wrap-up): 100% in-place KV continuation & NO hold/brake (full DSpark!)
        self.assertTrue(p3["continued"], f"Pass 3 lost KV continuation: {p3}")
        self.assertEqual(p3["reused"], p3["prev_kv_len"])
        self.assertEqual(p3["hold_n"], 0)
        self.assertEqual(p3["hold_brake"], 0)

        answer = "".join(ev.text for kind, ev in events if kind == "event" and ev.kind == "content")
        self.assertIn("Final answer ok.", answer)

    def test_grace_exhaustion_stops_with_finish_hold_and_100pct_kv_reuse(self):
        events, recs = self._run_scenario("soft_land_grace_hold", {})
        self.assertEqual(len(recs), 2, f"expected 2 passes (hold at grace end -> answer), got {recs}")
        p1, p2 = recs
        self.assertEqual(p1["finish"], "hold")
        self.assertEqual(p1["produced"], 332)
        self.assertTrue(p2["continued"], f"Wrap pass after finish=hold must reuse 100% KV: {p2}")
        self.assertEqual(p2["reused"], p2["prev_kv_len"])
        answer = "".join(ev.text for kind, ev in events if kind == "event" and ev.kind == "content")
        self.assertIn("Wrapped answer.", answer)

    def test_natural_think_end_clears_hold_and_keeps_full_dspark_answer(self):
        events, recs = self._run_scenario("natural_think_end", {})
        self.assertEqual(len(recs), 1, f"natural </think> must finish in 1 pass, got {recs}")
        p1 = recs[0]
        self.assertEqual(p1["finish"], "stop")
        self.assertGreater(p1["max_burst_after_think_end"], 1, "answer after natural </think> must resume full DSpark burst")
        answer = "".join(ev.text for kind, ev in events if kind == "event" and ev.kind == "content")
        self.assertIn("Natural answer stays fast with DSpark!", answer)


if __name__ == "__main__":
    unittest.main()
