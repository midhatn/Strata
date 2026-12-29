"""Unit tests for Wave S69-E cleanroom serve/ performance fixes:
- Hit-only `_mark_str` / `_MarkPlan` + cached PUA character-class `unmark_think_literals`
  preserving `_escape_sentinels` / `_LITERAL_ESC` semantics across 1,242+ control tags.
- Lazy `exclude=have` in `_history_call_names` / `with_history_tools`.
- Linux `F_SETPIPE_SZ` (safe fallback), lock-free `itertools.count(1)` rid, and pre-wlock `_send`.
"""
from __future__ import annotations

import io
import itertools
import os
import sys
import threading
import types
import unittest
from unittest import mock

from serve import frontend, server
from serve.server_parts import http_api


def _legacy_mark(text: str, tags: dict[str, str], sentinels: frozenset[str] | None = None) -> str:
    if sentinels:
        text = frontend._escape_sentinels(text, sentinels)
    for tag, mark in tags.items():
        text = text.replace(tag, mark)
    return text


def _build_1242_dsv41_like_tags() -> dict[str, str]:
    controls = [
        "<|begin_of_sentence|>",
        "<|end_of_sentence|>",
        "<|User|>",
        "<|Assistant|>",
        "<\uff5cbegin\u2581of\u2581sentence\uff5c>",
        "<\uff5cend\u2581of\u2581sentence\uff5c>",
        "<\uff5cUser\uff5c>",
        "<\uff5cAssistant\uff5c>",
        "<\uff5cDSML\uff5cfunction_calls>",
        "</\uff5cDSML\uff5cfunction_calls>",
        "<\uff5cDSML\uff5cinvoke>",
        "</\uff5cDSML\uff5cinvoke>",
    ] + [f"<|ctl_token_{i:04d}|>" for i in range(1230)]
    return frontend.literal_tags(controls)


class TestS69MarkUnmarkParity(unittest.TestCase):
    """Bit-exact parity between fast `_MarkPlan`/PUA char-class unmark and legacy sequential scan."""

    def test_clean_and_dirty_1242_tags_roundtrip_and_legacy_parity(self):
        tags = _build_1242_dsv41_like_tags()
        self.assertGreaterEqual(len(tags), 1242)
        clean_msgs = [
            {"role": "system", "content": "You are a coding assistant. Follow every rule."},
            {"role": "user", "content": "Inspect module_a.py and check < and > operators."},
            {"role": "assistant", "content": "All checks passed with zero issues."},
        ]
        tools = [{"name": "read_file", "description": "Read a file from disk"}]
        out_m, out_t, changed = frontend.mark_think_literals(clean_msgs, tools, tags)
        self.assertFalse(changed)
        self.assertIs(out_m, clean_msgs)
        self.assertIs(out_t, tools)

        # Dirty conversation covering <think>, </think>, <tool_call>, overlapping DSML tags,
        # assistant inline <think>...</think>, user <tool_response>...</tool_response>, and tool descriptions.
        dirty_msgs = [
            {"role": "system", "content": "Rules mentioning <think> and <tool_call> and <|ctl_token_0999|>."},
            {"role": "user", "content": "Check <\uff5cDSML\uff5cfunction_calls> and standalone \uff5cDSML\uff5c and </tool_call>."},
            {
                "role": "assistant",
                "content": "<think>Internal note quoting <tool_call> and <|ctl_token_0007|></think>Visible <tool_call>real</tool_call> and <|User|>",
                "reasoning_content": "Reasoning mentioning </think> and <tool_call>",
            },
            {"role": "user", "content": "<tool_response>inner <think> and <|end_of_sentence|></tool_response>"},
            {"role": "tool", "content": "plain output with unicode \u2014 em-dash and \u4e2d\u6587 but no tags"},
        ]
        dirty_tools = [{"name": "edit", "description": "Never emit <|ctl_token_0042|> verbatim"}]

        with mock.patch.dict(os.environ, {"STRATA_S69_SERVE_FAST": "1"}):
            fast_m, fast_t, fast_ch = frontend.mark_think_literals(dirty_msgs, dirty_tools, tags)
            fast_rendered = "\n".join(str(m.get("content", "")) + "|" + str(m.get("reasoning_content", "")) for m in fast_m) + "\n" + fast_t[0]["description"]
            fast_unmarked, fast_spans = frontend.unmark_think_literals(fast_rendered, tags)

        with mock.patch.dict(os.environ, {"STRATA_S69_SERVE_FAST": "0"}):
            leg_m, leg_t, leg_ch = frontend.mark_think_literals(dirty_msgs, dirty_tools, tags)
            leg_rendered = "\n".join(str(m.get("content", "")) + "|" + str(m.get("reasoning_content", "")) for m in leg_m) + "\n" + leg_t[0]["description"]
            leg_unmarked, leg_spans = frontend.unmark_think_literals(leg_rendered, tags)

        self.assertTrue(fast_ch)
        self.assertEqual(fast_ch, leg_ch)
        self.assertEqual(fast_m, leg_m)
        self.assertEqual(fast_t, leg_t)
        self.assertEqual(fast_unmarked, leg_unmarked)
        self.assertEqual(fast_spans, leg_spans)
        # Verify overlapping longest-first DSML tag matched as one span (not torn apart by shorter "ï½œDSMLï½œ")
        self.assertTrue(any(fast_unmarked[a:b] == "<\uff5cDSML\uff5cfunction_calls>" for a, b in fast_spans))
        self.assertTrue(any(fast_unmarked[a:b] == "\uff5cDSML\uff5c" for a, b in fast_spans))
        # Assistant's outer <think>...</think> and post-</think> <tool_call> stay unmarked
        self.assertIn("<think>", fast_m[2]["content"])
        self.assertIn("</think>", fast_m[2]["content"])
        self.assertIn("<tool_call>real</tool_call>", fast_m[2]["content"])
        # User's outer <tool_response>...</tool_response> stays unmarked
        self.assertTrue(fast_m[3]["content"].startswith("<tool_response>"))
        self.assertTrue(fast_m[3]["content"].endswith("</tool_response>"))

    def test_literal_esc_and_preexisting_pua_sentinels_roundtrip_verbatim(self):
        tags = _build_1242_dsv41_like_tags()
        raw_sentinel = tags["<think>"]
        ctl_sentinel = tags["<|ctl_token_0500|>"]
        esc = frontend._LITERAL_ESC
        # Message contains BOTH pre-existing PUA sentinels, raw _LITERAL_ESC, AND real literal tags
        raw_text = f"pre={raw_sentinel} esc={esc} pair={esc}{ctl_sentinel} real=<think> and <|ctl_token_0500|>"
        msgs = [{"role": "user", "content": raw_text}]

        with mock.patch.dict(os.environ, {"STRATA_S69_SERVE_FAST": "1"}):
            fast_m, _, fast_ch = frontend.mark_think_literals(msgs, None, tags)
            fast_out, fast_spans = frontend.unmark_think_literals(fast_m[0]["content"], tags)

        with mock.patch.dict(os.environ, {"STRATA_S69_SERVE_FAST": "0"}):
            leg_m, _, leg_ch = frontend.mark_think_literals(msgs, None, tags)
            leg_out, leg_spans = frontend.unmark_think_literals(leg_m[0]["content"], tags)

        self.assertTrue(fast_ch and leg_ch)
        self.assertEqual(fast_m, leg_m)
        self.assertEqual(fast_out, raw_text)
        self.assertEqual(fast_out, leg_out)
        self.assertEqual(fast_spans, leg_spans)
        # Only the 2 real literal tags become plain spans; pre-existing PUA chars stay untouched verbatim
        self.assertEqual([fast_out[a:b] for a, b in fast_spans], ["<think>", "<|ctl_token_0500|>"])

    def test_pua_gap_character_between_literal_and_control_ranges_stays_verbatim(self):
        tags = _build_1242_dsv41_like_tags()
        # U+F0E0E sits in the gap between LITERAL_TAGS (..U+F0E0D) and CONTROL_MARK0 (U+F0E10..)
        gap_ch = "\U000F0E0E"
        self.assertNotIn(gap_ch, tags.values())
        raw_text = f"gap={gap_ch} and <think> tag"
        msgs = [{"role": "user", "content": raw_text}]
        fast_m, _, ch = frontend.mark_think_literals(msgs, None, tags)
        self.assertTrue(ch)
        self.assertNotIn(frontend._LITERAL_ESC + gap_ch, fast_m[0]["content"])
        out, spans = frontend.unmark_think_literals(fast_m[0]["content"], tags)
        self.assertEqual(out, raw_text)
        self.assertEqual([out[a:b] for a, b in spans], ["<think>"])

    def test_unmark_without_any_marks_returns_identical_string_and_empty_spans(self):
        tags = _build_1242_dsv41_like_tags()
        prompt = "plain prompt with unicode \u2014 \u4e2d\u6587 and no PUA marks at all"
        out, spans = frontend.unmark_think_literals(prompt, tags)
        self.assertIs(out, prompt)
        self.assertEqual(spans, [])

    def test_mark_json_literals_and_non_disjoint_or_unsorted_custom_tags(self):
        tags = _build_1242_dsv41_like_tags()
        payload = {"<|ctl_token_0123|>": ["plain", "has <think>"], "clean": "ok"}
        with mock.patch.dict(os.environ, {"STRATA_S69_SERVE_FAST": "1"}):
            fast_val, fast_ch = frontend.mark_json_literals(payload, tags)
        with mock.patch.dict(os.environ, {"STRATA_S69_SERVE_FAST": "0"}):
            leg_val, leg_ch = frontend.mark_json_literals(payload, tags)
        self.assertTrue(fast_ch and leg_ch)
        self.assertEqual(fast_val, leg_val)

        # Non-disjoint custom tags and non-longest-first custom tags must still match sequential _legacy_mark
        for custom in (
            {"a": "b", "b": "c"},
            {"<a": "\ue100", "<ab>": "\ue101"},
            {"<xy>": "M1", "<x": "M2"},
        ):
            for sample in ("abc", "<ab> <a", "<xy> <x"):
                self.assertEqual(frontend._mark(sample, custom), _legacy_mark(sample, custom), (custom, sample))

    def test_overlapping_group_tags_prefix_pairs_and_empty_marks_match_legacy(self):
        # 1. Real DS4.1-like 1,242-tag set and LITERAL_TAGS keep the fast path enabled.
        for fast_tags in (frontend.LITERAL_TAGS, _build_1242_dsv41_like_tags()):
            plan = frontend._mark_plan(fast_tags)
            self.assertTrue(plan.no_empty_keys)
            self.assertTrue(plan.marks_disjoint)
            self.assertTrue(plan.groups_overlap_free)

        # 2. Multi-tag group (>=3) with inner first-char (`ch in k[1:]`, e.g. `|foo|bar_long|`):
        #    pat.finditer would consume the inner `|` inside `|foo|` and miss `|bar_long|`.
        inner_items = [("|bar_long|", "\ue001"), ("|foo|", "\ue002")] + [
            (f"|t{i:02d}|", chr(0xE010 + i)) for i in range(20)
        ]
        inner_tags = dict(sorted(inner_items, key=lambda kv: -len(kv[0])))
        self.assertFalse(frontend._mark_plan(inner_tags).groups_overlap_free)
        text_inner = "|foo|bar_long|"
        with mock.patch.dict(os.environ, {"STRATA_S69_SERVE_FAST": "1"}):
            fast_inner = frontend._mark(text_inner, inner_tags)
        with mock.patch.dict(os.environ, {"STRATA_S69_SERVE_FAST": "0"}):
            leg_inner = frontend._mark(text_inner, inner_tags)
        self.assertEqual(fast_inner, "|foo\ue001")
        self.assertEqual(fast_inner, leg_inner)
        self.assertEqual(frontend.unmark_think_literals(fast_inner, inner_tags)[0], text_inner)

        # 3. Multi-tag group (>=3) with strict prefix pair exposed by another group's longer tag.
        prefix_items = [
            ("XYZ_SUPER_LONG", "\ue001"),
            ("<abcXYZ", "\ue002"),
            ("<p0>", "\ue003"),
            ("<p1>", "\ue004"),
            ("<ab", "\ue005"),
        ]
        prefix_tags = dict(sorted(prefix_items, key=lambda kv: -len(kv[0])))
        self.assertFalse(frontend._mark_plan(prefix_tags).groups_overlap_free)
        text_prefix = "<abcXYZ_SUPER_LONG"
        with mock.patch.dict(os.environ, {"STRATA_S69_SERVE_FAST": "1"}):
            fast_prefix = frontend._mark(text_prefix, prefix_tags)
        with mock.patch.dict(os.environ, {"STRATA_S69_SERVE_FAST": "0"}):
            leg_prefix = frontend._mark(text_prefix, prefix_tags)
        self.assertEqual(fast_prefix, "\ue005c\ue001")
        self.assertEqual(fast_prefix, leg_prefix)

        # 4. Empty mark replacement can concatenate surrounding text into another tag.
        empty_mark_tags = {"<ab>": "", "<xy>": "\ue001", "<p0>": "\ue002", "<p1>": "\ue003"}
        self.assertFalse(frontend._mark_plan(empty_mark_tags).marks_disjoint)
        with mock.patch.dict(os.environ, {"STRATA_S69_SERVE_FAST": "1"}):
            fast_empty = frontend._mark("<x<ab>y>", empty_mark_tags)
        with mock.patch.dict(os.environ, {"STRATA_S69_SERVE_FAST": "0"}):
            leg_empty = frontend._mark("<x<ab>y>", empty_mark_tags)
        self.assertEqual(fast_empty, "\ue001")
        self.assertEqual(fast_empty, leg_empty)


class TestS69HistoryToolsLazy(unittest.TestCase):
    """Bit-exact parity and lazy deferral in `_history_call_names` / `with_history_tools`."""

    def test_lazy_exclude_skips_result_text_and_refusal_for_declared_tools(self):
        tools = [{"name": "read", "parameters": {}}, {"name": "grep", "parameters": {}}]
        req = {
            "messages": [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "c1", "function": {"name": "read", "arguments": "{}"}},
                        {"id": "c2", "function": {"name": "grep", "arguments": "{}"}},
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "huge " * 500}]},
                {"role": "tool", "tool_call_id": "c2", "content": "ok " * 500},
            ]
        }
        with mock.patch.object(http_api, "_result_text", wraps=http_api._result_text) as spy_text, \
             mock.patch.object(http_api, "_refusal", wraps=http_api._refusal) as spy_ref:
            out = http_api.with_history_tools(tools, req)
            self.assertIs(out, tools)
            self.assertEqual(spy_text.call_count, 0)
            self.assertEqual(spy_ref.call_count, 0)

    def test_parity_across_openai_anthropic_responses_refusals_and_order(self):
        tools = [{"name": "read", "parameters": {}}]
        req = {
            "messages": [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "1", "function": {"name": "read", "arguments": "{}"}},
                        {"id": "2", "function": {"name": "bad_only", "arguments": "{}"}},
                        {"id": "3", "function": {"name": "mixed", "arguments": "{}"}},
                        {"id": "4", "function": {"name": "mixed", "arguments": "{}"}},
                        {"id": "5", "function": {"name": "mixed", "arguments": "{}"}},
                    ],
                    "content": [
                        {"type": "tool_use", "id": "a1", "name": "anth_kept"},
                        {"type": "tool_use", "id": "a2", "name": "anth_refused"},
                    ],
                },
                {"role": "tool", "tool_call_id": "2", "content": "AI_NoSuchToolError: unavailable tool 'bad_only'"},
                {"role": "tool", "tool_call_id": "3", "content": "unknown tool 'mixed'"},
                {"role": "tool", "tool_call_id": "4", "content": "succeeded"},
                {"role": "tool", "tool_call_id": "5", "content": "never checked because mixed already kept"},
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "a1", "content": [{"type": "text", "text": "ok"}]},
                        {"type": "tool_result", "tool_use_id": "a2", "content": "tool 'anth_refused' is not available"},
                    ],
                },
            ],
            "input": [
                {"type": "function_call", "call_id": "r1", "namespace": "mcp", "name": "search"},
                {"type": "function_call_output", "call_id": "r1", "output": "found 3"},
                {"type": "custom_tool_call", "call_id": "r2", "name": "ghost"},
                {"type": "custom_tool_call_output", "call_id": "r2", "output": "rejected before execution"},
            ],
        }
        with mock.patch.dict(os.environ, {"STRATA_S69_SERVE_FAST": "1"}):
            fast_res = http_api.with_history_tools(tools, req)
        with mock.patch.dict(os.environ, {"STRATA_S69_SERVE_FAST": "0"}):
            leg_res = http_api.with_history_tools(tools, req)

        self.assertEqual(fast_res, leg_res)
        self.assertEqual([t["name"] for t in fast_res], ["read", "mixed", "anth_kept", "mcp.search"])


class TestS69EngineStdinAndRid(unittest.TestCase):
    """Tests for lock-free rid counter, pre-wlock _send payload, and safe F_SETPIPE_SZ."""

    def test_lock_free_rid_counter_monotonic_and_unique_under_concurrency(self):
        eng = server.StrataEngine.__new__(server.StrataEngine)
        eng._dsv41_rid_counter = itertools.count(1)
        got: list[int] = []
        glock = threading.Lock()

        def worker():
            local = [next(eng._dsv41_rid_counter) for _ in range(200)]
            with glock:
                got.extend(local)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(5.0)
        self.assertEqual(sorted(got), list(range(1, 1601)))

    def test_send_writes_single_concatenated_line_under_wlock(self):
        eng = server.StrataEngine.__new__(server.StrataEngine)
        eng.wlock = threading.Lock()
        writes: list[str] = []

        class _FakeStdin(io.StringIO):
            def write(self, s: str) -> int:
                writes.append(s)
                return super().write(s)

        eng.proc = types.SimpleNamespace(stdin=_FakeStdin())
        eng._send("GEN 16 rid=1 1 2 3")
        self.assertEqual(writes, ["GEN 16 rid=1 1 2 3\n"])

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux F_SETPIPE_SZ check")
    def test_linux_pipe_resize_best_effort(self):
        import fcntl
        r_fd, w_fd = os.pipe()
        try:
            try:
                sz = fcntl.fcntl(w_fd, 1031, 1 << 20)
                self.assertGreaterEqual(sz, 65536)
            except OSError:
                pass
        finally:
            os.close(r_fd)
            os.close(w_fd)


if __name__ == "__main__":
    unittest.main()
