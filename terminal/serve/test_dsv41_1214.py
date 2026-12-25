"""Serve layer unit tests for DeepSeek-V4.1-Flash-1214:
- Verbatim official 1214 chat_template.jinja (all 3 updates vs 1017: tool_result blocks pass-through,
  content_blocks fallback, image placeholder guard in text & tool_result blocks)
- Parallel DSML tool calling (DsmlOutputParser) & thinking ON default
- Official sampling defaults (temperature=1.0, top_p=1.0)
- dsv41_kind direct-GGUF engine_args & DsPictures direct --mmproj support
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import ds_pictures, dsml, dsv41_kind, frontend, toolformat  # noqa: E402
from serve.server_parts.http_api import MODEL_CARD_SAMPLING, model_card_sampling  # noqa: E402


class Official1214TemplateAndDsml(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tpl = frontend.ChatTemplate(dsml.FIXTURE_TEMPLATE)

    def test_template_detected_as_dsml_with_parallel_tool_caps(self):
        self.assertEqual(toolformat.tool_format(self.tpl.source), "dsml")
        self.assertIs(frontend.parser_for_template(self.tpl.source), dsml.DsmlOutputParser)
        self.assertTrue(self.tpl.caps["supports_tools"])
        self.assertTrue(self.tpl.caps["supports_tool_calls"])
        self.assertTrue(self.tpl.caps["supports_parallel_tool_calls"])
        self.assertTrue(self.tpl.caps["supports_system_role"])
        self.assertTrue(self.tpl.caps["supports_preserve_reasoning"])
        self.assertTrue(dsml.v41_template_ok(self.tpl.source))

    def test_1214_update1_tool_result_blocks_pass_through(self):
        msgs = [
            {"role": "user", "content": "Inspect screenshot"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "snap", "arguments": {}}}]},
            {"role": "tool", "tool_call_id": "c1", "content": [
                {"type": "text", "text": "Captured view"},
                {"type": "image"},
            ]},
        ]
        rendered = self.tpl.render(msgs, add_generation_prompt=True)
        self.assertIn("<tool_result>Captured view\n\n<｜deepseek_image｜></tool_result>", rendered)
        self.assertTrue(rendered.endswith("<｜Assistant｜><think>"))

    def test_1214_update2_content_blocks_fallback(self):
        msgs = [
            {"role": "system", "content_blocks": [{"type": "text", "text": "Sys block text"}]},
            {"role": "user", "content_blocks": [{"type": "text", "text": "User block text"}]},
            {"role": "assistant", "content_blocks": [{"type": "text", "text": "Assistant block text"}]},
            {"role": "tool", "tool_call_id": "c2", "content_blocks": [{"type": "text", "text": "Tool block text"}]},
        ]
        rendered = self.tpl.render(msgs, add_generation_prompt=True)
        self.assertIn("Sys block text", rendered)
        self.assertIn("User block text", rendered)
        self.assertIn("Assistant block text", rendered)
        self.assertIn("<tool_result>Tool block text</tool_result>", rendered)

    def test_1214_update3_image_placeholder_guard(self):
        with self.assertRaises(frontend.TemplateRequestError):
            self.tpl.render([{"role": "user", "content": [{"type": "text", "text": "bad <｜deepseek_image｜>"}]}])
        with self.assertRaises(frontend.TemplateRequestError):
            self.tpl.render([
                {"role": "user", "content": "hi"},
                {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "sneaky <｜deepseek_image｜>"}]},
            ])

    def test_thinking_on_default_and_effort_levels(self):
        out_default = self.tpl.render([{"role": "user", "content": "hi"}], add_generation_prompt=True)
        self.assertIn("Reasoning Effort: 75", out_default)
        self.assertTrue(out_default.endswith("<｜Assistant｜><think>"))
        out_none = self.tpl.render([{"role": "user", "content": "hi"}], reasoning_effort="none", add_generation_prompt=True)
        self.assertTrue(out_none.endswith("<｜Assistant｜></think>"))
        out_max = self.tpl.render([{"role": "user", "content": "hi"}], reasoning_effort="max", add_generation_prompt=True)
        self.assertIn("Reasoning Effort: 100", out_max)

        frontend.use_family("deepseek41")
        try:
            self.assertEqual(frontend.effort_kwargs("low"), {"reasoning_effort": "low"})
            self.assertEqual(frontend.effort_kwargs("medium"), {"reasoning_effort": "medium"})
            self.assertEqual(frontend.effort_kwargs("high"), {"reasoning_effort": "high"})
            self.assertEqual(frontend.effort_kwargs("max"), {"reasoning_effort": "max"})
            self.assertEqual(frontend.effort_kwargs("none"), {"enable_thinking": False})
            self.assertEqual(frontend.effort_kwargs(88), {"reasoning_effort": 88})
        finally:
            frontend.use_family(None)

    def test_parallel_dsml_tool_call_parsing(self):
        tools = [
            {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}},
            {"name": "get_time", "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}}},
        ]
        parser = dsml.DsmlOutputParser(thinking=True, tools=tools)
        stream = (
            "Checking both.\n</think>\n"
            "<｜DSML｜ calls>\n"
            '<｜DSML｜ invoke name="get_weather">\n'
            '<｜DSML｜ parameter name="city" string="true">Zagreb</｜DSML｜ parameter>\n'
            '<｜DSML｜ parameter name="days" string="false">3</｜DSML｜ parameter>\n'
            "</｜DSML｜ invoke>\n"
            '<｜DSML｜ invoke name="get_time">\n'
            '<｜DSML｜ parameter name="tz" string="true">CET</｜DSML｜ parameter>\n'
            "</｜DSML｜ invoke>\n"
            "</｜DSML｜ calls>"
        )
        events = []
        for i in range(0, len(stream), 7):
            events.extend(parser.feed(stream[i:i + 7]))
        events.extend(parser.finish("stop"))
        calls = [ev.call for ev in events if ev.kind == "tool_call"]
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].name, "get_weather")
        self.assertEqual(calls[0].arguments, {"city": "Zagreb", "days": 3})
        self.assertEqual(calls[1].name, "get_time")
        self.assertEqual(calls[1].arguments, {"tz": "CET"})

    def test_dsml_quoted_nested_invoke_and_reasoning_salvage(self):
        tools = [
            {"name": "write_file",
             "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}},
            {"name": "get_weather",
             "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}},
        ]
        # 1. Balanced nested DSML invoke quoted inside a parameter value stays literal data
        quoted = (
            '<｜DSML｜ invoke name="get_weather">\n'
            '<｜DSML｜ parameter name="city" string="true">Rome</｜DSML｜ parameter>\n'
            '</｜DSML｜ invoke>'
        )
        stream = (
            "Drafting file.\n</think>\n"
            '<｜DSML｜ calls>\n'
            '<｜DSML｜ invoke name="write_file">\n'
            '<｜DSML｜ parameter name="path" string="true">example.txt</｜DSML｜ parameter>\n'
            f'<｜DSML｜ parameter name="content" string="true">Example:\n{quoted}\nDone.</｜DSML｜ parameter>\n'
            '</｜DSML｜ invoke>\n'
            '</｜DSML｜ calls>'
        )
        p = dsml.DsmlOutputParser(thinking=True, tools=tools)
        evs = []
        for i in range(0, len(stream), 5):
            evs.extend(p.feed(stream[i:i + 5]))
        evs.extend(p.finish("stop"))
        calls = [ev.call for ev in evs if ev.kind == "tool_call"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "write_file")
        self.assertEqual(calls[0].arguments["path"], "example.txt")
        self.assertIn(quoted, calls[0].arguments["content"])

        # 2. Salvage last complete DSML tool call written inside reasoning when turn emits no answer
        p2 = dsml.DsmlOutputParser(thinking=True, tools=tools)
        evs2 = p2.feed("Thinking... let me draft a call:\n" + quoted + "\nActually wait, hit budget")
        evs2.extend(p2.finish("length"))
        calls2 = [ev.call for ev in evs2 if ev.kind == "tool_call"]
        self.assertEqual(len(calls2), 1)
        self.assertEqual(calls2[0].name, "get_weather")
        self.assertEqual(calls2[0].arguments, {"city": "Rome"})


    def test_dsml_string_flag_is_local_to_each_call(self):
        props = {"id": {"type": ["string", "integer"]}}
        tools = [{"name": "lookup", "parameters": {"type": "object", "properties": props}}]
        # The same tool accepts both a string key and a row number. A chunk can span both calls.
        for values in (["123", 123], [123, "123"]):
            calls = [{"function": {"name": "lookup", "arguments": {"id": value}}} for value in values]
            rendered = self.tpl.render([{"role": "user", "content": "Look up both"},
                                        {"role": "assistant", "content": "", "tool_calls": calls}])
            end = "</｜DSML｜ calls>"
            text = rendered[rendered.index("<｜DSML｜ calls>"):rendered.index(end) + len(end)]
            expected = [{"id": value} for value in values]
            for chunk in (1, 7, len(text)):
                for stream in (False, True):
                    with self.subTest(values=values, chunk=chunk, stream=stream):
                        parser = dsml.DsmlOutputParser(thinking=False, tools=tools, stream_tools=stream, recover=True)
                        events = []
                        for i in range(0, len(text), chunk):
                            events.extend(parser.feed(text[i:i + chunk]))
                        events.extend(parser.finish("stop"))
                        parsed = [e.call for e in events if e.kind == "tool_call"]
                        self.assertEqual([call.arguments for call in parsed], expected)
                        if stream:
                            for call in parsed:
                                args = "".join(e.text for e in events if e.kind == "tool_args" and e.call.id == call.id)
                                self.assertEqual(json.loads(args), call.arguments)



class Dsv41SamplingKindAndVision(unittest.TestCase):
    def test_official_sampling_defaults(self):
        self.assertEqual(MODEL_CARD_SAMPLING["deepseek41"]["thinking"], {"temperature": 1.0, "top_p": 1.0})
        self.assertEqual(model_card_sampling("deepseek41", True), {"temperature": 1.0, "top_p": 1.0})
        self.assertEqual(model_card_sampling("deepseek41", False), {"temperature": 1.0, "top_p": 1.0})

    def test_kind_auto_wires_engram_dspark_and_vision_mode(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            m = root / "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf"
            eg = root / "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf"
            ds = root / "dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf"
            mm = root / "mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"
            for f in (m, eg, ds, mm):
                f.write_bytes(b"GGUF")
            cfg = {
                "arch": "deepseek41",
                "exe": "component:strata-dsv41",
                "args": ["--model", str(m), "--max-context", "131072", "--conversation-cache-mib", "1024"],
                "dsv41_vision_device": "cpu",
            }
            self.assertTrue(dsv41_kind.is_dsv41(cfg))
            self.assertTrue(dsv41_kind.is_dsv41_model_path(m))
            argv = dsv41_kind.engine_args(cfg, announce=False)
            self.assertEqual(argv[argv.index("--engram") + 1], str(eg))
            self.assertEqual(argv[argv.index("--dspark-gguf") + 1], str(ds))
            self.assertEqual(argv[argv.index("--mmproj") + 1], str(mm))
            self.assertEqual(argv[argv.index("--vision-mode") + 1], "cpu")
            self.assertNotIn("--vision-resident", argv)
            self.assertNotIn("--conversation-cache-mib", argv)

            # DsPictures works directly with --mmproj (no --pack needed)
            pics = ds_pictures.DsPictures.from_config({**cfg, "args": argv})
            self.assertIsNotNone(pics)
            self.assertEqual(pics.image_token, 129264)
            # Dynamic image_token override takes precedence when resolved from tokenizer/engine
            pics_dyn = ds_pictures.DsPictures.from_config({**cfg, "args": argv}, image_token=129264)
            self.assertEqual(pics_dyn.image_token, 129264)
            # Direct-GGUF pre-tokenizer "joyai-llm" maps to deepseek3 sequence rule
            import strata_tokenizer as st_tok
            self.assertEqual(st_tok.pre_tokenizer_kind("joyai-llm"), "deepseek3")
            # Turning vision off strips --mmproj and disables DsPictures
            off_argv = dsv41_kind.engine_args({**cfg, "ui_vision_enabled": False}, announce=False)
            self.assertNotIn("--mmproj", off_argv)
            self.assertIn("--vision", off_argv)
            self.assertIsNone(ds_pictures.DsPictures.from_config({**cfg, "ui_vision_enabled": False, "args": off_argv}))




class FastV41TemplateParity(unittest.TestCase):
    """Linear-time Python fast path for the official 1214 template matches Sandboxed Jinja2 bit-for-bit."""

    def test_fast_path_matches_jinja_across_randomized_histories_and_errors(self):
        import random
        tpl = frontend.ChatTemplate(dsml.FIXTURE_TEMPLATE)
        self.assertTrue(tpl._fast_v41)

        def jinja_render(msgs, tools=None, add_generation_prompt=True, **kw):
            prev = tpl._fast_v41
            tpl._fast_v41 = False
            try:
                return tpl.render(msgs, tools=tools, add_generation_prompt=add_generation_prompt, **kw)
            finally:
                tpl._fast_v41 = prev

        rng = random.Random(1214)
        for _ in range(100):
            n_tools = rng.choice([0, 1, 3])
            tools = None
            if n_tools:
                tools = []
                for t in range(n_tools):
                    ns_kind = rng.choice(["none", "str", "dict", "prefix"])
                    name = f"ns{t}::fn_{t}" if ns_kind == "prefix" else f"fn_{t}"
                    entry = {"type": "function", "function": {"name": name, "description": f"D{t}", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}}}
                    if ns_kind == "str":
                        entry["namespace"] = f"myns_{t}"
                    elif ns_kind == "dict":
                        entry["namespace"] = {"name": f"myns_{t}", "description": f"ND{t}"}
                    tools.append(entry)
            msgs = []
            if rng.random() < 0.7:
                sm = {"role": "system", "content": rng.choice(["", "Sys", [{"type": "text", "text": "SB"}, {"type": "image"}]])}
                if rng.random() < 0.25:
                    sm["response_format"] = {"type": "json_schema", "schema": {"type": "object"}}
                msgs.append(sm)
            for st_i in range(rng.randint(1, 5)):
                um = {"role": "user", "content": f"U{st_i}"} if rng.random() < 0.6 else {
                    "role": "user", "content": [{"type": "text", "text": f"B{st_i}"}, {"type": "image_url", "image_url": {"url": "x"}}, {"type": "audio"}]
                }
                if rng.random() < 0.15:
                    um["task"] = rng.choice(["action", "query", "domain", "read_url"])
                msgs.append(um)
                am = {"role": "assistant", "content": rng.choice(["", f"A{st_i}"]), "reasoning_content": f"R{st_i}"}
                if rng.random() < 0.5:
                    tcs = [{"id": f"c_{st_i}_{c}", "type": "function", "function": {"name": f"fn_{c}", "arguments": {"s": f"v{c}", "n": c, "b": True}}} for c in range(2)]
                    am["tool_calls"] = tcs
                    msgs.append(am)
                    msgs.append({"role": "tool", "tool_call_id": f"c_{st_i}_1", "content": [{"type": "text", "text": "r1"}, {"type": "image"}]})
                    msgs.append({"role": "tool", "tool_call_id": f"c_{st_i}_0", "content": "r0"})
                else:
                    msgs.append(am)
            kw = {}
            if rng.random() < 0.5:
                kw["thinking_mode"] = rng.choice(["thinking", "chat"])
            if rng.random() < 0.5:
                kw["drop_thinking"] = rng.choice([True, False])
            if rng.random() < 0.6:
                kw["reasoning_effort"] = rng.choice(["none", "low", "high", "max", 1, 50, 100])
            agp = rng.choice([True, False])
            self.assertEqual(tpl.render(msgs, tools=tools, add_generation_prompt=agp, **kw),
                             jinja_render(msgs, tools=tools, add_generation_prompt=agp, **kw))

        # Error messages match verbatim
        for emsgs, ekw in [
            ([{"role": "user", "content": "hi"}], {"thinking_mode": "bad"}),
            ([{"role": "user", "content": "hi"}], {"reasoning_effort": True}),
            ([{"role": "user", "content": "x <｜deepseek_image｜>"}], {}),
            ([{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": "{}"}}]}], {}),
            ([{"role": "bogus", "content": "x"}], {}),
        ]:
            with self.assertRaises(frontend.TemplateRequestError) as e1:
                jinja_render(emsgs, **ekw)
            with self.assertRaises(frontend.TemplateRequestError) as e2:
                tpl.render(emsgs, **ekw)
            self.assertEqual(str(e1.exception), str(e2.exception))

    def test_customized_template_falls_back_to_jinja(self):
        with tempfile.TemporaryDirectory() as d:
            custom = Path(d) / "custom.jinja"
            custom.write_text(dsml.fixture_template_source() + "{#- custom -#}", encoding="utf-8")
            tpl = frontend.ChatTemplate(custom)
            self.assertFalse(tpl._fast_v41)
            self.assertIn("<｜User｜>hi", tpl.render([{"role": "user", "content": "hi"}]))


if __name__ == "__main__":
    unittest.main()
