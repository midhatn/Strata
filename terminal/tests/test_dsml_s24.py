import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.dsml import DSML, DsmlOutputParser, DsmlTranslator


def test_non_tool_passthrough_trap4():
    # When tools=[], structured DSML output (dspy.Predict/RLM) must pass verbatim in content.
    p = DsmlOutputParser(thinking=False, tools=[], stream_tools=True, declared_only=True)
    raw = f'<{DSML} parameter name="plan" string="true">step 1</{DSML} parameter>\n<{DSML} parameter name="code" string="true">print(1)</{DSML} parameter>'
    evs = p.feed(raw) + p.finish("stop")
    content = "".join(ev.text for ev in evs if ev.kind == "content")
    calls = [ev for ev in evs if ev.kind == "tool_call"]
    assert not calls, f"Expected no tool calls when tools=[], got {calls}"
    assert content == raw, f"Expected verbatim DSML content, got {content!r}"


def test_fused_parameter_boundary():
    # Fused close+open boundary must close first param and open next param.
    tools = [{
        "name": "edit_file",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "line": {"type": "integer"},
            },
        },
    }]
    p = DsmlOutputParser(thinking=False, tools=tools, stream_tools=True)
    stream = (
        f'<{DSML} calls>\n'
        f'<{DSML} invoke name="edit_file">\n'
        f'<{DSML} parameter name="path" string="true">/tmp/a.py'
        f'</{DSML} parameter name="line" string="false">42</{DSML} parameter>\n'
        f'</{DSML} invoke>\n'
        f'</{DSML} calls>'
    )
    # Stream 3 chars at a time to stress streaming state machine
    evs = []
    for i in range(0, len(stream), 3):
        evs.extend(p.feed(stream[i:i + 3]))
    evs.extend(p.finish("stop"))
    calls = [ev.call for ev in evs if ev.kind == "tool_call" and ev.call is not None]
    assert len(calls) == 1, f"Expected 1 tool call, got {calls}"
    assert calls[0].name == "edit_file"
    assert calls[0].arguments == {"path": "/tmp/a.py", "line": 42}, f"Bad args: {calls[0].arguments}"


def test_unspaced_v4_tool_call_and_reasoning_salvage():
    # Unspaced V4 tags must parse cleanly and salvage from reasoning.
    tools = [{
        "name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    }]
    p = DsmlOutputParser(thinking=True, tools=tools, stream_tools=True)
    txt = (
        f'thinking about weather...\n'
        f'<{DSML}tool_calls><{DSML}invoke name="get_weather">'
        f'<{DSML}parameter name="city" string="true">Tokyo</{DSML}parameter>'
        f'</{DSML}invoke></{DSML}tool_calls>'
    )
    evs = p.feed(txt) + p.finish("stop")
    calls = [ev.call for ev in evs if ev.kind == "tool_call" and ev.call is not None]
    assert len(calls) == 1, f"Expected salvaged V4 call, got {calls}"
    assert calls[0].name == "get_weather" and calls[0].arguments == {"city": "Tokyo"}


if __name__ == "__main__":
    test_non_tool_passthrough_trap4()
    test_fused_parameter_boundary()
    test_unspaced_v4_tool_call_and_reasoning_salvage()
    print("test_dsml_s24: ALL PASS")
