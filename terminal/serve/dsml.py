"""serve/dsml.py - DeepSeek-V4.1-Flash-1214's tool-call text (DSML) for the server.

DeepSeek-V4.1 writes parallel or single tool calls as (matching the official 1214 chat_template.jinja / encoding.py):

    <｜DSML｜ calls>
    <｜DSML｜ invoke name="get_weather">
    <｜DSML｜ parameter name="city" string="true">Zagreb</｜DSML｜ parameter>
    <｜DSML｜ parameter name="days" string="false">3</｜DSML｜ parameter>
    </｜DSML｜ invoke>
    </｜DSML｜ calls>

`｜DSML｜` is one token (id 128825, a user-defined one, so it is also text when a request is tokenized). String
values are written as they are; every other type is JSON (string="false").

The server's OutputParser (serve/frontend.py) reads the Qwen form `<tool_call><function=NAME><parameter=P>...`, with
its streaming of tool arguments, its calls inside the thinking and its recovery rules. DsmlTranslator rewrites the
DSML text into that form as it streams (holding back only a tag that is still arriving), and DsmlOutputParser is the
OutputParser behind it.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
import json
import re
from pathlib import Path

from serve.frontend import Event, OutputParser

DSML = "｜DSML｜"
_OPEN = "<" + DSML
_CLOSE = "</" + DSML
_TAG_MAX = 600                  # a tag (a tool name, a parameter name) longer than this is text, not held any further

_CALLS = re.compile(r"<｜DSML｜\s*(?:tool_|function_)?calls\s*>")
_CALLS_END = re.compile(r"</｜DSML｜\s*(?:tool_|function_)?calls\s*>")
_INVOKE = re.compile(r'<｜DSML｜\s*invoke\s+name\s*=\s*"([^"]*)"\s*(/?)\s*>')
_INVOKE_END = re.compile(r"</｜DSML｜\s*invoke\s*>")
_PARAM = re.compile(r'<｜DSML｜\s*parameter\s+name\s*=\s*"([^"]*)"(?:\s+string\s*=\s*"(true|false)")?\s*>')
_PARAM_END = re.compile(r"</｜DSML｜\s*parameter\s*>")
# Wave S24 (dspy-dsml-adapter): repair fused close+open boundaries `</｜DSML｜ parameter name="next" string="...">`
_FUSED_PARAM = re.compile(r'</｜DSML｜\s*parameter\s+name\s*=\s*"([^"]*)"(?:\s+string\s*=\s*"(true|false)")?\s*>')
_RE_OP_INVOKE_PREFIX = re.compile(r"<｜DSML｜\s*invoke(?=\s|>)")
_RE_CL_INVOKE_ANY = re.compile(r"</｜DSML｜\s*invoke\s*>")
_RE_CL_PARAM_ANY = re.compile(r'</｜DSML｜\s*parameter(?:\s+name\s*=\s*"[^"]*"(?:\s+string\s*=\s*"(?:true|false)")?)?\s*>')
# a tag cut short is held while it can still become one of those: "<", "<｜DS", '<｜DSML｜ invoke name="get_we'
_PARTIAL = re.compile(r"^</?(?:｜(?:D(?:S(?:M(?:L(?:｜[^<>]*)?)?)?)?)?)?$")


def _could_still_be_a_tag(s: str) -> bool:
    """`s` starts with '<' and has no '>' yet: it may be the start of a DSML tag."""
    return len(s) <= _TAG_MAX and _PARTIAL.match(s) is not None


class DsmlTranslator:
    """DSML text -> the Qwen tool-call text, a delta at a time. Text outside a call passes through unchanged.

    on_param(tool, name, is_string) is called when a parameter tag is read, before its text is returned, so the parser
    behind it can treat a string="true" value as the string it is.
    """

    def __init__(self, on_param=None, on_invoke=None):
        self.buf = ""
        self.state = "text"        # text | calls (inside the block) | invoke | param (inside a value)
        self.tool = None
        self._in_calls = False
        self._layout = False
        self.on_param = on_param
        self.on_invoke = on_invoke
        self._pv = None            # quoted nested <｜DSML｜ invoke> decision state inside a parameter value

    @property
    def held(self) -> str:
        """Text held back because it may be the start of a tag."""
        return self.buf

    def feed(self, delta: str) -> str:
        return "".join(self.parts(delta))

    def flush(self) -> str:
        """The end of the output: whatever is held is text."""
        return "".join(self.parts("", final=True))

    _OP_INVOKE = "<" + DSML + " invoke"
    _CL_INVOKE = "</" + DSML + " invoke>"
    _OP_PARAM = "<" + DSML + " parameter"
    _CL_PARAM = "</" + DSML + " parameter>"

    @staticmethod
    def _find_tag(s: str, tag: str, start: int = 0) -> int:
        i = s.find(tag, start)
        while i >= 0:
            nxt = s[i + len(tag):i + len(tag) + 1]
            if nxt and not (nxt.isspace() or nxt == ">"):
                i = s.find(tag, i + 1)
                continue
            return i
        return -1

    def _count_region(self, s: str):
        opens, closes = [], []
        p = self._find_tag(s, self._OP_PARAM)
        while p >= 0:
            opens.append(p)
            p = self._find_tag(s, self._OP_PARAM, p + 1)
        c = s.find(self._CL_PARAM)
        while c >= 0:
            closes.append(c)
            c = s.find(self._CL_PARAM, c + len(self._CL_PARAM))
        return opens, closes

    def _hold_param_tail(self, buf: str) -> int:
        k = buf.rfind("<")
        while k >= 0:
            tail = buf[k:]
            if ">" not in tail and (self._CL_PARAM.startswith(tail) or self._OP_INVOKE.startswith(tail)
                                    or tail.startswith(_OPEN) or tail.startswith(_CLOSE)):
                return len(tail)
            k = buf.rfind("<", 0, k)
        return 0

    def _param_step(self, out: list[str], final: bool) -> bool:
        """Keep balanced quoted <｜DSML｜ invoke>...</｜DSML｜ invoke> inside parameter values as literal data."""
        buf = self.buf
        if self._pv is None:
            m_inv = _RE_OP_INVOKE_PREFIX.search(buf)
            inv = m_inv.start() if m_inv else -1
            m_c1 = _RE_CL_PARAM_ANY.search(buf)
            c1 = m_c1.start() if m_c1 else -1
            if inv >= 0 and (c1 < 0 or inv < c1):
                self._pv = {"held": False, "opens": 0}
                return self._param_step(out, final)
            if c1 >= 0:
                if c1:
                    out.append(buf[:c1])
                matched = m_c1.group(0)
                self.buf = buf[m_c1.end():]
                fm = _FUSED_PARAM.fullmatch(matched)
                if fm:
                    self.state = "param"
                    self._layout = False
                    out.append("\n</parameter>\n")
                    if self.on_param is not None:
                        self.on_param(self.tool, fm.group(1), fm.group(2) != "false")
                    out.append(f"<parameter={fm.group(1)}>\n")
                else:
                    self.state = "invoke"
                    self._layout = True
                    out.append("\n</parameter>\n")
                return True
            if final:
                out.append(buf)
                self.buf = ""
                return True
            hold = self._hold_param_tail(buf)
            if len(buf) > hold:
                out.append(buf[:len(buf) - hold])
                self.buf = buf[len(buf) - hold:]
                return True
            return False
        if not self._pv["held"]:
            c1 = buf.find(self._CL_PARAM)
            if c1 >= 0:
                head = buf[:c1]
                opens, _ = self._count_region(head)
                self._pv["opens"] += len(opens)
                self.buf = buf[c1:]
                self._pv["held"] = True
                if head:
                    out.append(head)
                return True
            if final:
                out.append(buf)
                self.buf = ""
                self._pv = None
                return True
            hold = self._hold_param_tail(buf)
            if len(buf) > hold:
                emit = buf[:len(buf) - hold]
                opens, _ = self._count_region(emit)
                self._pv["opens"] += len(opens)
                self.buf = buf[len(buf) - hold:]
                out.append(emit)
                return True
            return False
        q = buf.find(self._CL_INVOKE)
        if q < 0:
            if final and buf.startswith(self._CL_PARAM):
                self.buf = buf[len(self._CL_PARAM):]
                self._pv = None
                self.state = "invoke"
                out.append("\n</parameter>\n")
                return True
            if final:
                out.append(buf)
                self.buf = ""
                self._pv = None
                return True
            return False
        extra_opens, extra_closes = self._count_region(buf[:q])
        opens = self._pv["opens"] + len(extra_opens)
        closes = len(extra_closes)
        q_end = q + len(self._CL_INVOKE)
        post = buf.find(self._CL_PARAM, q_end)
        if closes <= opens and post < 0:
            if not final:
                return False
            # Stream ended right after balanced quoted invoke without outer closer
            if not self._pv["opens"] and buf.startswith(self._CL_PARAM):
                self.buf = buf[len(self._CL_PARAM):]
                self._pv = None
                self.state = "invoke"
                out.append("\n</parameter>\n")
                return True
            out.append(buf[:q_end])
            self.buf = buf[q_end:]
            self._pv = None
            return True
        if closes <= opens and post >= 0:
            out.append(buf[:q_end])
            self.buf = buf[q_end:]
            self._pv = None
            return True
        if self._pv["opens"] == 0:
            self.buf = buf[len(self._CL_PARAM):]
            self._pv = None
            self.state = "invoke"
            out.append("\n</parameter>\n")
            return True
        depth = self._pv["opens"] - 1
        for c in extra_closes:
            if depth == 0:
                if c:
                    out.append(buf[:c])
                self.buf = buf[c + len(self._CL_PARAM):]
                self._pv = None
                self.state = "invoke"
                out.append("\n</parameter>\n")
                return True
            depth -= 1
        out.append(buf[:q_end])
        self.buf = buf[q_end:]
        self._pv = None
        return True

    # ------------------------------------------------------------------------------------------------
    def parts(self, delta: str, final: bool = False) -> Iterator[str]:
        """Let the parser finish each call before the next one's parameter tags change its schema (#11212)."""
        self.buf += delta
        out: list[str] = []
        while self.buf:
            if self.state == "param":
                if not self._param_step(out, final):
                    break
                continue
            lt = self.buf.find("<")
            if lt < 0:
                self._text(self.buf, out)
                self.buf = ""
                break
            if lt:
                self._text(self.buf[:lt], out)
                self.buf = self.buf[lt:]
            tag = self._tag(out)
            if tag == "wait":
                if final:
                    self._text(self.buf, out)
                    self.buf = ""
                break
            if tag == "invoke":
                # OutputParser can hold a closing tag until the next opener confirms it.
                # Send that opener before changing the schema, and the new name after.
                yield "".join(out)
                if self.on_invoke is not None:
                    self.on_invoke(self.tool)
                out = [f"<function={self.tool}>\n"]
            elif tag == "self_invoke":
                yield "".join(out)
                if self.on_invoke is not None:
                    self.on_invoke(self.tool)
                out = [f"<function={self.tool}>\n</function>\n</tool_call>\n"]
            elif tag is None:                   # an ordinary '<'
                self._text("<", out)
                self.buf = self.buf[1:]
        yield "".join(out)

    def _text(self, text: str, out: list[str]) -> None:
        if self.state in ("calls", "invoke") and self._layout:
            text = text.lstrip()
            if not text:
                return                          # the layout between tags
            self._layout = False                # stray prose started: keep its spaces and newlines across chunks
        out.append(text)

    def _tag(self, outl: list[str]):
        """Handle the tag at the start of self.buf. Returns True (a tag was consumed), "wait" (it may still become
        one) or None (it is not one)."""
        s = self.buf
        gt = s.find(">")
        if gt < 0:
            return "wait" if _could_still_be_a_tag(s) else None
        head = s[:gt + 1]
        if not (head.startswith(_OPEN) or head.startswith(_CLOSE)):
            return None
        out = outl.append
        m = _FUSED_PARAM.fullmatch(head)
        if m and self.state == "param":
            # Fused close+open boundary (observed in long V4.1 RLM/agentic generations): close current param and open next
            self.buf = s[gt + 1:]
            self.state = "param"
            self._layout = False
            out("\n</parameter>\n")
            if self.on_param is not None:
                self.on_param(self.tool, m.group(1), m.group(2) != "false")
            out(f"<parameter={m.group(1)}>\n")
            return True
        m = _PARAM_END.fullmatch(head)
        if m:
            if self.state == "param":
                self.buf = s[gt + 1:]
                self.state = "invoke"
                self._layout = True
                out("\n</parameter>\n")
                return True
            if self.state in ("calls", "invoke"):
                self.buf = s[gt + 1:]           # drop stray </｜DSML｜ parameter> closer outside a value
                return True
            return None
        m = _INVOKE_END.fullmatch(head) or _CALLS_END.fullmatch(head)
        if m:
            closing_invoke = bool(_INVOKE_END.fullmatch(head))
            if self.state == "param":           # the value's closing tag was left out
                out("\n</parameter>\n")
                self.state = "invoke"
            if closing_invoke and self.state == "invoke":
                self.buf = s[gt + 1:]
                self.state = "calls" if self._in_calls else "text"
                self._layout = self._in_calls
                out("</function>\n</tool_call>\n")
                return True
            if not closing_invoke and self.state in ("calls", "invoke"):
                if self.state == "invoke":
                    out("</function>\n</tool_call>\n")
                self.buf = s[gt + 1:]
                self.state = "text"
                self._in_calls = False
                self._layout = False
                return True
            return None
        if self.state == "param":
            return None                         # inside a value only a closing tag means anything
        m = _CALLS.fullmatch(head)
        if m:
            self.buf = s[gt + 1:]
            self.state = "calls"
            self._in_calls = True
            self._layout = True
            return True
        m = _INVOKE.fullmatch(head)
        if m:
            if self.state == "invoke":          # the previous call's closing tag was left out
                out("</function>\n</tool_call>\n")
            self.buf = s[gt + 1:]
            self.tool = m.group(1)
            if m.group(2) == "/":               # self-closing 0-arg call: <｜DSML｜ invoke name="..."/>
                self.state = "calls" if self._in_calls else "text"
                self._layout = self._in_calls
                out("<tool_call>\n")
                return "self_invoke"
            self.state = "invoke"
            self._layout = True
            out("<tool_call>\n")
            return "invoke"
        m = _PARAM.fullmatch(head)
        if m and self.state in ("calls", "invoke"):
            self.buf = s[gt + 1:]
            self.state = "param"
            self._layout = False
            if self.on_param is not None:
                self.on_param(self.tool, m.group(1), m.group(2) != "false")
            out(f"<parameter={m.group(1)}>\n")
            return True
        return None


class DsmlOutputParser(OutputParser):
    """OutputParser for DeepSeek-V4.1-Flash-1214: parallel DSML calls are read as template-form calls."""

    @classmethod
    def tool_call_openers(cls) -> tuple[str, ...]:
        return (DSML,)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._declared_schemas = self.schemas.copy()
        # Wave S24 (dspy-dsml-adapter Trap #4) + ALL-59 (tool_choice="none"): do not intercept/strip DSML tags
        # when parse_tools is False, or when no tools are declared and deferred mode is off.
        self._dsml_active = bool(self.parse_tools) and (
            bool(self._declared_schemas) or bool(getattr(self, "deferred", False)) or not bool(getattr(self, "declared_only", False))
        )
        self.dsml = DsmlTranslator(self._on_param, self._on_invoke)
        self._reasoning: list[str] = []
        self._answered = False

    def _on_invoke(self, tool) -> None:
        # A string="true" override belongs only to the call that wrote it (#11212).
        if tool in self._declared_schemas:
            self.schemas[tool] = self._declared_schemas[tool]

    def _watch(self, evs):
        for ev in evs:
            if ev.kind == "reasoning":
                self._reasoning.append(ev.text)
            elif ev.kind in ("tool_start", "tool_call") or (ev.kind == "content" and ev.text.strip()):
                self._answered = True
        return evs

    def _on_param(self, tool, name, is_string) -> None:
        """string="true": the value is a string whatever it looks like ("123", "true"), as the template wrote it."""
        if not is_string:
            return
        spec = self.schemas.get(tool)
        if spec is None:
            return
        params = dict(spec.get("parameters") or {})
        props = dict(params.get("properties") or {})
        if (props.get(name) or {}).get("type") != "string":
            props[name] = {**(props.get(name) or {}), "type": "string"}
            params["properties"] = props
            self.schemas[tool] = {**spec, "parameters": params}
        if self.scall is not None and self.scall.name == tool:
            self.sdeclared[name] = "string"

    def _feed_dsml(self, text: str):
        if not self._dsml_active:
            return self._watch(super().feed(text))
        out = []
        for part in self.dsml.parts(text):
            out.extend(super().feed(part))
        return self._watch(out)

    def feed(self, delta: str):
        if self.state == "reasoning":
            evs = self._watch(super().feed(delta))
            if self.state != "reasoning" and self.buf:
                # Transitioned out of </think>: translate buffered answer text through DSML now
                rem, self.buf = self.buf, ""
                evs += self._feed_dsml(rem)
            return evs
        return self._feed_dsml(delta)

    def finish(self, reason: str | None = None):
        rest = self.dsml.flush() if self._dsml_active else ""
        out = self._watch(super().feed(rest) if rest else [])
        out += self._watch(super().finish(reason))
        text = "".join(self._reasoning).strip()
        if text and not self._answered and self._dsml_active:
            # Salvage the last complete DSML tool call (spaced V4.1 or unspaced V4) written inside reasoning
            ci_m = list(_RE_CL_INVOKE_ANY.finditer(text))
            oi_m = list(_RE_OP_INVOKE_PREFIX.finditer(text))
            ci = ci_m[-1].start() if ci_m else -1
            oi = oi_m[-1].start() if oi_m else -1
            if ci > oi >= 0:
                salvage = DsmlOutputParser(thinking=False, tools=list(self._declared_schemas.values()))
                sev = salvage.feed(text) + salvage.finish("stop")
                scalls = [ev for ev in sev if ev.kind == "tool_call" and ev.call is not None]
                if scalls:
                    self._answered = True
                    out.append(scalls[-1])
                    return out
        if reason in (None, "stop") and text and not self._answered:
            self._answered = True
            out.append(Event("content", text))
        return out

    @property
    def clean(self) -> bool:
        """No tag is held back anywhere: a clean point to stop the thinking at."""
        return not self.buf and (not self._dsml_active or not self.dsml.held)


FIXTURE_TEMPLATE = Path(__file__).resolve().parent / "fixtures" / "deepseek41" / "chat_template.jinja"


def v41_template_ok(text: str) -> bool:
    """True when the template carries DeepSeek-V4.1's `<｜DSML｜ calls>` spelling and 1214 updates."""
    return " calls>" in text and 'msg.get("content_blocks")' in text


def pick_template(pack_template: Path | None) -> tuple[Path, bool]:
    """(the template file to render with, True when it replaced an older template with the official 1214 fixture)."""
    if pack_template is not None and pack_template.exists():
        try:
            if v41_template_ok(pack_template.read_text(encoding="utf-8")):
                return pack_template, False
        except OSError:
            return pack_template, False
        return FIXTURE_TEMPLATE, True
    return FIXTURE_TEMPLATE, False


def to_dsml_force(force: str | None) -> str | None:
    """forced_call's opening of a call in the Qwen form -> the same opening in DSML (the model's own spelling)."""
    if not force:
        return force
    head = _OPEN + " calls>\n"
    marker = "<function="
    at = force.find(marker)
    name = force[at + len(marker):] if at >= 0 else ""
    if name.endswith(">\n"):
        return head + f'{_OPEN} invoke name="{name[:-2]}">\n'
    return head + f'{_OPEN} invoke name="{name}'


_V41_IMG = "<｜deepseek_image｜>"
_V41_EFFORT_MAP = {"none": 75, "minimal": 50, "low": 50, "medium": 75, "high": 75, "xhigh": 75, "max": 100}
_V41_TASK_TOKENS = {
    "action": "<｜action｜>",
    "query": "<｜query｜>",
    "authority": "<｜authority｜>",
    "domain": "<｜domain｜>",
    "title": "<｜title｜>",
    "read_url": "<｜read_url｜>",
}
_V41_TOOLS_HEAD = (
    "## Tools\n\nYou have access to a set of tools to help answer the user's question. "
    "You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n"
    "<｜DSML｜ calls>\n"
    "<｜DSML｜ invoke name=\"$TOOL_NAME\">\n"
    "<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n"
    "...\n"
    "</｜DSML｜ invoke>\n"
    "<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n"
    "...\n"
    "</｜DSML｜ invoke>\n"
    "</｜DSML｜ calls>\n\n"
    "String parameters should be specified as is and set `string=\"true\"`. "
    "For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
    "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> "
    "BEFORE any tool calls or final response.\n\n"
    "Otherwise, output directly after </think> with tool calls or final response.\n\n"
    "### Available Tool Schemas\n\n"
)
_V41_TOOLS_TAIL = "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n"
_FIXTURE_SOURCE_CACHE: str | None = None


def fixture_template_source() -> str:
    global _FIXTURE_SOURCE_CACHE
    if _FIXTURE_SOURCE_CACHE is None:
        _FIXTURE_SOURCE_CACHE = FIXTURE_TEMPLATE.read_text(encoding="utf-8")
    return _FIXTURE_SOURCE_CACHE


def _v41_is_blocks(content) -> bool:
    return isinstance(content, Iterable) and not isinstance(content, (str, bytes, Mapping))


def _v41_tojson(x) -> str:
    return json.dumps(x, ensure_ascii=False)


def _v41_qualified_name(name: str, ns, err_cls) -> str:
    if isinstance(ns, Mapping):
        ns = ns.get("name")
    parts = name.split("::", 1)
    if len(parts) == 2:
        if ns is not None and ns != parts[0]:
            raise err_cls(f"Conflicting tool namespaces: {ns} != {parts[0]}")
        ns, name = parts[0], parts[1]
    if "::" in name:
        raise err_cls(f"Tool name must not contain '::': {name}")
    if ns is not None and "::" in ns:
        raise err_cls(f"Tool namespace must not contain '::': {ns}")
    return name if ns is None else f"{ns}::{name}"


def _v41_joined_text(blocks, err_cls) -> str:
    parts: list[str] = []
    for b in blocks:
        btype = b.get("type")
        if btype == "text":
            txt = b.get("text") or ""
            if _V41_IMG in txt:
                raise err_cls(f"Text block contains image placeholder {_V41_IMG}. Images should be separate content blocks.")
            parts.append(txt)
        elif btype in ("image", "image_url"):
            parts.append(_V41_IMG)
    return "\n\n".join(parts)


def _v41_render_tools(tool_list, err_cls) -> str:
    schemas: list[str] = []
    for tool in tool_list:
        fn = tool["function"] if "function" in tool else tool
        ns = tool["namespace"] if ("namespace" in tool and tool["namespace"] is not None) else fn.get("namespace")
        d = {k: v for k, v in fn.items() if k != "namespace"}
        d["name"] = _v41_qualified_name(fn["name"], ns, err_cls)
        if isinstance(ns, Mapping) and ns.get("description"):
            d["description"] = f'{ns["description"]}\n{fn.get("description") or ""}'
        schemas.append(_v41_tojson(d))
    return _V41_TOOLS_HEAD + "\n".join(schemas) + _V41_TOOLS_TAIL


def render_v41_prompt(messages, tools=None, add_generation_prompt: bool = False, **kwargs) -> str:
    """Linear-time, bit-exact Python renderer for the official DeepSeek-V4.1 `chat_template.jinja`.

    Avoids Sandboxed Jinja2's O(N^2) list-concatenation (`mns.list = mns.list + [msg]`) on long multi-turn
    agentic histories while matching `fixtures/deepseek41/chat_template.jinja` character for character.
    """
    from serve.frontend import TemplateRequestError as err_cls

    if "thinking_mode" in kwargs:
        thinking_mode = kwargs["thinking_mode"]
    elif "thinking" in kwargs and kwargs["thinking"] is not None:
        thinking_mode = "thinking" if kwargs["thinking"] else "chat"
    elif "enable_thinking" in kwargs and kwargs["enable_thinking"] is not None:
        thinking_mode = "thinking" if kwargs["enable_thinking"] else "chat"
    else:
        thinking_mode = "chat" if kwargs.get("reasoning_effort") == "none" else "thinking"
    if thinking_mode not in ("chat", "thinking"):
        raise err_cls(f'Invalid thinking_mode `{thinking_mode}`, should be "chat" or "thinking"')

    drop_thinking = kwargs["drop_thinking"] if "drop_thinking" in kwargs else True
    reasoning_effort = kwargs.get("reasoning_effort")
    if reasoning_effort is None:
        reasoning_effort = "high"
    if isinstance(reasoning_effort, str) and reasoning_effort in _V41_EFFORT_MAP:
        budget = _V41_EFFORT_MAP[reasoning_effort]
    elif isinstance(reasoning_effort, int) and not isinstance(reasoning_effort, bool) and 1 <= reasoning_effort <= 100:
        budget = reasoning_effort
    else:
        raise err_cls(
            f'Invalid reasoning effort: {reasoning_effort}, should be int within [1,100] or one of "low", "high", "max"'
        )

    # 1. Merge tool results and consecutive user turns into user messages of content_blocks (O(N))
    mns_list: list[dict] = []
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")
        if role == "user" and msg.get("content_blocks") is not None:
            content = msg["content_blocks"]
        elif role == "tool" and msg.get("content_blocks") and not isinstance(content, str):
            content = msg["content_blocks"]
        is_blocks = _v41_is_blocks(content)
        if isinstance(content, str) and _V41_IMG in content:
            raise err_cls(
                f"Message content contains image special token {_V41_IMG}. Images should be provided as image content blocks."
            )
        rc = msg["reasoning_content"] if msg.get("reasoning_content") is not None else msg.get("thinking")
        if isinstance(rc, str) and _V41_IMG in rc:
            raise err_cls(f"reasoning_content contains image special token {_V41_IMG}")
        prev = mns_list[-1] if mns_list else None
        if role == "tool":
            tblock = {
                "type": "tool_result",
                "tool_use_id": msg.get("tool_call_id", ""),
                "content": content if is_blocks else (content or ""),
            }
            if prev is not None and prev.get("role") == "user":
                prev["content_blocks"].append(tblock)
            else:
                mns_list.append({"role": "user", "content_blocks": [tblock]})
        elif role == "user":
            blocks = list(content) if is_blocks else [{"type": "text", "text": content or ""}]
            if prev is not None and prev.get("role") == "user" and prev.get("task") is None:
                prev["content_blocks"].extend(blocks)
            else:
                nm = dict(msg)
                nm["content_blocks"] = blocks
                mns_list.append(nm)
        else:
            mns_list.append(msg)

    # Attach top-level tools to leading system message or synthesize one
    if tools:
        if mns_list and mns_list[0].get("role") == "system":
            if not mns_list[0].get("tools"):
                mns_list[0] = {**mns_list[0], "tools": tools}
        else:
            mns_list.insert(0, {"role": "system", "content": "", "tools": tools})

    # 2. Reorder tool results to match preceding assistant tool_calls order (O(N))
    msgs: list[dict] = []
    tc_order: dict[str, int] = {}
    for m in mns_list:
        role = m.get("role")
        if role == "assistant" and m.get("tool_calls"):
            tc_order = {}
            for idx_tc, tc in enumerate(m["tool_calls"]):
                tc_id = tc.get("id") or (tc.get("function") or {}).get("id", "")
                if tc_id:
                    tc_order[tc_id] = idx_tc
            msgs.append(m)
        elif role == "user" and m.get("content_blocks"):
            cblocks = m["content_blocks"]
            tr_blocks = [b for b in cblocks if b.get("type") == "tool_result"]
            if len(tr_blocks) > 1:
                sorted_tr = sorted(
                    tr_blocks,
                    key=lambda b: tc_order.get(b.get("tool_use_id", ""), 0) if b.get("tool_use_id", "") else 0,
                )
                it = iter(sorted_tr)
                rb = [next(it) if b.get("type") == "tool_result" else b for b in cblocks]
                msgs.append({**m, "content_blocks": rb})
            else:
                msgs.append(m)
        else:
            msgs.append(m)

    last_user = -1
    has_tools = False
    for idx, m in enumerate(msgs):
        role = m.get("role")
        starts_turn = (role == "system" and idx > 0)
        if role == "user":
            cblocks = m.get("content_blocks") or []
            starts_turn = (not cblocks) or any(b.get("type") in ("text", "image", "image_url") for b in cblocks)
        if starts_turn:
            last_user = idx
        if m.get("tools"):
            has_tools = True
    effective_drop = bool(drop_thinking) and not has_tools
    thinking = (thinking_mode == "thinking")

    # 3. Render each message in O(total chars)
    out: list[str] = ["<｜begin▁of▁sentence｜>"]
    n_msgs = len(msgs)
    for idx, m in enumerate(msgs):
        role = m.get("role")
        content = m.get("content")
        if role != "user" and not isinstance(content, str) and m.get("content_blocks"):
            content = m["content_blocks"]
        if _v41_is_blocks(content):
            content = _v41_joined_text(content, err_cls)

        if idx == 0:
            if thinking or role == "system":
                out.append("<｜System｜>")
            if thinking:
                out.append(f"Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n")

        if role == "system":
            if idx > 0:
                out.append("<｜System｜>")
            if content:
                out.append(str(content))
            if m.get("tools"):
                out.append("\n\n")
                out.append(_v41_render_tools(m["tools"], err_cls))
            if m.get("response_format"):
                out.append("\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n")
                out.append(_v41_tojson(m["response_format"]))

        elif role == "user":
            out.append("<｜User｜>")
            up: list[str] = []
            for b in m["content_blocks"]:
                btype = b.get("type")
                if btype == "text":
                    txt = b.get("text") or ""
                    if _V41_IMG in txt:
                        raise err_cls(f"Text block contains image placeholder {_V41_IMG}. Images should be separate content blocks.")
                    up.append(txt)
                elif btype in ("image", "image_url"):
                    up.append(_V41_IMG)
                elif btype == "tool_result":
                    tc_val = b.get("content", "")
                    if _v41_is_blocks(tc_val):
                        sub: list[str] = []
                        for s_blk in tc_val:
                            st = s_blk.get("type")
                            if st == "text":
                                txt = s_blk.get("text") or ""
                                if _V41_IMG in txt:
                                    raise err_cls(f"Text block contains image placeholder {_V41_IMG}. Images should be separate content blocks.")
                                sub.append(txt)
                            elif st in ("image", "image_url"):
                                sub.append(_V41_IMG)
                            else:
                                sub.append(f"[Unsupported {st}]")
                        tc_val = "\n\n".join(sub)
                    up.append(f"<tool_result>{tc_val}</tool_result>")
                else:
                    up.append(f"[Unsupported {btype}]")
            out.append("\n\n".join(up))

        elif role == "latest_reminder":
            out.append(f"<｜latest_reminder｜>{content}")

        elif role == "assistant":
            prev_has_task = idx > 0 and msgs[idx - 1].get("task") is not None
            if thinking and not prev_has_task and (not effective_drop or idx > last_user):
                rc = m["reasoning_content"] if m.get("reasoning_content") is not None else m.get("thinking")
                out.append(f"{rc or ''}</think>")
            if content:
                out.append(str(content))
            if m.get("tool_calls"):
                tcs: list[str] = []
                for tc in m["tool_calls"]:
                    fn = tc["function"]
                    args_raw = fn["arguments"]
                    if isinstance(args_raw, str):
                        raise err_cls("Tool call arguments must be a dict, not a JSON string")
                    args = args_raw if isinstance(args_raw, Mapping) else {"arguments": args_raw}
                    plines = [
                        f'<{DSML} parameter name="{k}" string="{"true" if isinstance(v, str) else "false"}">{v if isinstance(v, str) else _v41_tojson(v)}</{DSML} parameter>'
                        for k, v in args.items()
                    ]
                    name = _v41_qualified_name(fn["name"], tc.get("namespace") or fn.get("namespace"), err_cls)
                    tcs.append(f'<{DSML} invoke name="{name}">\n' + "\n".join(plines) + f"\n</{DSML} invoke>")
                out.append(f"\n\n<{DSML} calls>\n" + "\n".join(tcs) + f"\n</{DSML} calls>")
            if not m.get("wo_eos", False):
                out.append("<｜end▁of▁sentence｜>")

        else:
            raise err_cls(f"Unknown role: {role}")

        is_last = (idx == n_msgs - 1)
        if is_last or msgs[idx + 1].get("role") in ("assistant", "latest_reminder"):
            task = m.get("task")
            if task is not None:
                if task not in _V41_TASK_TOKENS:
                    raise err_cls(f"Invalid task: '{task}'")
                if task == "action":
                    out.append("<｜Assistant｜>" + ("<think>" if thinking else "</think>"))
                out.append(_V41_TASK_TOKENS[task])
            elif (role == "user" or (role == "system" and (idx > 0 or is_last or msgs[idx + 1].get("role") == "assistant"))) and (add_generation_prompt or not is_last):
                out.append("<｜Assistant｜>" + ("<think>" if thinking and (not effective_drop or idx >= last_user) else "</think>"))

    return "".join(out)
