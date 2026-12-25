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

from collections.abc import Iterator
import re
from pathlib import Path

from serve.frontend import Event, OutputParser

DSML = "｜DSML｜"
_OPEN = "<" + DSML
_CLOSE = "</" + DSML
_TAG_MAX = 600                  # a tag (a tool name, a parameter name) longer than this is text, not held any further

_CALLS = re.compile(r"<｜DSML｜\s*(?:tool_|function_)?calls\s*>")
_CALLS_END = re.compile(r"</｜DSML｜\s*(?:tool_|function_)?calls\s*>")
_INVOKE = re.compile(r'<｜DSML｜\s*invoke\s+name\s*=\s*"([^"]*)"\s*>')
_INVOKE_END = re.compile(r"</｜DSML｜\s*invoke\s*>")
_PARAM = re.compile(r'<｜DSML｜\s*parameter\s+name\s*=\s*"([^"]*)"(?:\s+string\s*=\s*"(true|false)")?\s*>')
_PARAM_END = re.compile(r"</｜DSML｜\s*parameter\s*>")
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
            inv = self._find_tag(buf, self._OP_INVOKE)
            c1 = buf.find(self._CL_PARAM)
            if inv >= 0 and (c1 < 0 or inv < c1):
                self._pv = {"held": False, "opens": 0}
                return self._param_step(out, final)
            if c1 >= 0:
                if c1:
                    out.append(buf[:c1])
                self.buf = buf[c1 + len(self._CL_PARAM):]
                self.state = "invoke"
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
            elif tag is None:                   # an ordinary '<'
                self._text("<", out)
                self.buf = self.buf[1:]
        yield "".join(out)

    def _text(self, text: str, out: list[str]) -> None:
        if self.state in ("calls", "invoke"):
            if text.strip() == "":
                return                          # the layout between tags
            # stray text inside the block: it is shown as text, and the block goes on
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
        m = _PARAM_END.fullmatch(head)
        if m:
            if self.state == "param":
                self.buf = s[gt + 1:]
                self.state = "invoke"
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
                self.state = "calls"
                out("</function>\n</tool_call>\n")
                return True
            if not closing_invoke and self.state in ("calls", "invoke"):
                if self.state == "invoke":
                    out("</function>\n</tool_call>\n")
                self.buf = s[gt + 1:]
                self.state = "text"
                return True
            return None
        if self.state == "param":
            return None                         # inside a value only a closing tag means anything
        m = _CALLS.fullmatch(head)
        if m:
            self.buf = s[gt + 1:]
            self.state = "calls"
            return True
        m = _INVOKE.fullmatch(head)
        if m:
            if self.state == "invoke":          # the previous call's closing tag was left out
                out("</function>\n</tool_call>\n")
            self.buf = s[gt + 1:]
            self.state, self.tool = "invoke", m.group(1)
            out("<tool_call>\n")
            return "invoke"
        m = _PARAM.fullmatch(head)
        if m and self.state in ("calls", "invoke"):
            self.buf = s[gt + 1:]
            self.state = "param"
            if self.on_param is not None:
                self.on_param(self.tool, m.group(1), m.group(2) != "false")
            out(f"<parameter={m.group(1)}>\n")
            return True
        return None


class DsmlOutputParser(OutputParser):
    """OutputParser for DeepSeek-V4.1-Flash-1214: parallel DSML calls are read as template-form calls."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._declared_schemas = self.schemas.copy()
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
        rest = self.dsml.flush()
        out = self._watch(super().feed(rest) if rest else [])
        out += self._watch(super().finish(reason))
        text = "".join(self._reasoning).strip()
        if text and not self._answered:
            # Salvage the last complete DSML tool call written inside reasoning when no answer/call was emitted
            ci = text.rfind("</" + DSML + " invoke>")
            oi = text.rfind("<" + DSML + " invoke")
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
        return not self.buf and not self.dsml.held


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
