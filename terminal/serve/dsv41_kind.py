"""DeepSeek-V4.1-Flash-1214 (`strata-dsv41`) engine kind adapter for `terminal/serve/`.

Supports direct GGUF loading (`--model`), automatic 3-format Engram resolution (`--engram`: IQ4_NL GGUF default ->
Q8_0 GGUF -> official 1214 MXFP8 safetensors model-00047/00048), DSpark-3 MoE drafter (`--dspark-gguf` / `--dspark`),
Vision (`--mmproj` + `--vision-mode cpu|gpu`, CPU default on < 22 GB discrete cards, GPU on >= 24 GB / UMA),
and `--parallel N` (1..128 conversations at once: READY ... multi=N, GEN rid=<id>).
"""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

from strata_control import dsv41_family as fam

ARCH = fam.ARCH
EXE_PREFIX = "strata-dsv41"
REFERENCE = f"component:{fam.COMPONENT}"
END_TEXTS = fam.END_TEXTS
MODEL_IDS = (
    "deepseek41",
    "deepseek-v4.1-flash",
    "deepseek-v4.1-flash-1214",
    *(f"deepseek-v4.1-flash-{b.lower()}" for b in fam.BUILDS),
    *(f"deepseek-v4.1-flash-1214-{b.lower()}" for b in fam.BUILDS),
)
READY_WINDOW_S = 1800.0
REFUSED = {
    "logprobs": "logprobs: not supported by the DeepSeek-V4.1-Flash-1214 engine",
    "logit_bias": "logit_bias: not supported by the DeepSeek-V4.1-Flash-1214 engine",
}
NO_IMAGES_REPLY = "this DeepSeek-V4.1-Flash-1214 server was started without --mmproj, so it cannot read images"

_DSV41_MODEL_RE = re.compile(r"(?:deepseek[-_]?v4[._]?1[-_]?flash.*)\.gguf$", re.I)


def _base(exe) -> str:
    return str(exe or "").replace("\\", "/").rsplit("/", 1)[-1].lower()


def is_dsv41(cfg: dict | None) -> bool:
    if not isinstance(cfg, dict):
        return False
    arch = str(cfg.get("arch") or "").strip().lower()
    if arch in ("deepseek41", "deepseek4", "deepseek-v4.1-flash"):
        return True
    exe = str(cfg.get("exe") or "")
    return exe == REFERENCE or _base(exe).startswith(EXE_PREFIX)


def is_dsv41_exe(exe) -> bool:
    return _base(exe).startswith(EXE_PREFIX)


def is_dsv41_model_path(path) -> bool:
    name = _base(path)
    if fam.is_companion_path(name):
        return False
    if _DSV41_MODEL_RE.fullmatch(name):
        return True
    if name in fam.SHORT_GSQ_FILENAMES:
        parent = Path(str(path or "")).parent.name.lower()
        return any(tok in parent for tok in ("deepseek", "dsv41", "ds4"))
    return False


def model_path(cfg: dict) -> Path | None:
    args = cfg.get("args") or []
    for key in ("--model", "--pack"):
        if key in args and args.index(key) + 1 < len(args):
            return Path(args[args.index(key) + 1])
    return None


_KV_HOST_HELP_CACHE: dict[tuple[str, int, int], bool] = {}


def _strip_flag_pair(args: list[str], *flags: str) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(args):
        if args[i] in flags:
            i += 2 if (i + 1 < len(args) and not str(args[i + 1]).startswith("--")) else 1
            continue
        out.append(args[i])
        i += 1
    return out


def _extract_flag_value(args: list[str], flag: str) -> str | None:
    val: str | None = None
    i = 0
    while i < len(args):
        if args[i] == flag and i + 1 < len(args) and not str(args[i + 1]).startswith("--"):
            val = str(args[i + 1])
            i += 2
            continue
        i += 1
    return val


def _parse_nonneg_float(val) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(str(val).strip())
    except (TypeError, ValueError):
        return None
    if num != num or num == float("inf") or num == float("-inf"):
        return None
    return num if num >= 0.0 else None


def kv_host_gb_supported(exe: str | None) -> bool | None:
    """Probe whether `exe` supports `--kv-host-gb` (Wave S15B pinned Host-RAM KV L2 pool).

    Uses fast zero-subprocess binary text probing (`engine_has_text`, matching `inkling_kind.py`), with a cached
    `--help` fallback only for tiny executable shebang wrapper scripts. Returns None when `exe` cannot be probed.
    """
    if not exe:
        return None
    from serve.server_parts.engines import engine_has_text

    exe_s = str(exe)
    has_text = engine_has_text(exe_s, b"--kv-host-gb")
    if has_text is True or has_text is None:
        return has_text
    try:
        st = os.stat(exe_s)
    except OSError:
        return None
    if st.st_size <= 4096 and os.access(exe_s, os.X_OK):
        key = (exe_s, st.st_size, st.st_mtime_ns)
        if key not in _KV_HOST_HELP_CACHE:
            supported = False
            try:
                with open(exe_s, "rb") as fh:
                    head = fh.read(2)
                if head == b"#!":
                    proc = subprocess.run([exe_s, "--help"], capture_output=True, timeout=2.0, check=False)
                    supported = b"--kv-host-gb" in (proc.stdout or b"") + (proc.stderr or b"")
            except (OSError, subprocess.SubprocessError):
                supported = False
            _KV_HOST_HELP_CACHE[key] = supported
        return _KV_HOST_HELP_CACHE[key]
    return False


def engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list[str]:
    """Build the clean CLI argument list for `strata-dsv41` from a run config + user overrides."""
    from strata_control import user_args

    args = [str(x) for x in (cfg.get("args") or [])]
    mine = user_args.capture(cfg)
    if mine:
        args = user_args.merge(args, mine)
    # #11095/#11110: strata-dsv41 does not accept --prompt-cache-spread or --conversation-cache-mib; capture MiB
    # before stripping so Wave S15B binaries with --kv-host-gb can activate the pinned Host-RAM 4-bit KV pool.
    conv_cache_mib = _parse_nonneg_float(_extract_flag_value(args, "--conversation-cache-mib"))
    args = [a for a in args if a != "--prompt-cache-spread"]
    args = _strip_flag_pair(args, "--conversation-cache-mib")

    # Binary-probed --kv-host-gb pass-through (Wave S15B pinned Host-RAM 4-bit KV pool).
    raw_kv = cfg.get("kv_host_gb")
    explicit_off = (raw_kv is False) or (raw_kv is not None and _parse_nonneg_float(raw_kv) == 0.0)
    explicit_cfg_gb: float | None = None
    requested_kv_gb: float | None = None
    if explicit_off:
        args = _strip_flag_pair(args, "--kv-host-gb")
    else:
        cfg_kv = _parse_nonneg_float(raw_kv)
        if cfg_kv is not None and cfg_kv > 0.0:
            explicit_cfg_gb = cfg_kv
            requested_kv_gb = cfg_kv
        elif "--kv-host-gb" not in args:
            conv_gb = _parse_nonneg_float(cfg.get("conversation_cache_gb"))
            if conv_gb is not None and conv_gb > 0.0:
                requested_kv_gb = conv_gb
            elif conv_cache_mib is not None and conv_cache_mib > 0.0:
                requested_kv_gb = round(conv_cache_mib / 1024.0, 3)
            else:
                cfg_env = cfg.get("env") if isinstance(cfg.get("env"), dict) else {}
                env_raw = (cfg_env.get("DS4_KV_HOST_GB") or cfg_env.get("STRATA_DS4_KV_HOST_GB")
                           or os.environ.get("DS4_KV_HOST_GB") or os.environ.get("STRATA_DS4_KV_HOST_GB"))
                env_gb = _parse_nonneg_float(env_raw)
                if env_gb is not None and env_gb > 0.0:
                    requested_kv_gb = env_gb

    kv_supported = kv_host_gb_supported(exe)
    if kv_supported is False:
        args = _strip_flag_pair(args, "--kv-host-gb")
    elif kv_supported is True:
        if not explicit_off and "--kv-host-gb" not in args and requested_kv_gb is not None and requested_kv_gb > 0.0:
            args += ["--kv-host-gb", f"{requested_kv_gb:g}"]
            if announce:
                print(f"[strata] host KV L2 pool: {requested_kv_gb:g} GiB (--kv-host-gb)", flush=True)
    elif not explicit_off and "--kv-host-gb" not in args and explicit_cfg_gb is not None and explicit_cfg_gb > 0.0:
        args += ["--kv-host-gb", f"{explicit_cfg_gb:g}"]

    mpath = model_path(cfg)

    # Auto-wire --engram if config specifies dsv41_engram or a local Engram sidecar sits beside --model
    if "--engram" not in args:
        eg = cfg.get(fam.ENGRAM_CONFIG_KEY)
        if not eg and mpath is not None:
            found, _fmt = fam.engram_sidecar(mpath)
            eg = str(found) if found else None
        if eg:
            args += ["--engram", str(eg)]

    # DSpark-3 MoE drafter: honor explicit off, else wire dsv41_dspark / auto-discovered dspark.gguf
    if cfg.get("mtp") is False or cfg.get("drafting") == "off":
        args = _strip_flag_pair(args, "--dspark-gguf", "--dspark")
        args += ["--dspark", "off"]
    elif "--dspark-gguf" not in args and "--dspark" not in args:
        ds = cfg.get(fam.DSPARK_CONFIG_KEY)
        if not ds and mpath is not None:
            found_ds = fam.dspark_sidecar(mpath)
            ds = str(found_ds) if found_ds else None
        if ds:
            args += ["--dspark-gguf", str(ds)]

    # --parallel <n>: several requests at once (READY ... multi=<n>): up to 128 conversations
    par = cfg.get("parallel")
    if isinstance(par, int) and not isinstance(par, bool) and par > 1 and "--parallel" not in args:
        args += ["--parallel", str(min(par, fam.PARALLEL_MAX))]

    # Vision: honor explicit off, else wire --mmproj + --vision-mode cpu|gpu
    if cfg.get("ui_vision_enabled") is False:
        args = _strip_flag_pair(args, "--mmproj", "--vision-mode", "--vision")
        args = [a for a in args if a not in ("--vision-resident", "--vision-lazy")]
        args += ["--vision", "off"]
    else:
        mm = cfg.get(fam.VISION_CONFIG_KEY)
        if mm and "--mmproj" not in args:
            args += ["--mmproj", str(mm)]
        elif "--mmproj" not in args and mpath is not None:
            found_mm = fam.mmproj_sidecar(mpath)
            if found_mm:
                args += ["--mmproj", str(found_mm)]
        vdev = cfg.get(fam.VISION_DEVICE_KEY)
        if vdev in ("cpu", "gpu") and "--mmproj" in args and "--vision-mode" not in args:
            args += ["--vision-mode", vdev]
            if vdev == "gpu" and "--vision-resident" not in args:
                args += ["--vision-resident"]

    return args


def refuse(engine, req: dict) -> None:
    if getattr(engine, "dsv41_engine", False) is not True:
        return
    from serve.server_parts.core import top_logprobs
    if top_logprobs(req) is not None:
        raise ValueError(REFUSED["logprobs"])
    if req.get("logit_bias"):
        raise ValueError(REFUSED["logit_bias"])


def end_ids(tokenizer) -> set[int]:
    ids = {fam.EOS_ID}
    for text in END_TEXTS:
        got = tokenizer.encode(text, parse_special=True)
        if len(got) == 1:
            ids.add(int(got[0]))
    return ids


def default_effort(cfg: dict | None) -> str:
    word = (cfg or {}).get("reasoning_effort")
    return fam.reasoning_level(word)


def user_token_id(tokenizer) -> int | None:
    """Resolve `<｜User｜>` turn delimiter token ID from the active tokenizer (128803 on official 1214)."""
    if tokenizer is None:
        return None
    ids_map = getattr(tokenizer, "ids", None)
    if isinstance(ids_map, dict) and fam.USER_TOKEN_STR in ids_map:
        try:
            return int(ids_map[fam.USER_TOKEN_STR])
        except (TypeError, ValueError):
            pass
    enc = getattr(tokenizer, "encode", None)
    if callable(enc):
        try:
            got = enc(fam.USER_TOKEN_STR, parse_special=True)
            if isinstance(got, list) and len(got) == 1:
                return int(got[0])
        except Exception:
            pass
    toks = getattr(tokenizer, "tokens", None)
    if toks is not None and len(toks) > fam.USER_TOKEN_ID:
        return fam.USER_TOKEN_ID
    return None


def prefix_marks(ids: list[int], user_tok_id: int | None, *, explicit_shared: int = 0,
                 shared_min: int = 256) -> tuple[int, list[int]]:
    """Compute `(shared, marks)` token positions for `strata-dsv41` GEN lines directly from rendered prompt IDs.
    - `shared`: end of the leading system+tools prefix (position of the first `<｜User｜>` token when >= shared_min),
      or `explicit_shared` when caller resolved `strata_prefix`.
    - `marks`: up to 2 recent `<｜User｜>` turn boundaries (excluding `shared` and the final token), enabling O(1)
      restore/CoW checkpoints across multi-turn agentic loops without extra template renders."""
    n = len(ids)
    if n < 3:
        return 0, []
    shared = explicit_shared if (0 < explicit_shared < n - 1) else 0
    if user_tok_id is None:
        return shared, []
    user_positions = [i for i, tid in enumerate(ids) if tid == user_tok_id and 0 < i < n - 1]
    if not user_positions:
        return shared, []
    if shared == 0 and user_positions[0] >= shared_min:
        shared = user_positions[0]
    turn_marks = [p for p in user_positions if p != shared]
    if len(turn_marks) > 2:
        turn_marks = turn_marks[-2:]
    return shared, turn_marks
