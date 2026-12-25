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


def literal_tags(tokenizer) -> list[str]:
    """The texts of DeepSeek-V4.1's type-4 (user-defined) special tokens (`｜DSML｜`, `<dsml:`, `</dsml:`,
    and on HF tokenizer.json loads `<｜User｜>`, `<｜Assistant｜>`, etc.): written inside a message they stay
    plain text instead of injecting special token IDs."""
    types = getattr(tokenizer, "token_types", None) or []
    toks = getattr(tokenizer, "tokens", None) or []
    return [toks[i] for i, ty in enumerate(types) if ty == 4 and i < len(toks)]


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


_GENB_PROBE_CACHE: dict[tuple[str, bytes], bool | None] = {}
_IDS_BIN_SEQ = None
_IDS_BIN_SWEPT = False


def _probe_exe_token(exe: str | None, needle: bytes) -> bool | None:
    if not exe:
        return None
    from serve.server_parts.engines import engine_has_text
    key = (str(exe), needle)
    if key not in _GENB_PROBE_CACHE:
        _GENB_PROBE_CACHE[key] = engine_has_text(str(exe), needle)
    return _GENB_PROBE_CACHE[key]


def genb_supported(exe: str | None) -> bool | None:
    """Zero-subprocess binary probe for `GENB`/`GENIB` binary int32 token-ID framing support."""
    return _probe_exe_token(exe, b"GENIB ")


def rest_add_supported(exe: str | None) -> bool | None:
    """Zero-subprocess binary probe for `REST_ADD` workspace suffix-array corpus loading."""
    return _probe_exe_token(exe, b"REST_ADD ")


def warm_supported(exe: str | None) -> bool | None:
    """Zero-subprocess binary probe for `WARM` Host-RAM L2 pre-warming support (`OK WARM `)."""
    return _probe_exe_token(exe, b"OK WARM ")


def strip_messages_for_warm(messages: list[dict]) -> list[dict]:
    """Return text-only prefix messages safe for speculative `WARM` without invoking PIL/VisionTower.

    Stops cleanly at the first image/media block because engine `WARM` matches the text prefix up to the
    first image span without decoding or encoding pictures."""
    out: list[dict] = []
    for msg in messages or ():
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            out.append(msg)
            continue
        text_parts: list[str] = []
        hit_media = False
        for part in content:
            if isinstance(part, str):
                text_parts.append(part)
            elif isinstance(part, dict):
                ptype = str(part.get("type") or "").lower()
                if ptype in ("text", "input_text", "output_text"):
                    t = part.get("text")
                    if isinstance(t, str):
                        text_parts.append(t)
                elif ptype in ("image", "image_url", "input_image", "file", "input_file") or "image_url" in part:
                    hit_media = True
                    break
        if hit_media:
            if text_parts:
                out.append({**msg, "content": "".join(text_parts)})
            break
        out.append({**msg, "content": "".join(text_parts)})
    return out


def ids_bin_dir() -> Path:
    """Return tmpfs directory for short-lived binary int32 token-ID payloads (no whitespace in path)."""
    import tempfile
    env_dir = os.environ.get("STRATA_IDS_BIN_DIR", "").strip()
    if env_dir:
        p = Path(env_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p
    shm = Path("/dev/shm")
    if os.name == "posix" and shm.is_dir() and os.access(shm, os.W_OK | os.X_OK):
        return shm
    return Path(tempfile.gettempdir())


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return True


def sweep_orphan_ids_bin(directory: Path | None = None) -> int:
    """Remove leftover `strata-ids-<dead_pid>-*.bin` and `strata-rest-<dead_pid>.bin` files from crashed processes."""
    d = directory or ids_bin_dir()
    removed = 0
    try:
        for entry in d.iterdir():
            name = entry.name
            if not name.endswith(".bin"):
                continue
            pid = None
            if name.startswith("strata-ids-"):
                parts = name.split("-", 3)
                if len(parts) >= 4 and parts[2].isdigit():
                    pid = int(parts[2])
            elif name.startswith("strata-rest-"):
                stem = name[:-4]
                parts = stem.split("-")
                if len(parts) == 3 and parts[2].isdigit():
                    pid = int(parts[2])
            if pid is None or pid == os.getpid() or _pid_alive(pid):
                continue
            try:
                entry.unlink()
                removed += 1
            except OSError:
                pass
    except OSError:
        pass
    return removed


def unlink_quiet(path: str | os.PathLike | None) -> None:
    if not path:
        return
    try:
        os.unlink(path)
    except OSError:
        pass


def write_ids_bin(ids: list[int], *, tag: str = "", directory: Path | None = None) -> str:
    """Pack token IDs as little-endian int32_t into a short-lived 0600 tmpfs file for `GENB`/`GENIB ids_bin=<path>`."""
    import array
    import itertools
    import sys as _sys
    global _IDS_BIN_SEQ, _IDS_BIN_SWEPT
    if _IDS_BIN_SEQ is None:
        _IDS_BIN_SEQ = itertools.count(1)
    d = directory or ids_bin_dir()
    if not _IDS_BIN_SWEPT and directory is None:
        _IDS_BIN_SWEPT = True
        sweep_orphan_ids_bin(d)
    try:
        arr = array.array("i", ids)
    except TypeError:
        try:
            arr = array.array("i", (int(t) for t in ids))
        except OverflowError as exc:
            raise ValueError("token id out of int32 range") from exc
    except OverflowError as exc:
        raise ValueError("token id out of int32 range") from exc
    if arr.itemsize != 4:
        import struct
        raw = struct.pack(f"<{len(ids)}i", *(int(t) for t in ids))
    else:
        if _sys.byteorder != "little":
            arr.byteswap()
        raw = arr.tobytes()
    safe_tag = re.sub(r"[^A-Za-z0-9_.-]+", "", tag or "0")[:24] or "0"
    seq = next(_IDS_BIN_SEQ)
    out_path = d / f"strata-ids-{os.getpid()}-{safe_tag}-{seq}.bin"
    fd = os.open(str(out_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        view = memoryview(raw)
        written = 0
        while written < len(raw):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError("short write on ids_bin")
            written += n
    except Exception:
        try:
            os.close(fd)
        finally:
            unlink_quiet(out_path)
        raise
    os.close(fd)
    return str(out_path)


def prefix_marks(ids: list[int], user_tok_id: int | None, *, explicit_shared: int = 0,
                 shared_min: int = 256, user_positions: list[int] | None = None) -> tuple[int, list[int]]:
    """Compute `(shared, marks)` token positions for `strata-dsv41` GEN lines directly from rendered prompt IDs.
    - `shared`: end of the leading system+tools prefix (position of the first user turn delimiter when >= shared_min),
      or `explicit_shared` when caller resolved `strata_prefix`.
    - `marks`: up to 2 recent user turn boundaries (excluding `shared` and the final token), enabling O(1)
      restore/CoW checkpoints across multi-turn agentic loops without extra template renders."""
    n = len(ids)
    if n < 3:
        return 0, []
    shared = explicit_shared if (0 < explicit_shared < n - 1) else 0
    if user_tok_id is None:
        return shared, []
    if user_positions is not None:
        positions = [p for p in user_positions if 0 < p < n - 1]
    else:
        positions = []
        idx = ids.index
        pos = 1
        end = n - 1
        while pos < end:
            try:
                pos = idx(user_tok_id, pos, end)
            except ValueError:
                break
            positions.append(pos)
            pos += 1
    if not positions:
        return shared, []
    if shared == 0 and positions[0] >= shared_min:
        shared = positions[0]
    turn_marks = [p for p in positions if p != shared]
    if len(turn_marks) > 2:
        turn_marks = turn_marks[-2:]
    return shared, turn_marks


def restore_hints(ids: list[int], user_tok_id: int | None, *, explicit_shared: int = 0, pin_pos: int = 0,
                  shared_min: int = 256, user_positions: list[int] | None = None,
                  yoco_safe_max_suffix: int = 4096) -> tuple[int, list[int], int]:
    """Compute YOCO-safe `(shared, marks, tail)` restore hints for `strata-dsv41` GEN lines.
    - Preserves `prefix_marks()` semantics on short/medium prompts and explicit `strata_prefix`.
    - Guardrail: when `shared` is auto-detected (not explicit) and `len(ids) - shared > yoco_safe_max_suffix`
      (and `STRATA_DS4_PREFIX_STOP` / `STRATA_DS4_SHARED_ALWAYS` is not set), suppresses auto `shared=` and keeps
      `marks=` inside the tail window so cold >4K suffixes never disable upper-half YOCO prefill skipping.
    - Emits `tail = len(ids) - 512` fallback when `marks` is empty and `len(ids) >= 2048` (deduplicated against
      `shared` and `pin_pos`)."""
    n = len(ids)
    if n < 3:
        return 0, [], 0
    allow_far_shared = (
        os.environ.get("STRATA_DS4_PREFIX_STOP", "").strip().lower() in ("1", "true", "yes", "on")
        or os.environ.get("STRATA_DS4_SHARED_ALWAYS", "").strip().lower() in ("1", "true", "yes", "on")
    )
    sh, mks = prefix_marks(ids, user_tok_id, explicit_shared=explicit_shared,
                           shared_min=shared_min, user_positions=user_positions)
    if explicit_shared <= 0 and sh > 0 and yoco_safe_max_suffix > 0 and not allow_far_shared:
        if (n - sh) > yoco_safe_max_suffix:
            sh = 0
    if n >= 2048 and yoco_safe_max_suffix > 0 and not allow_far_shared:
        min_mk = max(1, n - yoco_safe_max_suffix)
        mks = [p for p in mks if p >= min_mk]
    dedup: list[int] = []
    for p in sorted(set(mks)):
        if 0 < p < n - 1 and p != sh and p != pin_pos:
            dedup.append(p)
    if len(dedup) > 3:
        dedup = dedup[-3:]
    tail = 0
    if not dedup and n >= 2048:
        cand = n - 512
        if 0 < cand < n - 1 and cand != sh and cand != pin_pos:
            tail = cand
    return sh, dedup, tail


def sanitize_rest_headers(workspace_hdr: str | None, active_files_hdr: str | None,
                          *, max_files: int = 32, max_len: int = 4096) -> tuple[str | None, list[str]]:
    """Parse and sanitize `X-Strata-Workspace` and `X-Strata-Active-Files` HTTP headers."""
    def _clean(raw: str | None) -> str | None:
        if not isinstance(raw, str):
            return None
        s = raw.strip()
        if not s or len(s) > max_len:
            return None
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in s):
            return None
        return s

    ws = _clean(workspace_hdr)
    if ws is not None and ".." in Path(ws).parts:
        ws = None
    files: list[str] = []
    raw_files = _clean(active_files_hdr)
    if raw_files:
        seen: set[str] = set()
        for part in raw_files.split(","):
            item = part.strip()
            if not item or len(item) > 1024 or ".." in Path(item).parts:
                continue
            if item not in seen:
                seen.add(item)
                files.append(item)
                if len(files) >= max_files:
                    break
    return ws, files


def allowed_rest_roots() -> list[Path]:
    raw = os.environ.get("STRATA_REST_WORKSPACE_ALLOW", "").strip()
    if not raw:
        return []
    sep = ";" if os.name == "nt" else ":"
    roots: list[Path] = []
    for chunk in re.split(f"[{re.escape(sep)},]", raw):
        c = chunk.strip()
        if not c:
            continue
        try:
            p = Path(c).resolve(strict=True)
            if p.is_dir():
                roots.append(p)
        except OSError:
            continue
    return roots


def build_rest_corpus_bin(tokenizer, workspace: str | None, active_files: list[str],
                          allowed_roots: list[Path], *, max_file_bytes: int = 524288,
                          max_total_bytes: int = 2097152, max_tokens: int = 262144,
                          cache_state: dict | None = None,
                          directory: Path | None = None) -> tuple[str | None, int]:
    """Tokenize allowlisted active workspace files into a packed int32 binary corpus for `REST_ADD <path>`."""
    if not workspace or not active_files or not allowed_roots or tokenizer is None:
        return None, 0
    try:
        ws_root = Path(workspace).resolve(strict=True)
    except OSError:
        return None, 0
    if not ws_root.is_dir():
        return None, 0
    if not any(ws_root.is_relative_to(root) for root in allowed_roots):
        return None, 0

    resolved_files: list[tuple[Path, int, int]] = []
    total_bytes = 0
    for item in active_files:
        cand = Path(item)
        if not cand.is_absolute():
            cand = ws_root / cand
        try:
            real = cand.resolve(strict=True)
            if not real.is_relative_to(ws_root):
                continue
            st = real.stat()
        except OSError:
            continue
        if not real.is_file() or st.st_size <= 0 or st.st_size > max_file_bytes:
            continue
        if total_bytes + st.st_size > max_total_bytes:
            continue
        total_bytes += st.st_size
        resolved_files.append((real, st.st_mtime_ns, st.st_size))

    if not resolved_files:
        return None, 0

    fp = tuple((str(p), mt, sz) for p, mt, sz in resolved_files)
    if cache_state is not None and cache_state.get("fp") == fp:
        return None, 0

    toks: list[int] = []
    for real, _, _ in resolved_files:
        try:
            text = real.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if not text:
            continue
        enc = tokenizer.encode(text, parse_special=False)
        if enc:
            if toks:
                toks.append(-1)
            room = max_tokens - len(toks)
            if room <= 0:
                break
            toks.extend(int(t) for t in enc[:room])
            if len(toks) >= max_tokens:
                break
    if len(toks) < 8:
        return None, 0

    d = directory or ids_bin_dir()
    tmp_path = write_ids_bin(toks, tag="resttmp", directory=d)
    final_path = d / f"strata-rest-{os.getpid()}.bin"
    os.replace(tmp_path, final_path)
    if cache_state is not None:
        cache_state["fp"] = fp
        cache_state["path"] = str(final_path)
    return str(final_path), len(toks)
