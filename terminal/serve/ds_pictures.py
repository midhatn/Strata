"""Pictures for DeepSeek-V4.1-Flash-1214 through the engine's OWN vision tower (`strata-dsv41 --mmproj ...`).

Supports both direct-GGUF `--mmproj` (`mmproj-Q8_0.gguf` / `mmproj-BF16.gguf`) and legacy `--pack` (`ds4.txt`),
with CPU (0 VRAM) default on < 22 GB discrete cards, GPU default on >= 24 GB / UMA, and explicit `--vision-mode cpu|gpu`.
"""
from __future__ import annotations

from collections import OrderedDict
import concurrent.futures
import hashlib
import io
import os
import re
import struct
import sys
import tempfile
import threading
import uuid
import weakref
from pathlib import Path

from strata_control import dsv41_family as fam

try:
    import xxhash as _xxhash  # type: ignore
except ImportError:
    _xxhash = None


def _hash128(data: bytes) -> bytes:
    if _xxhash is not None:
        return _xxhash.xxh3_128_digest(data)
    return hashlib.blake2b(data, digest_size=16).digest()


def _hash64_rgb(w: int, h: int, rgb: bytes) -> int:
    """Fast 64-bit content digest over (width, height, RGB) for DSI2 SpanCache keys."""
    hdr = struct.pack("<ii", w, h)
    if _xxhash is not None:
        hx = _xxhash.xxh3_64()
        hx.update(hdr)
        hx.update(rgb)
        return hx.intdigest()
    hb = hashlib.blake2b(hdr, digest_size=8)
    hb.update(rgb)
    return int.from_bytes(hb.digest(), "little")


def _str_bytes(s: str) -> bytes:
    try:
        return s.encode("ascii")
    except UnicodeEncodeError:
        return s.encode("utf-8", "ignore")


_STALE_TMP_RE = re.compile(r"^strata-ds-(?:pics|cache|rgb)-p(\d+)-.*\.(?:dsi|rgb)$")


def _env_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


def _env_mib(name: str, default_mib: int) -> int:
    return _env_int(name, default_mib, minimum=0) << 20


def _pid_alive(pid: int) -> bool:
    if pid <= 0 or pid == os.getpid() or os.name == "nt":
        return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return True


def _cleanup_paths(paths: set[str]) -> None:
    for p in list(paths):
        try:
            os.unlink(p)
        except OSError:
            pass
    paths.clear()

PICTURE_FORMATS = ("JPEG", "PNG", "GIF", "BMP", "WEBP", "TIFF", "AVIF")

PATCH = 14
MERGE = 3
MAX_TOKENS = 1024
MIN_PIXELS = 544 * 544  # DeepSeek vision_config.min_pixels (#11415): enlarge smaller images, aspect kept
_PREP_ENTRY_OVERHEAD_BYTES = 256  # OrderedDict node + key/value tuple overhead per cached picture
OFF_WORDS = ("off", "no", "false", "0")


def pack_keys(pack_dir) -> dict:
    """The pack's ds4.txt as {key: value-string} ({} when it cannot be read)."""
    out = {}
    try:
        for line in (Path(pack_dir) / "ds4.txt").read_text(encoding="utf-8", errors="replace").splitlines():
            k, _, v = line.partition(" ")
            if k:
                out[k] = v.strip()
    except OSError:
        pass
    return out


def args_after(args, flag):
    """The value that follows `flag` in an engine argument list (None when absent)."""
    for i, a in enumerate(args or []):
        if a == flag and i + 1 < len(args):
            return str(args[i + 1])
    return None


def vision_wanted(args) -> bool:
    """`--vision off` (or no/false/0) turns pictures off; everything else, including no flag at all, leaves them on."""
    v = args_after(args, "--vision")
    return v is None or v.strip().lower() not in OFF_WORDS


def span_length(width: int, height: int, patch: int = PATCH, merge: int = MERGE) -> int:
    """The image tokens one picture takes in the prompt: n_h * (n_w + 1) + 2."""
    gh, gw = height // patch, width // patch
    n_h, n_w = -(-gh // merge), -(-gw // merge)
    return n_h * (n_w + 1) + 2


def fit_size(width: int, height: int, max_tokens: int = MAX_TOKENS, min_pixels: int = MIN_PIXELS,
             patch: int = PATCH, merge: int = MERGE) -> tuple[int, int]:
    """The size to resize a width x height picture to: both sides a multiple of patch * merge, within max_tokens."""
    cell = patch * merge
    if width <= 0 or height <= 0:
        raise ValueError("the picture has no size")

    def snap(scale: float) -> tuple[int, int]:
        return max(cell, int(round(width * scale / cell)) * cell), max(cell, int(round(height * scale / cell)) * cell)

    scale = 1.0
    if width * height < min_pixels:
        scale = (min_pixels / (width * height)) ** 0.5
    w, h = snap(scale)
    while span_length(w, h, patch, merge) > max_tokens:
        scale *= 0.95
        w, h = snap(scale)
        if w == cell and h == cell:
            break
    return w, h


class DsPictures:
    """What the Service holds as `vision` for a DeepSeek-V4.1 engine that reads pictures itself."""

    elastic = False
    elastic_mib = 0

    def __init__(self, image_token: int = fam.IMAGE_TOKEN_ID, max_tokens: int = MAX_TOKENS, min_pixels: int = MIN_PIXELS,
                 tmp_dir=None, patch: int = PATCH, merge: int = MERGE,
                 cache_max_entries: int | None = None, cache_max_bytes: int | None = None,
                 dsi_cache_max_entries: int | None = None, dsi_cache_max_bytes: int | None = None,
                 decode_workers: int = 8,
                 dsi2: bool | None = None,
                 rgb_cache_max_entries: int | None = None, rgb_cache_max_bytes: int | None = None):
        self.image_token = int(image_token)
        self.max_tokens = int(max_tokens)
        self.min_pixels = int(min_pixels)
        self.patch, self.merge = int(patch), int(merge)
        self.dir = Path(tmp_dir) if tmp_dir else Path(tempfile.gettempdir())
        prep_entries = _env_int("STRATA_PREP_CACHE_ENTRIES", 128) if cache_max_entries is None else max(0, int(cache_max_entries))
        prep_bytes = _env_mib("STRATA_PREP_CACHE_MIB", 512) if cache_max_bytes is None else max(0, int(cache_max_bytes))
        dsi_entries = _env_int("STRATA_DSI_CACHE_ENTRIES", 8) if dsi_cache_max_entries is None else max(0, int(dsi_cache_max_entries))
        dsi_bytes = _env_mib("STRATA_DSI_CACHE_MIB", 512) if dsi_cache_max_bytes is None else max(0, int(dsi_cache_max_bytes))
        rgb_entries = _env_int("STRATA_RGB_CACHE_ENTRIES", 256) if rgb_cache_max_entries is None else max(0, int(rgb_cache_max_entries))
        rgb_bytes = _env_mib("STRATA_RGB_CACHE_MIB", 512) if rgb_cache_max_bytes is None else max(0, int(rgb_cache_max_bytes))
        self._cache_lock = threading.Lock()
        self._prep_cache: OrderedDict[tuple[bytes, int], tuple[int, int, bytes]] = OrderedDict()
        self._prep_bytes = 0
        self._prep_max_entries = prep_entries
        self._prep_max_bytes = prep_bytes
        self._src_cache: OrderedDict[tuple[bytes, int], tuple[bytes, int]] = OrderedDict()
        self._src_max_entries = prep_entries * 2
        self._dsi_cache: OrderedDict[tuple, tuple[str, int]] = OrderedDict()
        self._dsi_bytes = 0
        self._dsi_max_entries = dsi_entries
        self._dsi_max_bytes = dsi_bytes
        self._dsi_paths: set[str] = set()
        self._dsi2_override = dsi2
        self._rgb_cache: OrderedDict[tuple[bytes, int], tuple[str, int, int]] = OrderedDict()
        self._rgb_bytes = 0
        self._rgb_max_entries = rgb_entries
        self._rgb_max_bytes = rgb_bytes
        self._rgb_inflight: dict[tuple[bytes, int], int] = {}
        self._decode_workers = max(1, int(decode_workers))
        self._finalizer = weakref.finalize(self, _cleanup_paths, self._dsi_paths)
        if self.dir.is_dir():
            self.sweep_stale_files()

    def sweep_stale_files(self) -> int:
        """Remove PID-tagged `.dsi`/`.rgb` temp files left behind in `self.dir` by dead crashed server processes."""
        removed = 0
        try:
            with os.scandir(self.dir) as it:
                for entry in it:
                    m = _STALE_TMP_RE.match(entry.name)
                    if not m:
                        continue
                    pid = int(m.group(1))
                    if _pid_alive(pid):
                        continue
                    try:
                        os.unlink(entry.path)
                        removed += 1
                    except OSError:
                        pass
        except OSError:
            pass
        return removed

    def clear_caches(self) -> None:
        """Drop in-memory prepared frames and unlink cached `.dsi` files."""
        with self._cache_lock:
            self._prep_cache.clear()
            self._prep_bytes = 0
            self._src_cache.clear()
            self._dsi_cache.clear()
            self._dsi_bytes = 0
            self._rgb_cache.clear()
            self._rgb_bytes = 0
            paths = list(self._dsi_paths)
            self._dsi_paths.clear()
        for p in paths:
            try:
                os.unlink(p)
            except OSError:
                pass

    @classmethod
    def from_config(cls, cfg: dict, tmp_dir=None, image_token: int | None = None):
        """-> DsPictures, or None: pictures are off (`--vision off` or ui_vision_enabled=False), or no mmproj/pack tower."""
        if not isinstance(cfg, dict) or cfg.get("ui_vision_enabled") is False:
            return None
        args = cfg.get("args") or []
        if not vision_wanted(args):
            return None
        mmproj = cfg.get(fam.VISION_CONFIG_KEY) or args_after(args, "--mmproj")
        if mmproj:
            tok = int(image_token) if image_token is not None else fam.IMAGE_TOKEN_ID
            return cls(tok, MAX_TOKENS, MIN_PIXELS, tmp_dir, PATCH, MERGE)
        pack = args_after(args, "--pack")
        if not pack:
            return None
        k = pack_keys(pack)
        try:
            if int(k.get("vision.num_hidden_layers", "0")) <= 0 or "image_token_id" not in k:
                return None
            return cls(int(k["image_token_id"]), int(k.get("vision.max_image_tokens", MAX_TOKENS)),
                       int(float(k.get("vision.min_pixels", MIN_PIXELS))), tmp_dir,
                       int(k.get("vision.patch_size", PATCH)), int(k.get("vision.downsample_ratio", MERGE)))
        except ValueError:
            return None

    def alive(self) -> bool:
        return True

    def restart(self) -> None:
        pass

    def unload(self) -> None:
        self.clear_caches()

    def stop(self) -> None:
        self.clear_caches()

    @staticmethod
    def decode(data: bytes):
        """-> a Pillow RGB image (upright by its EXIF tag; transparency over white)."""
        try:
            from PIL import Image, ImageOps
        except ImportError:
            raise ValueError("DeepSeek reads pictures with Pillow, which is not installed here (python -m pip install pillow)") from None
        try:
            im = Image.open(io.BytesIO(data), formats=PICTURE_FORMATS)
            im.load()
            im = ImageOps.exif_transpose(im)
        except Exception as e:  # noqa: BLE001 - any decoder failure is the picture's
            raise ValueError(f"the image could not be read ({e})") from None
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[-1])
            return bg
        return im if im.mode == "RGB" else im.convert("RGB")

    @staticmethod
    def _bytes_key(data: bytes) -> tuple[bytes, int]:
        return (_hash128(data), len(data))

    @staticmethod
    def _src_key(source: str) -> tuple[bytes, int]:
        return (_hash128(_str_bytes(source)), len(source))

    def invalidate_source(self, source: str) -> None:
        """Drop a cached source URI (e.g., after DELETE /v1/files/{id})."""
        if not isinstance(source, str) or self._src_max_entries <= 0:
            return
        skey = self._src_key(source)
        with self._cache_lock:
            self._src_cache.pop(skey, None)

    def _cache_get(self, key: tuple[bytes, int]) -> tuple[int, int, bytes] | None:
        if self._prep_max_entries <= 0 or self._prep_max_bytes <= 0:
            return None
        with self._cache_lock:
            val = self._prep_cache.get(key)
            if val is not None:
                self._prep_cache.move_to_end(key)
            return val

    @staticmethod
    def _prep_entry_bytes(key: tuple[bytes, int], val: tuple[int, int, bytes]) -> int:
        """Account for decoded RGB payload + Python object headers and dict overhead."""
        return (
            sys.getsizeof(val[2])
            + sys.getsizeof(val)
            + sys.getsizeof(key)
            + sys.getsizeof(key[0])
            + _PREP_ENTRY_OVERHEAD_BYTES
        )

    def _cache_put(self, key: tuple[bytes, int], val: tuple[int, int, bytes]) -> None:
        if self._prep_max_entries <= 0 or self._prep_max_bytes <= 0:
            return
        nbytes = self._prep_entry_bytes(key, val)
        if nbytes > self._prep_max_bytes:
            return
        with self._cache_lock:
            old = self._prep_cache.pop(key, None)
            if old is not None:
                self._prep_bytes = max(0, self._prep_bytes - self._prep_entry_bytes(key, old))
            while self._prep_cache and (
                len(self._prep_cache) >= self._prep_max_entries
                or self._prep_bytes + nbytes > self._prep_max_bytes
            ):
                ev_key, ev = self._prep_cache.popitem(last=False)
                self._prep_bytes = max(0, self._prep_bytes - self._prep_entry_bytes(ev_key, ev))
            self._prep_cache[key] = val
            self._prep_bytes += nbytes

    def _fitted_size(self, im) -> tuple[int, int]:
        return fit_size(im.width, im.height, self.max_tokens, self.min_pixels, self.patch, self.merge)

    def _size_bytes(self, data: bytes) -> tuple[int, int]:
        cached = self._cache_get(self._bytes_key(data))
        if cached is not None:
            return cached[0], cached[1]
        return self._fitted_size(self.decode(data))

    def _size_source(self, source, loader=None) -> tuple[int, int]:
        if isinstance(source, bytes):
            return self._size_bytes(source)
        if isinstance(source, str) and source.startswith(("data:", "strata-file://")) and self._src_max_entries > 0:
            skey = self._src_key(source)
            with self._cache_lock:
                pkey = self._src_cache.get(skey)
                if pkey is not None:
                    self._src_cache.move_to_end(skey)
            if pkey is not None:
                cached = self._cache_get(pkey)
                if cached is not None:
                    return cached[0], cached[1]
        if loader is None:
            from serve.server import Vision
            loader = Vision.load
        return self._size_bytes(loader(source))

    def _expand_sizes(self, ids: list[int], sizes: list[tuple[int, int]]) -> list[int]:
        marks = [i for i, t in enumerate(ids) if t == self.image_token]
        if len(marks) != len(sizes):
            raise ValueError("the prompt and its images do not match")
        out: list[int] = []
        last = 0
        for pos, (w, h) in zip(marks, sizes):
            out += ids[last:pos]
            out += [self.image_token] * span_length(w, h, self.patch, self.merge)
            last = pos + 1
        out += ids[last:]
        return out

    def _prepare_with_key(self, data: bytes) -> tuple[tuple[int, int, bytes], tuple[bytes, int]]:
        key = self._bytes_key(data)
        cached = self._cache_get(key)
        if cached is not None:
            return cached, key
        im = self.decode(data)
        w, h = fit_size(im.width, im.height, self.max_tokens, self.min_pixels, self.patch, self.merge)
        if (w, h) != im.size:
            from PIL import Image
            im = im.resize((w, h), Image.LANCZOS)
        res = (w, h, im.tobytes())
        self._cache_put(key, res)
        return res, key

    def prepare(self, data: bytes) -> tuple[int, int, bytes]:
        """-> (width, height, RGB bytes) of the picture at the size the tower takes (LRU-cached by content hash)."""
        res, _ = self._prepare_with_key(data)
        return res

    def _lookup_source_cached(self, source) -> tuple[tuple[int, int, bytes], tuple[bytes, int]] | None:
        if isinstance(source, bytes):
            key = self._bytes_key(source)
            cached = self._cache_get(key)
            return (cached, key) if cached is not None else None
        if isinstance(source, str) and source.startswith(("data:", "strata-file://")) and self._src_max_entries > 0:
            skey = self._src_key(source)
            with self._cache_lock:
                pkey = self._src_cache.get(skey)
                if pkey is not None:
                    self._src_cache.move_to_end(skey)
            if pkey is not None:
                cached = self._cache_get(pkey)
                if cached is not None:
                    return cached, pkey
        return None

    def _prepare_source_with_key(self, source, loader=None) -> tuple[tuple[int, int, bytes], tuple[bytes, int]]:
        if isinstance(source, bytes):
            return self._prepare_with_key(source)
        is_data = isinstance(source, str) and source.startswith(("data:", "strata-file://")) and self._src_max_entries > 0
        skey = self._src_key(source) if is_data else None
        if skey is not None:
            with self._cache_lock:
                pkey = self._src_cache.get(skey)
                if pkey is not None:
                    self._src_cache.move_to_end(skey)
            if pkey is not None:
                cached = self._cache_get(pkey)
                if cached is not None:
                    return cached, pkey
        if loader is None:
            from serve.server import Vision
            loader = Vision.load
        data = loader(source)
        res, pkey = self._prepare_with_key(data)
        if skey is not None:
            with self._cache_lock:
                self._src_cache[skey] = pkey
                self._src_cache.move_to_end(skey)
                while len(self._src_cache) > self._src_max_entries:
                    self._src_cache.popitem(last=False)
        return res, pkey

    def prepare_source(self, source, loader=None) -> tuple[int, int, bytes]:
        """Load (if needed) and prepare a picture source, caching data: URIs so base64+PIL are skipped on repeat turns."""
        res, _ = self._prepare_source_with_key(source, loader)
        return res

    def _prepare_batch(self, items: list, loader=None) -> list[tuple[tuple[int, int, bytes], tuple[bytes, int]]]:
        """Prepare a batch of raw bytes or sources, parallelizing cold Pillow decodes/resizes across threads."""
        n = len(items)
        if n == 0:
            return []
        if n == 1 or self._decode_workers <= 1:
            return [self._prepare_source_with_key(x, loader) for x in items]
        results: list[tuple[tuple[int, int, bytes], tuple[bytes, int]] | None] = [None] * n
        misses: list[tuple[int, object]] = []
        for i, src in enumerate(items):
            hit = self._lookup_source_cached(src)
            if hit is not None:
                results[i] = hit
            else:
                misses.append((i, src))
        if len(misses) == 1:
            idx, src = misses[0]
            results[idx] = self._prepare_source_with_key(src, loader)
        elif len(misses) > 1:
            workers = min(self._decode_workers, len(misses))
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [(idx, ex.submit(self._prepare_source_with_key, src, loader)) for idx, src in misses]
                for idx, fut in futs:
                    results[idx] = fut.result()
        return results  # type: ignore[return-value]

    def encode(self, source) -> None:
        self.prepare_source(source)

    def _link_cached_dsi(self, dsi_key: tuple) -> str | None:
        if self._dsi_max_entries <= 0 or self._dsi_max_bytes <= 0:
            return None
        with self._cache_lock:
            hit = self._dsi_cache.get(dsi_key)
            if hit is None:
                return None
            cached_path, _nbytes = hit
            req_path = str(self.dir / f"strata-ds-pics-p{os.getpid()}-{uuid.uuid4().hex}.dsi")
            try:
                os.link(cached_path, req_path)
            except OSError:
                if not os.path.exists(cached_path):
                    old = self._dsi_cache.pop(dsi_key, None)
                    if old is not None:
                        self._dsi_bytes -= old[1]
                        self._dsi_paths.discard(old[0])
                return None
            self._dsi_cache.move_to_end(dsi_key)
            return req_path

    def _store_cached_dsi(self, dsi_key: tuple, req_path: str, nbytes: int) -> None:
        if self._dsi_max_entries <= 0 or self._dsi_max_bytes <= 0 or nbytes > self._dsi_max_bytes:
            return
        cache_path = str(self.dir / f"strata-ds-cache-p{os.getpid()}-{uuid.uuid4().hex}.dsi")
        try:
            os.link(req_path, cache_path)
        except OSError:
            return
        evicted: list[str] = []
        with self._cache_lock:
            old = self._dsi_cache.pop(dsi_key, None)
            if old is not None:
                self._dsi_bytes -= old[1]
                self._dsi_paths.discard(old[0])
                evicted.append(old[0])
            while self._dsi_cache and (
                len(self._dsi_cache) >= self._dsi_max_entries
                or self._dsi_bytes + nbytes > self._dsi_max_bytes
            ):
                _, ev = self._dsi_cache.popitem(last=False)
                self._dsi_bytes -= ev[1]
                self._dsi_paths.discard(ev[0])
                evicted.append(ev[0])
            self._dsi_cache[dsi_key] = (cache_path, nbytes)
            self._dsi_bytes += nbytes
            self._dsi_paths.add(cache_path)
        for p in evicted:
            try:
                os.unlink(p)
            except OSError:
                pass

    def _use_dsi2(self) -> bool:
        if self._dsi2_override is not None:
            return bool(self._dsi2_override)
        return os.environ.get("STRATA_DSI2", "").strip().lower() in ("1", "true", "yes")

    def _ensure_rgb_file(self, key: tuple[bytes, int], w: int, h: int, rgb: bytes,
                         keep_keys: set[tuple[bytes, int]]) -> tuple[str, int]:
        """Materialize one immutable raw RGB frame on tmpfs for lazy DSI2 manifests (atomic, LRU-bounded)."""
        with self._cache_lock:
            hit = self._rgb_cache.get(key)
            if hit is not None and os.path.isfile(hit[0]):
                self._rgb_cache.move_to_end(key)
                return hit[0], hit[1]
            if hit is not None:
                self._rgb_cache.pop(key, None)
                self._rgb_bytes = max(0, self._rgb_bytes - hit[2])
                self._dsi_paths.discard(hit[0])

        hash64 = _hash64_rgb(w, h, rgb)
        self.dir.mkdir(parents=True, exist_ok=True)
        rgb_path = str(self.dir / f"strata-ds-rgb-p{os.getpid()}-{key[0].hex()}-{w}x{h}.rgb")
        if not os.path.isfile(rgb_path):
            tmp_path = f"{rgb_path}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
            try:
                with open(tmp_path, "wb", buffering=1024 * 1024) as f:
                    f.write(rgb)
                os.replace(tmp_path, rgb_path)
            except Exception:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise

        nbytes = len(rgb)
        evicted: list[str] = []
        with self._cache_lock:
            old = self._rgb_cache.pop(key, None)
            if old is not None:
                self._rgb_bytes = max(0, self._rgb_bytes - old[2])
            self._rgb_cache[key] = (rgb_path, hash64, nbytes)
            self._rgb_bytes += nbytes
            self._dsi_paths.add(rgb_path)
            evicted = self._trim_rgb_locked(keep_keys)
        for ep in evicted:
            try:
                os.unlink(ep)
            except OSError:
                pass
        return rgb_path, hash64

    def _trim_rgb_locked(self, keep_keys: set[tuple[bytes, int]]) -> list[str]:
        evicted: list[str] = []
        if self._rgb_max_entries <= 0 or self._rgb_max_bytes <= 0:
            return evicted
        for ek in list(self._rgb_cache.keys()):
            if len(self._rgb_cache) <= self._rgb_max_entries and self._rgb_bytes <= self._rgb_max_bytes:
                break
            if ek in keep_keys or self._rgb_inflight.get(ek, 0) > 0:
                continue
            ep, _, eb = self._rgb_cache.pop(ek)
            self._rgb_bytes = max(0, self._rgb_bytes - eb)
            self._dsi_paths.discard(ep)
            evicted.append(ep)
        return evicted

    def _write_dsi(self, ids: list[int], prepared: list[tuple[int, int, bytes]],
                   keys: list[tuple[bytes, int]] | None = None) -> tuple[list[int], str]:
        marks = [i for i, t in enumerate(ids) if t == self.image_token]
        if len(marks) != len(prepared):
            raise ValueError("the prompt and its images do not match")
        out: list[int] = []
        entries = []
        last = 0
        for pos, (w, h, rgb) in zip(marks, prepared):
            out += ids[last:pos]
            entries.append((len(out), w, h, rgb))
            out += [self.image_token] * span_length(w, h, self.patch, self.merge)
            last = pos + 1
        out += ids[last:]

        use_dsi2 = self._use_dsi2() and keys is not None and len(keys) == len(entries)
        manifest_entries = []
        if use_dsi2:
            keep_keys = set(keys)
            with self._cache_lock:
                for k in keep_keys:
                    self._rgb_inflight[k] = self._rgb_inflight.get(k, 0) + 1
            evicted_after: list[str] = []
            try:
                for (start, w, h, rgb), k in zip(entries, keys):
                    rgb_path, hash64 = self._ensure_rgb_file(k, w, h, rgb, keep_keys)
                    pb = rgb_path.encode("utf-8")
                    if not pb or len(pb) > 4096 or 0 in pb:
                        use_dsi2 = False
                        break
                    manifest_entries.append((start, w, h, hash64, pb))
            finally:
                with self._cache_lock:
                    for k in keep_keys:
                        rem = self._rgb_inflight.get(k, 0) - 1
                        if rem > 0:
                            self._rgb_inflight[k] = rem
                        else:
                            self._rgb_inflight.pop(k, None)
                    evicted_after = self._trim_rgb_locked(keep_keys if use_dsi2 else set())
                for ep in evicted_after:
                    try:
                        os.unlink(ep)
                    except OSError:
                        pass

        if use_dsi2:
            dsi_key = ("DSI2", self.image_token, tuple(manifest_entries))
            self.dir.mkdir(parents=True, exist_ok=True)
            linked = self._link_cached_dsi(dsi_key)
            if linked is not None:
                return out, linked
            fd, path = tempfile.mkstemp(prefix=f"strata-ds-pics-p{os.getpid()}-", suffix=".dsi", dir=str(self.dir))
            nbytes = 8
            try:
                with os.fdopen(fd, "wb", buffering=65536) as f:
                    f.write(b"DSI2" + struct.pack("<i", len(manifest_entries)))
                    for start, w, h, hash64, pb in manifest_entries:
                        f.write(struct.pack("<qiiQI", start, w, h, hash64, len(pb)))
                        f.write(pb)
                        nbytes += 28 + len(pb)
            except Exception:
                try:
                    os.unlink(path)
                except OSError:
                    pass
                raise
            self._store_cached_dsi(dsi_key, path, nbytes)
            return out, path

        dsi_key = None
        if keys is not None and len(keys) == len(entries):
            dsi_key = ("DSI1", self.image_token, tuple((start, w, h, k) for (start, w, h, _), k in zip(entries, keys)))
            self.dir.mkdir(parents=True, exist_ok=True)
            linked = self._link_cached_dsi(dsi_key)
            if linked is not None:
                return out, linked

        self.dir.mkdir(parents=True, exist_ok=True)
        fd, path = tempfile.mkstemp(prefix=f"strata-ds-pics-p{os.getpid()}-", suffix=".dsi", dir=str(self.dir))
        nbytes = 8
        try:
            with os.fdopen(fd, "wb", buffering=1024 * 1024) as f:
                f.write(b"DSI1" + struct.pack("<i", len(entries)))
                for start, w, h, rgb in entries:
                    f.write(struct.pack("<qii", start, w, h))
                    f.write(rgb)
                    nbytes += 16 + len(rgb)
        except Exception:
            try:
                os.unlink(path)
            except OSError:
                pass
            raise
        if dsi_key is not None:
            self._store_cached_dsi(dsi_key, path, nbytes)
        return out, path

    def build(self, ids: list[int], pictures: list[bytes], *, count_only: bool = False) -> tuple[list[int], str | None]:
        """Expand each placeholder to its span. Only generation needs the pixels in a DSI1 file."""
        if count_only:
            return self._expand_sizes(ids, [self._size_bytes(data) for data in pictures]), None
        batch = self._prepare_batch(pictures)
        return self._write_dsi(ids, [r for r, _ in batch], [k for _, k in batch])

    def build_sources(self, ids: list[int], sources: list, loader, *, count_only: bool = False) -> tuple[list[int], str | None]:
        """Expand image placeholders from raw sources (bytes, data: URI, or path), reusing cached prepared frames."""
        if count_only:
            return self._expand_sizes(ids, [self._size_source(src, loader) for src in sources]), None
        batch = self._prepare_batch(sources, loader)
        return self._write_dsi(ids, [r for r, _ in batch], [k for _, k in batch])
