"""Pictures for DeepSeek-V4.1-Flash-1214 through the engine's OWN vision tower (`strata-dsv41 --mmproj ...`).

Supports both direct-GGUF `--mmproj` (`mmproj-Q8_0.gguf` / `mmproj-BF16.gguf`) and legacy `--pack` (`ds4.txt`),
with CPU (0 VRAM) default on < 22 GB discrete cards, GPU default on >= 24 GB / UMA, and explicit `--vision-mode cpu|gpu`.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import io
import os
import struct
import tempfile
import threading
from pathlib import Path

from strata_control import dsv41_family as fam

PICTURE_FORMATS = ("JPEG", "PNG", "GIF", "BMP", "WEBP", "TIFF", "AVIF")

PATCH = 14
MERGE = 3
MAX_TOKENS = 1024
MIN_PIXELS = 0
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
                 cache_max_entries: int = 128, cache_max_bytes: int = 512 << 20):
        self.image_token = int(image_token)
        self.max_tokens = int(max_tokens)
        self.min_pixels = int(min_pixels)
        self.patch, self.merge = int(patch), int(merge)
        self.dir = Path(tmp_dir) if tmp_dir else Path(tempfile.gettempdir())
        self._cache_lock = threading.Lock()
        self._prep_cache: OrderedDict[tuple[bytes, int], tuple[int, int, bytes]] = OrderedDict()
        self._prep_bytes = 0
        self._prep_max_entries = max(0, int(cache_max_entries))
        self._prep_max_bytes = max(0, int(cache_max_bytes))
        self._src_cache: OrderedDict[tuple[bytes, int], tuple[bytes, int]] = OrderedDict()
        self._src_max_entries = max(0, int(cache_max_entries) * 2)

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
        pass

    def stop(self) -> None:
        pass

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
        return (hashlib.blake2b(data, digest_size=16).digest(), len(data))

    def _cache_get(self, key: tuple[bytes, int]) -> tuple[int, int, bytes] | None:
        if self._prep_max_entries <= 0 or self._prep_max_bytes <= 0:
            return None
        with self._cache_lock:
            val = self._prep_cache.get(key)
            if val is not None:
                self._prep_cache.move_to_end(key)
            return val

    def _cache_put(self, key: tuple[bytes, int], val: tuple[int, int, bytes]) -> None:
        if self._prep_max_entries <= 0 or self._prep_max_bytes <= 0:
            return
        nbytes = len(val[2])
        if nbytes > self._prep_max_bytes:
            return
        with self._cache_lock:
            old = self._prep_cache.pop(key, None)
            if old is not None:
                self._prep_bytes -= len(old[2])
            while self._prep_cache and (
                len(self._prep_cache) >= self._prep_max_entries
                or self._prep_bytes + nbytes > self._prep_max_bytes
            ):
                _, ev = self._prep_cache.popitem(last=False)
                self._prep_bytes -= len(ev[2])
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
        if isinstance(source, str) and source.startswith("data:") and self._src_max_entries > 0:
            skey = (hashlib.blake2b(source.encode("latin1", "ignore"), digest_size=16).digest(), len(source))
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

    def prepare(self, data: bytes) -> tuple[int, int, bytes]:
        """-> (width, height, RGB bytes) of the picture at the size the tower takes (LRU-cached by content hash)."""
        key = self._bytes_key(data)
        cached = self._cache_get(key)
        if cached is not None:
            return cached
        im = self.decode(data)
        w, h = fit_size(im.width, im.height, self.max_tokens, self.min_pixels, self.patch, self.merge)
        if (w, h) != im.size:
            from PIL import Image
            im = im.resize((w, h), Image.LANCZOS)
        res = (w, h, im.tobytes())
        self._cache_put(key, res)
        return res

    def prepare_source(self, source, loader=None) -> tuple[int, int, bytes]:
        """Load (if needed) and prepare a picture source, caching data: URIs so base64+PIL are skipped on repeat turns."""
        if isinstance(source, bytes):
            return self.prepare(source)
        if isinstance(source, str) and source.startswith("data:") and self._src_max_entries > 0:
            skey = (hashlib.blake2b(source.encode("latin1", "ignore"), digest_size=16).digest(), len(source))
            with self._cache_lock:
                pkey = self._src_cache.get(skey)
                if pkey is not None:
                    self._src_cache.move_to_end(skey)
            if pkey is not None:
                cached = self._cache_get(pkey)
                if cached is not None:
                    return cached
            if loader is None:
                from serve.server import Vision
                loader = Vision.load
            data = loader(source)
            pkey = self._bytes_key(data)
            res = self.prepare(data)
            with self._cache_lock:
                self._src_cache[skey] = pkey
                self._src_cache.move_to_end(skey)
                while len(self._src_cache) > self._src_max_entries:
                    self._src_cache.popitem(last=False)
            return res
        if loader is None:
            from serve.server import Vision
            loader = Vision.load
        return self.prepare(loader(source))

    def encode(self, source) -> None:
        self.prepare_source(source)

    def _write_dsi(self, ids: list[int], prepared: list[tuple[int, int, bytes]]) -> tuple[list[int], str]:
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
        self.dir.mkdir(parents=True, exist_ok=True)
        fd, path = tempfile.mkstemp(prefix="strata-ds-pics-", suffix=".dsi", dir=str(self.dir))
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(b"DSI1" + struct.pack("<i", len(entries)))
                for start, w, h, rgb in entries:
                    f.write(struct.pack("<qii", start, w, h))
                    f.write(rgb)
        except Exception:
            try:
                os.unlink(path)
            except OSError:
                pass
            raise
        return out, path

    def build(self, ids: list[int], pictures: list[bytes], *, count_only: bool = False) -> tuple[list[int], str | None]:
        """Expand each placeholder to its span. Only generation needs the pixels in a DSI1 file."""
        if count_only:
            return self._expand_sizes(ids, [self._size_bytes(data) for data in pictures]), None
        return self._write_dsi(ids, [self.prepare(data) for data in pictures])

    def build_sources(self, ids: list[int], sources: list, loader, *, count_only: bool = False) -> tuple[list[int], str | None]:
        """Expand image placeholders from raw sources (bytes, data: URI, or path), reusing cached prepared frames."""
        if count_only:
            return self._expand_sizes(ids, [self._size_source(src, loader) for src in sources]), None
        return self._write_dsi(ids, [self.prepare_source(src, loader) for src in sources])
