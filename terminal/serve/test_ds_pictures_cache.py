"""Tests for DsPictures LRU cache, parallel cold decode, hardlink .dsi reuse, and count_only."""
from __future__ import annotations

import base64
import concurrent.futures
import io
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from serve import ds_pictures  # noqa: E402
from serve.server import Vision  # noqa: E402


def _png_bytes(w: int, h: int, color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="PNG")
    return buf.getvalue()


class DsPicturesCacheAndParallel(unittest.TestCase):
    def test_parallel_cold_decode_parity_and_uri_cache(self):
        with tempfile.TemporaryDirectory() as d:
            pics_seq = ds_pictures.DsPictures(image_token=129264, tmp_dir=d, decode_workers=1)
            pics_par = ds_pictures.DsPictures(image_token=129264, tmp_dir=d, decode_workers=4)
            raws = [_png_bytes(160 + i * 7, 120 + i * 5, (i * 23 % 255, i * 41 % 255, i * 67 % 255)) for i in range(8)]
            uris = ["data:image/png;base64," + base64.b64encode(r).decode("ascii") for r in raws]
            ids = [1] + [129264] * len(uris) + [2]

            ids_s, path_s = pics_seq.build_sources(ids, uris, Vision.load)
            ids_p, path_p = pics_par.build_sources(ids, uris, Vision.load)
            self.assertEqual(ids_s, ids_p)
            self.assertEqual(Path(path_s).read_bytes(), Path(path_p).read_bytes())

            # Warm repeat turn skips loader (base64) and Pillow decode AND reuses cached .dsi via hardlink
            with mock.patch.object(pics_par, "decode", side_effect=AssertionError("should hit cache")):
                ids_w, path_w = pics_par.build_sources(ids, uris, lambda _u: (_ for _ in ()).throw(AssertionError("should skip loader")))
            self.assertEqual(ids_w, ids_p)
            self.assertNotEqual(path_w, path_p)
            self.assertEqual(os.stat(path_w).st_ino, os.stat(path_p).st_ino)
            self.assertEqual(Path(path_w).read_bytes(), Path(path_s).read_bytes())

            # Unlinking per-request paths leaves the cached inode intact for subsequent turns
            os.unlink(path_p)
            os.unlink(path_w)
            ids_w2, path_w2 = pics_par.build_sources(ids, uris, Vision.load)
            self.assertEqual(ids_w2, ids_s)
            self.assertEqual(Path(path_w2).read_bytes(), Path(path_s).read_bytes())

            # count_only returns exact same expanded ids without creating a .dsi file
            ids_c, path_c = pics_par.build_sources(ids, uris, Vision.load, count_only=True)
            self.assertEqual(ids_c, ids_s)
            self.assertIsNone(path_c)

            os.unlink(path_s)
            os.unlink(path_w2)
            pics_seq.clear_caches()
            pics_par.clear_caches()
            self.assertEqual(list(Path(d).iterdir()), [])

    def test_concurrent_hardlink_requests_and_eviction(self):
        with tempfile.TemporaryDirectory() as d:
            pics = ds_pictures.DsPictures(image_token=129264, tmp_dir=d, dsi_cache_max_entries=2, decode_workers=4)
            pngs = [_png_bytes(84, 84, (c, 10, 20)) for c in (10, 20, 30)]
            ids = [1, 129264, 2]

            def worker(i: int):
                out_ids, p = pics.build(ids, [pngs[i % 3]])
                data = Path(p).read_bytes()
                os.unlink(p)
                return out_ids, data

            with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
                res = list(ex.map(worker, range(24)))
            self.assertEqual(len(res), 24)
            for i in range(3):
                self.assertEqual(res[i], res[i + 3])
            pics.clear_caches()
            self.assertEqual(list(Path(d).iterdir()), [])

    def test_bad_image_raises_and_does_not_poison_cache(self):
        with tempfile.TemporaryDirectory() as d:
            pics = ds_pictures.DsPictures(image_token=129264, tmp_dir=d, decode_workers=4)
            good = _png_bytes(84, 84, (1, 2, 3))
            with self.assertRaises(ValueError):
                pics.build([129264, 129264], [good, b"not-a-png"])
            out_ids, path = pics.build([129264], [good])
            self.assertGreater(len(out_ids), 1)
            os.unlink(path)
            pics.clear_caches()



class DsPicturesDsi2Tests(unittest.TestCase):
    @staticmethod
    def _parse_dsi1(path: str):
        raw = Path(path).read_bytes()
        assert raw[:4] == b"DSI1"
        n, = struct.unpack_from("<i", raw, 4)
        off = 8
        out = []
        for _ in range(n):
            start, w, h = struct.unpack_from("<qii", raw, off)
            off += 16
            rgb = raw[off:off + w * h * 3]
            off += w * h * 3
            out.append((start, w, h, rgb))
        assert off == len(raw)
        return out

    @staticmethod
    def _parse_dsi2(path: str):
        """Exact Python mirror of engine/src/dsv41/ds4_main.cpp read_pics() + load_pic_rgb()."""
        raw = Path(path).read_bytes()
        assert raw[:4] == b"DSI2"
        n, = struct.unpack_from("<i", raw, 4)
        off = 8
        out = []
        for _ in range(n):
            start, w, h, hash64, plen = struct.unpack_from("<qiiQI", raw, off)
            off += 28
            assert 0 < plen <= 4096
            pb = raw[off:off + plen]
            off += plen
            assert 0 not in pb
            rgb_path = pb.decode("utf-8")
            rgb = Path(rgb_path).read_bytes()
            assert len(rgb) == w * h * 3
            out.append((start, w, h, hash64, rgb_path, rgb))
        assert off == len(raw)
        return out

    @staticmethod
    def _mk_png(w: int, h: int, color: tuple[int, int, int]) -> bytes:
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGB", (w, h), color).save(buf, format="PNG")
        return buf.getvalue()

    def test_dsi2_manifest_matches_cpp_reader_and_dsi1_bit_exact(self):
        import concurrent.futures
        imgs = [self._mk_png(84, 42, (i * 30, 50, 200 - i * 20)) for i in range(4)]
        with tempfile.TemporaryDirectory() as td:
            p1 = ds_pictures.DsPictures(image_token=999, tmp_dir=td, dsi2=False)
            p2 = ds_pictures.DsPictures(image_token=999, tmp_dir=td, dsi2=True, rgb_cache_max_entries=2)
            base = [10, 999, 20, 999, 30, 999, 40, 999, 50]

            ids1, path1 = p1.build(list(base), imgs)
            ids2, path2 = p2.build(list(base), imgs)
            self.assertEqual(ids1, ids2)

            e1 = self._parse_dsi1(path1)
            e2 = self._parse_dsi2(path2)
            self.assertEqual(len(e1), 4)
            self.assertEqual(len(e2), 4)
            # All 4 keep_keys survived despite rgb_cache_max_entries=2, and RGB bytes match DSI1 bit-for-bit!
            for (s1, w1, h1, rgb1), (s2, w2, h2, h64, rpath, rgb2) in zip(e1, e2):
                self.assertEqual((s1, w1, h1), (s2, w2, h2))
                self.assertEqual(rgb1, rgb2)
                self.assertGreater(h64, 0)
                self.assertTrue(Path(rpath).is_file())
            self.assertLess(Path(path2).stat().st_size, 1024)

            # Incremental 4+1 turn reuses all 4 existing .rgb paths & hashes
            img5 = self._mk_png(84, 42, (250, 10, 10))
            ids2b, path2b = p2.build(list(base) + [999], imgs + [img5])
            e2b = self._parse_dsi2(path2b)
            self.assertEqual([x[4] for x in e2b[:4]], [x[4] for x in e2])
            self.assertEqual([x[3] for x in e2b[:4]], [x[3] for x in e2])

            # 16-thread stress + zero leaked .rgb/.dsi after clear_caches()
            def worker(_):
                _, pp = p2.build(list(base), imgs)
                parsed = self._parse_dsi2(pp)
                os.unlink(pp)
                return len(parsed)

            with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
                self.assertEqual(list(ex.map(worker, range(32))), [4] * 32)

            for pp in (path1, path2, path2b):
                os.unlink(pp)
            p1.clear_caches()
            p2.clear_caches()
            self.assertEqual(list(Path(td).iterdir()), [])

if __name__ == "__main__":
    unittest.main()
