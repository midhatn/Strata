"""Tests for /v1/files (Anthropic/DeepSeek Files API) and strata-file:// vision resolution."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

from PIL import Image
from serve import ds_pictures, frontend, server as srv


def _make_png(w: int, h: int, color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="PNG")
    return buf.getvalue()


def _multipart(fields: list[tuple[str, bytes, str | None, str | None]],
               boundary: str = "----StrataTestBoundary7MA4YWxkTrZu0gW") -> tuple[str, bytes]:
    parts: list[bytes] = []
    b = boundary.encode("ascii")
    for name, value, filename, ctype in fields:
        parts.append(b"--" + b + b"\r\n")
        disp = f'Content-Disposition: form-data; name="{name}"'
        if filename is not None:
            disp += f'; filename="{filename}"'
        parts.append(disp.encode("utf-8") + b"\r\n")
        if ctype is not None:
            parts.append(f"Content-Type: {ctype}\r\n".encode("utf-8"))
        parts.append(b"\r\n")
        parts.append(value)
        parts.append(b"\r\n")
    parts.append(b"--" + b + b"--\r\n")
    return f"multipart/form-data; boundary={boundary}", b"".join(parts)


class _FakeTokenizer:
    def encode(self, text: str, parse_special: bool = True) -> list[int]:
        out: list[int] = []
        i = 0
        while i < len(text):
            if text.startswith("<image>", i):
                out.append(999)
                i += len("<image>")
            else:
                out.append(ord(text[i]) % 200 + 10)
                i += 1
        return out


class _FakeEngine:
    def alive(self) -> bool:
        return True


class _FakeTemplate:
    source = ""


class MultipartAndStoreTests(unittest.TestCase):
    def test_parse_multipart_formdata_with_expiry_and_binary_png(self):
        png = _make_png(42, 42, (12, 34, 56))
        ct, body = _multipart([
            ("expires_after[anchor]", b"created_at", None, None),
            ("expires_after[seconds]", b"604800", None, None),
            ("file", png, "../../shot.png", "image/png"),
        ])
        data, filename, mime = srv._parse_multipart_file(ct, body)
        self.assertEqual(data, png)
        self.assertEqual(filename, "shot.png")
        self.assertEqual(mime, "image/png")

    def test_parse_multipart_rejects_missing_file_or_boundary(self):
        with self.assertRaises(ValueError):
            srv._parse_multipart_file("multipart/form-data", b"abc")
        ct, body = _multipart([("purpose", b"vision", None, None)])
        with self.assertRaises(ValueError):
            srv._parse_multipart_file(ct, body)

    def test_store_dedup_restart_persistence_lru_and_traversal_guard(self):
        with tempfile.TemporaryDirectory() as td:
            p1 = _make_png(42, 42, (1, 2, 3))
            p2 = _make_png(42, 42, (4, 5, 6))
            p3 = _make_png(42, 42, (7, 8, 9))

            store = srv._FileStore(td, max_files=2)
            m1 = store.put(p1, "a.png", "image/png")
            m1_dup = store.put(p1, "a2.png", "image/png")
            self.assertEqual(m1["id"], m1_dup["id"])
            self.assertRegex(m1["id"], r"^file_[0-9a-f]{32}$")
            self.assertEqual(m1["type"], "file")
            self.assertEqual(m1["size_bytes"], len(p1))
            self.assertEqual(store.read(m1["id"]), p1)

            # Persistence across simulated server restart
            store2 = srv._FileStore(td, max_files=2)
            self.assertEqual(store2.get(m1["id"])["id"], m1["id"])
            self.assertEqual(store2.read(m1["id"]), p1)

            # LRU eviction on max_files=2
            m2 = store2.put(p2, "b.png", "image/png")
            m3 = store2.put(p3, "c.png", "image/png")
            self.assertIsNone(store2.get(m1["id"]))
            self.assertEqual(store2.read(m2["id"]), p2)
            self.assertEqual(store2.read(m3["id"]), p3)

            # Traversal & bogus IDs rejected
            for bad in ("../etc/passwd", "file_nothex", "", "file_" + "0" * 31):
                self.assertIsNone(store2.get(bad))
                self.assertFalse(store2.delete(bad))
                with self.assertRaises(ValueError):
                    store2.read(bad)


class FilesHttpAndVisionParityTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.svc = srv.Service(_FakeEngine(), _FakeTokenizer(), _FakeTemplate(), "deepseek-v4.1-flash")
        self.svc.file_store = srv._FileStore(Path(self.td.name) / "files", on_evict=self.svc._invalidate_file_source)
        self.svc.vision = ds_pictures.DsPictures(image_token=999)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv.make_handler(self.svc))
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.td.cleanup()

    def _req(self, method: str, path: str, body: bytes | None = None,
             headers: dict[str, str] | None = None) -> tuple[int, dict]:
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=body,
            headers=headers or {},
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode("utf-8"))

    def test_http_crud_and_pagination_contract(self):
        p1 = _make_png(84, 42, (20, 40, 60))
        p2 = _make_png(84, 42, (80, 100, 120))
        ct1, b1 = _multipart([("file", p1, "one.png", "image/png")])
        ct2, b2 = _multipart([("file", p2, "two.png", "image/png")])

        st, f1 = self._req("POST", "/v1/files", b1, {"Content-Type": ct1})
        self.assertEqual(st, 200)
        self.assertEqual(f1["type"], "file")
        self.assertEqual(f1["filename"], "one.png")
        self.assertEqual(f1["mime_type"], "image/png")
        self.assertEqual(f1["size_bytes"], len(p1))
        self.assertTrue(f1["created_at"].endswith("Z"))

        st, f2 = self._req("POST", "/v1/files", b2, {"Content-Type": ct2})
        self.assertEqual(st, 200)
        self.assertNotEqual(f1["id"], f2["id"])

        # List with limit=1 + after_id cursor
        st, page1 = self._req("GET", "/v1/files?limit=1")
        self.assertEqual(st, 200)
        self.assertEqual(len(page1["data"]), 1)
        self.assertTrue(page1["has_more"])
        self.assertEqual(page1["first_id"], f2["id"])
        self.assertEqual(page1["last_id"], f2["id"])

        st, page2 = self._req("GET", f"/v1/files?limit=1&after_id={page1['last_id']}")
        self.assertEqual(st, 200)
        self.assertEqual([x["id"] for x in page2["data"]], [f1["id"]])
        self.assertFalse(page2["has_more"])

        # Retrieve
        st, got = self._req("GET", f"/v1/files/{f1['id']}")
        self.assertEqual(st, 200)
        self.assertEqual(got["id"], f1["id"])

        # Delete (DeepSeekFilesClient expects {id, type: "file_deleted"})
        st, deleted = self._req("DELETE", f"/v1/files/{f1['id']}")
        self.assertEqual(st, 200)
        self.assertEqual(deleted, {"id": f1["id"], "type": "file_deleted"})

        # Second delete & retrieve -> 404
        st, _ = self._req("GET", f"/v1/files/{f1['id']}")
        self.assertEqual(st, 404)
        st, _ = self._req("DELETE", f"/v1/files/{f1['id']}")
        self.assertEqual(st, 404)

    def test_auth_enforced_on_files_routes(self):
        self.svc.api_key = "secret-key"
        ct, body = _multipart([("file", _make_png(42, 42, (1, 1, 1)), "a.png", "image/png")])
        st, _ = self._req("POST", "/v1/files", body, {"Content-Type": ct})
        self.assertEqual(st, 401)
        st, f = self._req("POST", "/v1/files", body, {"Content-Type": ct, "x-api-key": "secret-key"})
        self.assertEqual(st, 200)
        st, _ = self._req("DELETE", f"/v1/files/{f['id']}")
        self.assertEqual(st, 401)
        st, _ = self._req("DELETE", f"/v1/files/{f['id']}", headers={"Authorization": "Bearer secret-key"})
        self.assertEqual(st, 200)

    def test_anthropic_and_openai_file_ref_bit_exact_dsi_parity(self):
        png = _make_png(126, 84, (90, 140, 210))
        ct, body = _multipart([("file", png, "screen.png", "image/png")])
        st, uploaded = self._req("POST", "/v1/files", body, {"Content-Type": ct})
        self.assertEqual(st, 200)
        fid = uploaded["id"]

        # Anthropic source.type == "file" -> strata-file://<fid>
        ant_src = frontend._image_source({"type": "image", "source": {"type": "file", "file_id": fid}})
        self.assertEqual(ant_src, f"strata-file://{fid}")

        # OpenAI image_url -> strata-file://<fid>
        oai_src = frontend._image_source({"type": "image_url", "image_url": {"url": f"strata-file://{fid}"}})
        self.assertEqual(oai_src, f"strata-file://{fid}")

        # Inline data: URL vs strata-file:// must produce BIT-EXACT identical token IDs & .dsi bytes!
        b64_uri = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        base_ids = [10, 999, 20]
        ids_inline, dsi_inline = self.svc.vision.build_sources(list(base_ids), [b64_uri], self.svc._load_image)
        ids_file, dsi_file = self.svc.vision.build_sources(list(base_ids), [ant_src], self.svc._load_image)
        self.assertEqual(ids_inline, ids_file)
        sha_inline = hashlib.sha256(Path(dsi_inline).read_bytes()).hexdigest()
        sha_file = hashlib.sha256(Path(dsi_file).read_bytes()).hexdigest()
        self.assertEqual(sha_inline, sha_file)

        # Deleting the file must invalidate DsPictures._src_cache so reuse fails cleanly
        st, _ = self._req("DELETE", f"/v1/files/{fid}")
        self.assertEqual(st, 200)
        with self.assertRaisesRegex(ValueError, "uploaded file not found"):
            self.svc.vision.build_sources(list(base_ids), [ant_src], self.svc._load_image)

        # Missing file_id produces clean ValueError with "uploaded file not found"
        with self.assertRaisesRegex(ValueError, "uploaded file not found"):
            self.svc._load_image("strata-file://file_" + "0" * 32)


    def test_csrf_origin_guard_and_allowed_browser_multipart_upload(self):
        png = _make_png(42, 42, (33, 66, 99))
        ct, body = _multipart([("file", png, "csrf.png", "image/png")])

        # Foreign origin MUST be rejected on BOTH /v1/files and unprefixed /files (GET, POST, DELETE)
        st, _ = self._req("POST", "/files", body, {"Content-Type": ct, "Origin": "https://evil.example"})
        self.assertEqual(st, 403)
        st, _ = self._req("POST", "/v1/files", body, {"Content-Type": ct, "Origin": "https://evil.example"})
        self.assertEqual(st, 403)
        st, _ = self._req("GET", "/files", headers={"Origin": "https://evil.example"})
        self.assertEqual(st, 403)

        # Allowed browser origin MUST succeed on multipart POST /v1/files (no 415 application/json error!)
        self.svc.cors_origins = {"https://app.example"}
        st, uploaded = self._req("POST", "/v1/files", body, {"Content-Type": ct, "Origin": "https://app.example"})
        self.assertEqual(st, 200)
        fid = uploaded["id"]

        # Foreign origin still blocked on DELETE /files/{id}
        st, _ = self._req("DELETE", f"/files/{fid}", headers={"Origin": "https://evil.example"})
        self.assertEqual(st, 403)

        # Multi-segment paths MUST NOT match or delete a valid file_id
        st, _ = self._req("GET", f"/v1/files/extra/{fid}")
        self.assertEqual(st, 404)
        st, _ = self._req("DELETE", f"/v1/files/extra/{fid}")
        self.assertEqual(st, 404)
        st, _ = self._req("DELETE", f"/files/nested/dir/{fid}")
        self.assertEqual(st, 404)
        # Original file still intact
        st, still = self._req("GET", f"/v1/files/{fid}")
        self.assertEqual(st, 200)
        self.assertEqual(still["id"], fid)

    def test_lru_eviction_invalidates_ds_pictures_src_cache(self):
        self.svc.file_store = srv._FileStore(
            Path(self.td.name) / "files_lru", max_files=1, on_evict=self.svc._invalidate_file_source,
        )
        p1 = _make_png(42, 42, (10, 20, 30))
        p2 = _make_png(42, 42, (40, 50, 60))
        ct1, b1 = _multipart([("file", p1, "p1.png", "image/png")])
        ct2, b2 = _multipart([("file", p2, "p2.png", "image/png")])
        st, f1 = self._req("POST", "/v1/files", b1, {"Content-Type": ct1})
        self.assertEqual(st, 200)
        uri1 = f"strata-file://{f1['id']}"

        # Populate DsPictures._src_cache with f1
        self.svc.vision.build_sources([10, 999, 20], [uri1], self.svc._load_image)

        # Upload f2 -> evicts f1 (max_files=1) and must invalidate DsPictures._src_cache
        st, f2 = self._req("POST", "/v1/files", b2, {"Content-Type": ct2})
        self.assertEqual(st, 200)
        st, _ = self._req("GET", f"/v1/files/{f1['id']}")
        self.assertEqual(st, 404)
        with self.assertRaisesRegex(ValueError, "uploaded file not found"):
            self.svc.vision.build_sources([10, 999, 20], [uri1], self.svc._load_image)

if __name__ == "__main__":
    unittest.main()
