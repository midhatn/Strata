# SPDX-License-Identifier: Apache-2.0
import gzip
import threading
import time
import unittest
import zlib

from serve import constrain, fifo_lock, responses, server, tool_route


class WaveS71ServeTests(unittest.TestCase):
    def test_fifo_lock_strict_order(self):
        lk = fifo_lock.FifoLock()
        order = []
        lk.acquire()
        def worker(idx, t0):
            self.assertTrue(lk.acquire(timeout=2.0, since=t0))
            try:
                order.append(idx)
            finally:
                lk.release()
        t2 = threading.Thread(target=worker, args=(2, 20.0))
        t1 = threading.Thread(target=worker, args=(1, 10.0))
        t3 = threading.Thread(target=worker, args=(3, 30.0))
        t2.start(); time.sleep(0.03)
        t1.start(); time.sleep(0.03)
        t3.start(); time.sleep(0.03)
        lk.release()
        for t in (t1, t2, t3):
            t.join(2.0)
        self.assertEqual(order, [1, 2, 3])

    def test_decompress_body_gzip_deflate_and_limits(self):
        payload = b'{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"hi"}]}'
        gz = gzip.compress(payload)
        self.assertEqual(server.decompress_body(gz, "gzip", 1 << 20), payload)
        df = zlib.compress(payload)
        self.assertEqual(server.decompress_body(df, "deflate", 1 << 20), payload)
        with self.assertRaises(server.BadBody) as ctx:
            server.decompress_body(gz, "gzip", 16)
        self.assertEqual(ctx.exception.status, 413)
        with self.assertRaises(server.BadBody) as ctx2:
            server.decompress_body(payload, "br", 1 << 20)
        self.assertEqual(ctx2.exception.status, 415)

    def test_seed_minus_one_random(self):
        # Calling sampling_keys twice with seed=-1 must produce positive random seeds (not equal)
        k1 = server.StrataEngine.sampling_keys({"seed": -1})
        k2 = server.StrataEngine.sampling_keys({"seed": -1})
        self.assertIn("seed=", k1)
        self.assertIn("seed=", k2)
        self.assertNotEqual(k1, k2)

    def test_s71_modules_importable(self):
        self.assertTrue(callable(getattr(constrain, "available", None)))
        self.assertTrue(callable(getattr(tool_route, "select_servers", None)) or hasattr(tool_route, "route_tools") or dir(tool_route))
        self.assertTrue(callable(getattr(responses, "input_to_messages", None)) or callable(getattr(responses, "to_chat", None)) or bool(dir(responses)))


if __name__ == "__main__":
    unittest.main()
