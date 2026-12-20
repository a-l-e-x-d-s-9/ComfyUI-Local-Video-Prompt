import hashlib
import json
import tempfile
import time
import unittest
import uuid
from pathlib import Path

from support import module

store = module("local_store")
co = module("coordinator")


class Fake:
    def __init__(self, c):
        self.c = c

    def start(self, release, cancel):
        release()
        self.c["calls"].append([])

    def ask(self, r):
        i = r["seed"]
        self.c["calls"][-1].append(i)
        if i == 0:
            time.sleep(0.005)
        if i == self.c.get("bad"):
            raise ValueError()
        return str(i) + r["user_input"], 1

    def close(self):
        self.c["stops"] += 1
        if self.c.get("broken"):
            raise RuntimeError()


class TestCoordinator(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "frame"
        self.path.write_bytes(b"frame")
        self.c = dict(mode="local_batch", cache=tmp.name, slots=1, calls=[], stops=0)
        self.q = []
        self.cancel = False
        self.worker = co.Coordinator(
            lambda: (self.q[:1], self.q[1:][::-1]), lambda r: self.c, lambda: None, lambda: self.cancel, Fake
        )

    def enqueue(self, n, limit=30):
        for i in range(n):
            r = dict(
                token=uuid.uuid4().hex,
                seed=i,
                user_input="move" + str(i),
                profile="test",
                batch_size=limit,
                group="A",
                identity=str(i),
                image_path=str(self.path),
                digest=hashlib.sha256(b"frame").hexdigest(),
                collect_wait_ms=0,
                diversity=False,
            )
            self.q.append(
                (
                    i,
                    str(i),
                    {"p": dict(class_type="LocalVideoPrompt", inputs={"request_json": json.dumps(r)})},
                )
            )

    def run_all(self):
        while self.q:
            r = self.worker.current()
            self.assertEqual(self.worker.process(r)["response"], str(r["seed"]) + r["user_input"])
            self.q.pop(0)

    def test_counts(self):
        for n in [1, 29, 30, 31, 65]:
            self.c["calls"].clear()
            self.enqueue(n)
            self.run_all()
            self.assertEqual([len(x) for x in self.c["calls"]], [min(n - i, 30) for i in range(0, n, 30)])

    def test_all_and_reverse(self):
        self.c["slots"] = 2
        self.enqueue(31, 0)
        self.run_all()
        self.assertEqual(self.c["stops"], 1)

    def test_boundary(self):
        self.enqueue(4)
        self.q.insert(2, (1.5, "other", {}))
        self.worker.process(self.worker.current())
        self.assertEqual(self.c["calls"], [[0, 1]])

    def test_pending_failure(self):
        self.enqueue(3)
        self.c["bad"] = 1
        self.worker.process(self.worker.current())
        self.q.pop(0)
        with self.assertRaises(RuntimeError):
            self.worker.process(self.worker.current())
        self.q.pop(0)
        self.run_all()
        self.assertEqual(self.c["stops"], 1)

    def test_resume(self):
        self.enqueue(1)
        r = self.worker.current()
        self.worker.process(r)
        self.worker.process(r)
        self.assertEqual(self.c["stops"], 1)
        with self.assertRaises(ValueError):
            self.worker.process(dict(r, identity="changed"))
        self.path.write_bytes(b"other")
        with self.assertRaises(ValueError):
            self.worker.process(r)

    def test_block_after_shutdown(self):
        self.enqueue(2)
        self.c["broken"] = True
        for _ in range(2):
            with self.assertRaises(RuntimeError):
                self.worker.process(self.worker.current())

    def test_interrupt(self):
        self.enqueue(2)
        self.cancel = True
        with self.assertRaises(InterruptedError):
            self.worker.process(self.worker.current())
