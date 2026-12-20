import time
from unittest.mock import patch

import test_local as local


class Changes(local.unittest.TestCase):
    setUp = local.TestCoordinator.setUp
    enqueue = local.TestCoordinator.enqueue

    def test_delete_while_sending(self):
        self.enqueue(4)

        def reply(s, r):
            if r["seed"] == 1:
                self.q.pop(2)
            return str(r["seed"]), 1

        removed = local.co.extract(self.q[2])
        with patch.object(local.Fake, "ask", reply):
            self.worker.process(self.worker.current())
        self.assertIsNone(local.store.Store(self.c["cache"]).read(removed))

    def test_clear_on_active(self):
        self.enqueue(5)

        def reply(s, r):
            del self.q[1:]
            return "ok", 1

        with patch.object(local.Fake, "ask", reply):
            self.assertEqual(self.worker.process(self.worker.current())["response"], "ok")
        self.assertEqual(len(list(self.path.parent.glob("*.json"))), 1)

    def test_reorder_and_owner(self):
        self.enqueue(5)
        job = self.q[3]
        self.q[3] = (-1, *job[1:])
        self.q.insert(2, (1.5, "other", {}))
        self.worker.process(self.worker.current())
        self.assertEqual(self.c["calls"], [[0, 3, 1]])

    def test_timeout(self):
        self.enqueue(1)
        before = time.monotonic()
        self.worker.process(dict(self.worker.current(), collect_wait_ms=50))
        self.assertLess(time.monotonic() - before, 0.25)

    def test_late_snapshot(self):
        self.enqueue(2, 0)

        def reply(s, r):
            if r["seed"] == 0:
                self.enqueue(1)
            return "ok", 1

        with patch.object(local.Fake, "ask", reply):
            self.worker.process(self.worker.current())
        self.assertEqual(len(list(self.path.parent.glob("*.json"))), 2)

    def test_start_failure_cooldown(self):
        self.enqueue(3)
        with patch.object(local.Fake, "start", side_effect=RuntimeError("startup failure")) as start:
            for _ in range(2):
                with self.assertRaises(RuntimeError):
                    self.worker.process(self.worker.current())
            self.assertEqual(start.call_count, 1)
        self.assertEqual(self.c["stops"], 1)
