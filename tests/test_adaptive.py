import json
from unittest.mock import patch

import test_local as local


class Adaptive(local.unittest.TestCase):
    enqueue = local.TestCoordinator.enqueue

    def setUp(self):
        local.TestCoordinator.setUp(self)
        self.c.update(mode="local_prefetch", idle=3600)
        self.addCleanup(self.worker.shutdown)
        self.enqueue(40)
        for item in self.q:
            inputs = item[2]["p"]["inputs"]
            req = json.loads(inputs["request_json"])
            inputs["request_json"] = json.dumps(dict(req, prefetch_depth=12))

    def step(self):
        current = self.worker.current()
        self.worker.process(current)
        if len(self.q) > 1:
            self.worker.lookahead(current)
        self.worker.yield_to_decoder()
        self.worker.idle()
        self.q.pop(0)

    def test_queue(self):
        self.step()
        self.assertEqual(self.c["calls"], [list(range(13))])
        for _ in range(7):
            self.step()
        self.assertEqual(len(self.c["calls"]), 1)
        self.step()
        self.assertEqual(self.c["calls"][1], list(range(13, 21)))
        while self.q:
            self.step()
        self.assertEqual([len(x) for x in self.c["calls"]], [13, 8, 8, 8, 3])
        self.assertEqual(sum(self.c["calls"], []), list(range(40)))

    def test_incremental_queue(self):
        rest, self.q = self.q[2:], self.q[:2]
        with patch.object(local.co.time, "sleep", side_effect=lambda t: self.q.append(rest.pop(0))):
            self.step()
        self.assertEqual(self.c["calls"][0], list(range(13)))

    def test_decoder_priority_and_partial_refill(self):
        original = local.Fake.ask

        def ask(service, r):
            if r["seed"] == 6:
                self.worker.yield_to_decoder()
            return original(service, r)

        with patch.object(local.Fake, "ask", ask):
            self.step()
        self.assertEqual(self.c["calls"], [list(range(7))])
        self.step()
        self.assertEqual(self.c["calls"][1], list(range(7, 14)))

    def test_startup_retries(self):
        self.worker.process(self.worker.current())
        self.worker.idle()
        failures = [RuntimeError("Insufficient free GPU memory"), BlockingIOError(), None]
        with patch.object(local.Fake, "start", side_effect=failures) as start, patch.object(local.co.time, "sleep"):
            self.worker.lookahead(self.worker.current())
            self.assertEqual(start.call_count, 3)
        self.assertEqual(len(self.c["calls"][0]), 9)

    def test_cancel_load(self):
        self.worker.process(self.worker.current())
        self.worker.idle()

        def start(service, release, cancel):
            self.worker.yield_to_decoder()
            self.assertTrue(cancel())
            raise RuntimeError("Local startup failed or cancelled")

        with patch.object(local.Fake, "start", start):
            self.worker.lookahead(self.worker.current())
        self.assertFalse(self.worker.failure)
        self.assertIsNone(self.worker.resident)

    def test_error_does_not_poison_cache(self):
        self.c["bad"] = 1
        self.step()
        del self.c["bad"]
        self.assertEqual(self.worker.process(self.worker.current())["response"], "1move1")

    def test_other_group(self):
        self.q.insert(5, (4.5, "other", {}))
        with patch.object(local.co.time, "sleep", side_effect=lambda t: t == 0.2 and self.worker.yield_to_decoder()):
            self.step()
        self.assertEqual(self.c["calls"], [list(range(5))])

    def test_old_mode(self):
        r = self.worker.current()
        del r["prefetch_depth"]
        self.worker.process(r)
        self.worker.lookahead(r)
        self.assertEqual(self.c["calls"], [[0, 1]])

    def test_decoder_reservation(self):
        from concurrent.futures import ThreadPoolExecutor
        self.c["gpu"] = "test-device"
        self.worker.process(self.worker.current())
        release = self.worker.reserve_decode_gpu(self.c["gpu"])
        self.assertIsNone(self.worker.resident)
        with self.assertRaises(RuntimeError):
            self.worker.reserve_decode_gpu(self.c["gpu"])
        with ThreadPoolExecutor(2) as pool:
            try:
                self.assertTrue(pool.submit(self.worker.process, self.worker.current()).result(1))
                miss = pool.submit(self.worker.process, local.co.extract(self.q[1]))
                self.assertFalse(miss.done())
            finally:
                release()
            self.assertTrue(miss.result(2))

    def test_skip_small_top_up(self):
        original = local.Fake.ask

        def stop_at_eleven(service, req):
            if req["seed"] == 11:
                self.worker.yield_to_decoder()
            return original(service, req)

        with patch.object(local.Fake, "ask", stop_at_eleven):
            self.step()
        self.step()
        self.assertEqual(len(self.c["calls"]), 1)

    def test_invalid_completion_retry_keeps_identity(self):
        r = dict(self.worker.current(), temperature=0.8, max_tokens=250)
        error = local.co.InvalidCompletion("token limit reached")
        with patch.object(local.Fake, "ask", side_effect=[error, ("valid", 4)]) as ask:
            row = self.worker.process(r)
            self.assertEqual(row["response"], "valid")
            self.assertEqual(row["seed"], r["seed"])
            self.assertNotEqual(row["used_seed"], r["seed"])
            self.assertEqual(ask.call_args.args[0], dict(r, seed=row["used_seed"]))
            self.assertEqual(self.worker.process(r), row)
            self.assertEqual(ask.call_count, 2)
            self.assertEqual(len(self.c["calls"]), 1)

    def test_persistent_invalid_completion_does_not_block_following_jobs(self):
        inputs = self.q[3][2]["p"]["inputs"]
        failed = dict(json.loads(inputs["request_json"]), temperature=0.8)
        inputs["request_json"] = json.dumps(failed)
        seeds = []
        original = local.Fake.ask

        def ask(service, req):
            if req["token"] == failed["token"]:
                seeds.append(req["seed"])
                if len(seeds) <= 2:
                    raise local.co.InvalidCompletion("token limit reached")
            return original(service, req)

        with patch.object(local.Fake, "ask", ask):
            self.step()
            self.assertIn(12, self.c["calls"][0])
            self.assertIsNone(local.store.Store(self.c["cache"]).read(failed))
            self.step()
            self.step()
            self.assertEqual(len(seeds), 2)
            row = self.worker.process(self.worker.current())
            self.assertEqual(len(set(seeds)), 3)
            self.assertEqual(row["used_seed"], seeds[-1])

    def test_greedy_and_decoder_yield_suppress_retry(self):
        error = local.co.InvalidCompletion("empty response")
        r = self.worker.current()
        for temperature, allowed in [(0, True), (0.8, False)]:
            with patch.object(local.Fake, "ask", side_effect=error) as ask:
                with self.assertRaises(local.co.InvalidCompletion):
                    self.worker.generate(local.Fake(self.c), dict(r, temperature=temperature), lambda: allowed)
                self.assertEqual(ask.call_count, 1)
