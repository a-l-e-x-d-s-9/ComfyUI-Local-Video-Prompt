import json
import logging
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from .local_store import Store, check
from .service import Service


def extract(item):
    for node in item[2].values():
        if node.get("class_type") == "LocalVideoPrompt":
            r = json.loads(node["inputs"].get("request_json") or "{}")
            if "token" in r:
                return dict(r, prompt_id=item[1])


class Coordinator:
    def __init__(self, snapshot, config, release, interrupt, factory=Service):
        self.snapshot = snapshot
        self.config = config
        self.release = release
        self.interrupt = interrupt
        self.factory = factory
        self.lock = threading.RLock()
        self.resident = None
        self.timer = None
        self.failure = {}
        self.blocked = False
        self.stopping = False

    def pending(self, r):
        running, q = self.snapshot()
        if not running or running[0][1] != r["prompt_id"]:
            return []
        result = []
        for item in sorted(q, key=lambda x: (x[0], x[1])):
            other = extract(item)
            if not other or other["group"] != r["group"] or other.get("deferred"):
                break
            result.append(other)
        return result

    def collect(self, r):
        limit = r["batch_size"]
        end = time.monotonic() + r["collect_wait_ms"] / 1000
        while True:
            queue = self.pending(r)
            if not limit or len(queue) + 1 >= limit or time.monotonic() >= end or self.interrupt():
                return [r] + (queue[: limit - 1] if limit else queue)
            time.sleep(min(0.04, max(0, end - time.monotonic())))

    def stop(self, service):
        logging.info("Local video: releasing LLM")
        try:
            service.close()
        except Exception:
            self.blocked = True
            raise
        logging.info("Local video: GPU recovered")

    def idle(self):
        with self.lock:
            if self.timer:
                self.timer.cancel()
            if self.resident:
                s = self.resident
                self.resident = None
                self.stop(s)

    def shutdown(self):
        self.stopping = True
        self.idle()

    def process(self, r, ahead=False):
        with self.lock:
            if self.stopping:
                raise InterruptedError()
            if self.blocked:
                raise RuntimeError("GPU recovery failed. Inspect nvidia-smi and restart ComfyUI.")
            c = self.config(r)
            store = Store(c["cache"])
            batch = c["mode"] == "local_batch"
            if self.resident and (batch or self.resident.c != c):
                self.idle()
            check(r)
            row = store.read(r)
            if row:
                if row["error"]:
                    raise RuntimeError(row["error"])
                logging.info("Local video: cached prompt")
                return row
            if self.failure.get(r["profile"], 0) > time.monotonic():
                raise RuntimeError("Local profile cooling down after startup failure. Retry in 30 seconds.")
            jobs = self.collect(r) if batch else [r]
            if self.interrupt() or self.stopping:
                raise InterruptedError()
            if (
                self.resident
                and getattr(self.resident, "proc", None)
                and self.resident.proc.poll() is not None
            ):
                self.idle()
            s = self.resident or self.factory(c)

            def cancelled():
                return self.stopping or self.interrupt()

            def live(job):
                if not ahead and job is r:
                    return True
                if ahead:
                    running, q = self.snapshot()
                    if not running:
                        return False
                    head = extract(running[0])
                    return bool(
                        head
                        and (
                            head["token"] == job["token"]
                            or any(x["token"] == job["token"] for x in self.pending(head)[:1])
                        )
                    )
                return any(x["token"] == job["token"] for x in self.pending(r))

            pool = ThreadPoolExecutor(c["slots"])
            futures = {}
            history = ""
            keep = False
            try:
                if not self.resident:
                    try:
                        start = time.monotonic()
                        s.start(self.release if batch else lambda: None, cancelled)
                        logging.info("Local video: ready in %.2fs", time.monotonic() - start)
                    except Exception:
                        self.failure[r["profile"]] = time.monotonic() + 30
                        raise
                for index, job in enumerate(jobs):
                    if cancelled():
                        raise InterruptedError()
                    if not live(job):
                        continue
                    if self.config(job) != c:
                        if job is r:
                            raise RuntimeError("Configuration changed")
                        break
                    try:
                        check(job)
                        if store.read(job):
                            continue
                    except Exception:
                        if job is r:
                            raise
                        break
                    logging.info("Local video: preparing %d/%d", index + 1, len(jobs))
                    context = history if job["diversity"] else ""
                    req = dict(job)
                    if context:
                        req["system_message"] += "\nAvoid repeating this action when possible: " + context
                    futures[pool.submit(s.ask, req)] = (job, context)
                    if index + 1 < len(jobs) and len(futures) < c["slots"] and not job["diversity"]:
                        continue
                    self.finish(futures, store, live, cancelled)
                    if job["diversity"]:
                        history = (store.read(job) or {}).get("response", "")[:240]
                self.finish(futures, store, live, cancelled)
                row = store.read(r)
                if not row or row["error"]:
                    raise RuntimeError(row["error"] if row else "Local job removed")
                if not batch:
                    self.resident = s
                    if self.timer:
                        self.timer.cancel()

                    def expire():
                        with self.lock:
                            if self.timer is threading.current_thread():
                                self.idle()

                    self.timer = threading.Timer(c["idle"], expire)
                    self.timer.daemon = True
                    self.timer.start()
                    keep = True
                return row
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
                if not keep:
                    self.resident = None
                    self.stop(s)

    def finish(self, futures, store, live, cancelled):
        while futures:
            if cancelled():
                raise InterruptedError()
            for f in wait(futures, timeout=0.08, return_when=FIRST_COMPLETED).done:
                job, context = futures.pop(f)
                if cancelled() or not live(job):
                    continue
                try:
                    text, _ = f.result()
                    check(job)
                except Exception:
                    logging.warning("Local video: generation failed")
                    store.write(
                        job,
                        "",
                        "Local generation failed. Verify the image, model and token budget, then requeue.",
                        context,
                    )
                else:
                    store.write(job, text, context=context)

    def current(self):
        running, _ = self.snapshot()
        if not running or not (r := extract(running[0])):
            raise RuntimeError("Local submission unresolved. Check profile, first frame and prompt inputs.")
        return r

    def lookahead(self, r):
        try:
            while not self.stopping:
                running, q = self.snapshot()
                if not running or running[0][1] != r["prompt_id"]:
                    return
                if q:
                    for job in self.pending(r)[:1]:
                        self.process(job, True)
                    return
                time.sleep(0.1)
        except Exception:
            logging.warning("Local video: lookahead unavailable")
