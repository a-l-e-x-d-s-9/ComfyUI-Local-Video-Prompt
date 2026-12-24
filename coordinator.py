import json
import logging
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from .local_store import Store, check
from .service import InvalidCompletion, Service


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
        self.decoder_request = None
        self.decode_events = {}
        self.deferred_tokens = set()
        self.refilling = None

    def reserve_decode_gpu(self, gpu):
        """Pause inference on this UUID until the returned release callback runs."""
        running, _ = self.snapshot()
        request = extract(running[0]) if running else None
        if request and self.config(request)["gpu"] == gpu:
            self.yield_to_decoder()
        with self.lock:
            prior = self.decode_events.get(gpu)
            if prior and not prior.is_set():
                raise RuntimeError("Decoder GPU already reserved")
            if self.resident and self.resident.c["gpu"] == gpu:
                self.idle()
            event = threading.Event()
            self.decode_events[gpu] = event
            # The worker must be able to release even during a foreground cache miss.
            return event.set

    def wait_for_decoder(self, gpu):
        event = self.decode_events.get(gpu)
        while event and not event.wait(0.2):
            if self.stopping or self.interrupt():
                raise InterruptedError()

    def yield_to_decoder(self):
        # Signal before the decoder waits for the current request's lock.
        running, _ = self.snapshot()
        if running:
            self.decoder_request = running[0][1]

    def pending(self, r, limit=None):
        running, q = self.snapshot()
        if not running or running[0][1] != r["prompt_id"]:
            return []
        result = []
        for item in sorted(q, key=lambda x: (x[0], x[1])):
            other = extract(item)
            if not other or other["group"] != r["group"] or other.get("deferred"):
                break
            result.append(other)
            if len(result) == limit:
                break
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

    def process(self, r, ahead=False, owner=None):
        with self.lock:
            def yielded():
                return owner is not None and self.decoder_request == owner

            if self.stopping or yielded():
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
            if not self.resident and "gpu" in c:
                self.wait_for_decoder(c["gpu"])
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
                            or any(x["token"] == job["token"] for x in self.pending(head, head.get("prefetch_depth", 1)))
                        )
                    )
                return any(x["token"] == job["token"] for x in self.pending(r))

            pool = ThreadPoolExecutor(c["slots"])
            futures = {}
            history = ""
            keep = False
            try:
                if not self.resident:
                    adaptive = bool(r.get("prefetch_depth"))
                    for attempt in range(3 if adaptive else 1):
                        try:
                            start = time.monotonic()
                            s.start(self.release if batch else lambda: None, lambda: cancelled() or yielded())
                            logging.info("Local video: ready in %.2fs", time.monotonic() - start)
                            break
                        except Exception as exc:
                            if cancelled() or yielded():
                                raise InterruptedError() from exc
                            transient = isinstance(exc, (BlockingIOError, TimeoutError)) or str(exc).startswith(
                                ("Insufficient free GPU memory", "Local startup failed")
                            )
                            if not adaptive or not transient or attempt == 2:
                                if not (adaptive and ahead):
                                    self.failure[r["profile"]] = time.monotonic() + 30
                                raise
                            logging.warning("Local video: startup retry %d (%s)", attempt + 1, exc)
                            previous, s = s, None
                            self.stop(previous)
                            for _ in range(10 * (attempt + 1)):
                                if cancelled() or yielded():
                                    raise InterruptedError()
                                time.sleep(0.1)
                            s = self.factory(c)
                for index, job in enumerate(jobs):
                    if cancelled() or yielded():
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

                    def retry_allowed(item=job):
                        return not cancelled() and not yielded() and live(item)

                    future = pool.submit(self.generate, s, req, retry_allowed)
                    futures[future] = (job, context)
                    if index + 1 < len(jobs) and len(futures) < c["slots"] and not job["diversity"]:
                        continue
                    self.finish(futures, store, live, cancelled, owner is not None)
                    if job["diversity"]:
                        history = (store.read(job) or {}).get("response", "")[:240]
                self.finish(futures, store, live, cancelled, owner is not None)
                row = store.read(r)
                deferred = ahead and not row and r["token"] in self.deferred_tokens
                if not deferred and (not row or row["error"]):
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
                    if s is not None:
                        self.stop(s)

    def generate(self, service, request, retry_allowed):
        """Retry invalid sampled output once in the same model session."""
        offsets = (0,)
        if request.get("prefetch_depth") and request.get("temperature", 0) > 0:
            offsets = (2,) if request["token"] in self.deferred_tokens else (0, 1)
        for offset in offsets:
            seed = (request["seed"] + offset * 2654435761) % 4294967295
            try:
                text, _ = service.ask(dict(request, seed=seed))
                return text, seed
            except InvalidCompletion as exc:
                if offset == offsets[-1] or not retry_allowed():
                    raise
                logging.warning("Local video: %s. Retrying with a new prompt seed", exc)

    def finish(self, futures, store, live, cancelled, speculative=False):
        while futures:
            if cancelled():
                raise InterruptedError()
            for f in wait(futures, timeout=0.08, return_when=FIRST_COMPLETED).done:
                job, context = futures.pop(f)
                if cancelled() or not live(job):
                    continue
                try:
                    text, used_seed = f.result()
                    check(job)
                except Exception as exc:
                    if speculative and isinstance(exc, InvalidCompletion):
                        self.deferred_tokens.add(job["token"])
                        logging.warning("Local video: %s. Deferring this job until foreground", exc)
                        continue
                    if speculative:
                        # A failed speculative attempt must not poison a later foreground request.
                        raise
                    reason = str(exc) if isinstance(exc, InvalidCompletion) else type(exc).__name__
                    logging.warning("Local video: generation failed (%s)", reason)
                    store.write(
                        job,
                        "",
                        f"Local generation failed ({reason}). Verify the image, model and token budget, then requeue.",
                        context,
                    )
                else:
                    store.write(job, text, context=context, used_seed=used_seed)

    def current(self):
        running, _ = self.snapshot()
        if not running or not (r := extract(running[0])):
            raise RuntimeError("Local submission unresolved. Check profile, first frame and prompt inputs.")
        return r

    def refill(self, r):
        target = r["prefetch_depth"]
        low = target // 3
        store = Store(self.config(r)["cache"])
        budget = None
        made = 0
        deadline = time.monotonic() + 15
        while not self.stopping and not self.interrupt() and self.decoder_request != r["prompt_id"]:
            queue = self.pending(r, target)
            with self.lock:
                self.deferred_tokens.intersection_update(
                    [r["token"], *(job["token"] for job in queue)]
                )
                missing = [
                    job for job in queue
                    if job["token"] not in self.deferred_tokens and not store.read(job)
                ]
            if not missing:
                if len(queue) == target:
                    self.refilling = None
                    return
                # Folder queues arrive incrementally during the first sampling pass.
                if self.resident is None or time.monotonic() >= deadline:
                    return
                time.sleep(0.2)
                continue
            ready = queue.index(missing[0])
            if budget is None:
                if ready > low and (self.refilling != r["group"] or ready >= target - low):
                    logging.info("Local video: %d/%d prompts ready, skipping reload", ready, target)
                    return
                self.refilling = r["group"]
                budget = target if self.resident is not None and not ready else target - low
                logging.info("Local video: %d/%d ready, preparing up to %d", ready, target, budget)
            if self.process(missing[0], ahead=True, owner=r["prompt_id"]) is None:
                continue
            made += 1
            deadline = time.monotonic() + 3
            logging.info("Local video: cached future prompt %d/%d", made, budget)
            if made >= budget:
                self.refilling = None
                return

    def lookahead(self, r):
        try:
            # Wait outside the lock so the next job can read its cached prompt.
            if self.decode_events:
                self.wait_for_decoder(self.config(r)["gpu"])
            while not self.stopping and self.decoder_request != r["prompt_id"]:
                running, q = self.snapshot()
                if not running or running[0][1] != r["prompt_id"]:
                    return
                if q:
                    if r.get("prefetch_depth"):
                        return self.refill(r)
                    for job in self.pending(r)[:1]:
                        self.process(job, True)
                    return
                time.sleep(0.1)
        except InterruptedError:
            logging.info("Local video: prefetch yielded to decoder or cancellation")
        except Exception as exc:
            reason = str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__
            logging.warning("Local video: lookahead unavailable (%s)", reason)
