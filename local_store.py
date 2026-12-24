import hashlib
import json
import os
import tempfile
import time
import uuid
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def check(r):
    if hashlib.sha256(Path(r["image_path"]).read_bytes()).hexdigest() != r["digest"]:
        raise ValueError("Queued frame changed. Resubmit the job.")


class Store:
    def __init__(self, folder):
        self.root = Path(folder)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.root.stat().st_mode & 0o077:
            raise PermissionError("Set local cache permissions to 700")

    def path(self, token):
        return self.root / (uuid.UUID(token).hex + ".json")

    def read(self, r):
        p = self.path(r["token"])
        if not p.exists():
            return None
        row = json.loads(p.read_text())
        if row["version"] != 1 or row["identity"] != r["identity"] or row["token"] != r["token"]:
            raise ValueError("Resume identity mismatch")
        return row

    def write(self, r, response, error="", context="", used_seed=None):
        row = dict(
            version=1,
            token=r["token"],
            identity=r["identity"],
            seed=r["seed"],
            used_seed=r["seed"] if used_seed is None else used_seed,
            prompt_id=r.get("prompt_id"),
            created=time.time(),
            response=response,
            error=error,
            context=context,
            model=r.get("model"),
            projector=r.get("projector"),
            frame_sha=r["digest"],
        )
        with tempfile.NamedTemporaryFile(mode="w", dir=self.root, delete=False) as f:
            json.dump(row, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name, self.path(r["token"]))
        return row
