import signal
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from support import ROOT, module

svc = module("service")


class ProcessTest(unittest.TestCase):
    def test_owned_escalation(self):
        child = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);print(1,flush=True);time.sleep(10)",
            ],
            start_new_session=True,
            stdout=subprocess.PIPE,
        )
        with child, patch.object(svc, "free", return_value=9000):
            child.stdout.readline()
            s = svc.Service(dict(gpu="test", shutdown=0.1))
            s.proc = child
            s.before = 9000
            s.close()
            self.assertEqual(child.returncode, -signal.SIGKILL)

    def test_parent_death(self):
        code = """import sys,os,subprocess
p=subprocess.Popen([sys.executable,sys.argv[1],str(os.getpid()),'/bin/sleep','10'])
print(p.pid,flush=True)
sys.stdin.readline()
"""
        with subprocess.Popen(
            [sys.executable, "-c", code, str(ROOT / "supervise.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as p:
            pid = int(p.stdout.readline())
            stat = Path(f"/proc/{pid}/stat")
            for _ in range(100):
                if "(sleep)" in stat.read_text():
                    break
                time.sleep(0.02)
            self.assertIn("(sleep)", stat.read_text())
            p.kill()
            p.wait()
            for _ in range(100):
                try:
                    if stat.read_text().split()[2] == "Z":
                        return
                except FileNotFoundError:
                    return
                time.sleep(0.02)
            self.fail("orphan process")
