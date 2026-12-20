import ctypes
import os
import signal
import sys

# Arm after exec of this tiny shim so a thread ending cannot orphan the server.
if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != int(sys.argv[1]):
    sys.exit(1)
os.execv(sys.argv[2], sys.argv[2:])
