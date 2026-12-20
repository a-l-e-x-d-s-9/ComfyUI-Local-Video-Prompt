import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from support import ROOT

sys.path.insert(0, str(ROOT / "deploy"))
import install  # noqa: E402
import runtime  # noqa: E402


class Setup(unittest.TestCase):
    devices = [("2", "gpu-a"), ("7", "gpu-b")]

    def test_physical_selection(self):
        self.assertEqual(install.select(self.devices, "7", "gpu-a", "prefetch"), "gpu-b")
        self.assertEqual(install.select(self.devices[:1], None, None, "batch"), "gpu-a")
        for args in [
            (None, None, "batch"),
            ("7", "7", "prefetch"),
            ("2", None, "prefetch"),
            ("2", "7", "batch"),
        ]:
            with self.assertRaises(ValueError):
                install.select(self.devices, *args)

    def test_offline_and_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            entry = ["https://example.invalid/model", 1, "bad"]
            with self.assertRaises(FileNotFoundError):
                runtime.artifact(root, "model", entry, True)
            (root / "model").write_bytes(b"x")
            with self.assertRaises(ValueError):
                runtime.artifact(root, "model", entry, True)

    def test_failed_probe_preserves_profiles(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            state = root / "state"
            with patch.object(install, "ROOT", root / "node"), patch.object(
                install, "cards", return_value=self.devices
            ), patch.object(install, "prepare", return_value={"ready": True}), patch.object(
                sys, "argv", ["install", "--model", "4b", "--state", d + "/state", "--gpu", "2"]
            ):
                with patch.object(install, "probe", side_effect=RuntimeError), self.assertRaises(
                    RuntimeError
                ):
                    install.main()
                self.assertFalse((state / "profiles.json").exists())
                with patch.object(install, "probe"):
                    install.main()
                self.assertTrue(json.loads((state / "profiles.json").read_text())["batch"]["ready"])
