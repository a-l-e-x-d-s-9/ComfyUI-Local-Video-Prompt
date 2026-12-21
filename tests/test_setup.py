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

    def test_default_vision_pair(self):
        catalog = json.loads((ROOT / "deploy/catalog.json").read_text())
        manifest = json.loads((ROOT / "deploy/manifest.json").read_text())
        with patch.object(install, "cards", return_value=self.devices[:1]), patch.object(
            sys, "argv", ["install", "--plan"]
        ), patch("builtins.print") as output:
            install.main()
        model = output.call_args.args[1]
        self.assertEqual(model, "9b-ultra")
        self.assertEqual(catalog[model], [
            "Qwen3.5-9B-ultra-heretic.Q4_K_S.gguf",
            "Qwen3.5-9B-ultra-heretic.mmproj-Q8_0.gguf",
        ])
        for name in catalog[model]:
            url, size, checksum = manifest[name]
            self.assertTrue(url.endswith("/" + name))
            self.assertGreater(size, 0)
            self.assertEqual(len(checksum), 64)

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
