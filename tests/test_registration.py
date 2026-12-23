import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from support import ROOT, module


class Registration(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        server = Mock()
        self.register = server.add_on_prompt_handler
        mm = Mock()
        self.mapping = {"PreviewAny": SimpleNamespace(OUTPUT_NODE=True)}
        modules = {
            "nodes": SimpleNamespace(NODE_CLASS_MAPPINGS=self.mapping),
            "folder_paths": SimpleNamespace(get_folder_paths=lambda _: [self.root]),
            "comfy": SimpleNamespace(model_management=mm),
            "comfy.model_management": mm,
            "server": SimpleNamespace(PromptServer=SimpleNamespace(instance=server)),
            "torch": Mock(),
        }
        mocks = patch.dict(sys.modules, modules)
        mocks.start()
        self.addCleanup(mocks.stop)

    def test_overlay_before_or_after(self):
        sibling = self.root / "ComfyUI-Prompt-Prefetch"
        sibling.mkdir()
        (sibling / "local_node.py").touch()
        init = sibling / "__init__.py"
        init.write_text("from .local_node import LocalVideoPrompt")
        self.assertFalse(module("__init__").NODE_CLASS_MAPPINGS)
        init.write_text("")
        self.mapping["LocalVideoPrompt"] = object()
        self.assertFalse(module("__init__").NODE_CLASS_MAPPINGS)
        self.register.assert_not_called()

    def test_example_submission_and_aliases(self):
        profile = self.root / "settings.json"
        profile.write_text(
            json.dumps(
                {
                    k: dict(
                        mode="local_" + k,
                        cache=str(self.root / "cache"),
                        model_sha="weights",
                        projector_sha="vision",
                    )
                    for k in ("batch", "prefetch")
                }
            )
        )
        with patch.dict(os.environ, LOCAL_VIDEO_PROFILES=str(profile)), patch("atexit.register"):
            extension = module("__init__")
            self.assertIn("LocalVideoPrompt", extension.NODE_CLASS_MAPPINGS)
            self.register.assert_called_once()
            prepare = self.register.call_args.args[0]
            for name in ["batch", "prefetch", "desktop_2080", "desktop_4060_batch", "vast_16gb"]:
                graph = json.loads((ROOT / "examples/motion.api.json").read_text())
                graph["1"]["inputs"]["value"] = str(ROOT / "examples/0.png")
                inputs = graph["2"]["inputs"]
                inputs.update(profile=name, request_json="untrusted")
                prepare({"prompt": graph})
                result = json.loads(inputs["request_json"])
                self.assertEqual(
                    result["mode"],
                    "local_prefetch" if name in ("prefetch", "desktop_2080") else "local_batch",
                )
                self.assertTrue(result["system_message"])
                self.assertEqual(result["image_path"], str(ROOT / "examples/0.png"))
            graph = json.loads((ROOT / "examples/motion.api.json").read_text())
            graph["1"]["inputs"]["value"] = str(ROOT / "examples/0.png")
            inputs = graph["2"]["inputs"]
            inputs.update(profile="desktop_2080", mode="adaptive_prefetch", batch_size=12)
            prepare({"prompt": graph})
            request = json.loads(inputs["request_json"])
            self.assertEqual(request["prefetch_depth"], 12)
            self.assertEqual(request["mode"], "local_prefetch")
            self.assertEqual(inputs["mode"], "adaptive_prefetch")
            prepare.__globals__["protect"](str(self.root / "cache")).close()
