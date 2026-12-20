"""Register only one owner of the local prompt submission hook."""

import logging
from pathlib import Path

import folder_paths
import nodes


def legacy_overlay():
    if "LocalVideoPrompt" in nodes.NODE_CLASS_MAPPINGS:
        return True
    for root in folder_paths.get_folder_paths("custom_nodes"):
        sibling = Path(root) / "ComfyUI-Prompt-Prefetch"
        if (sibling / "local_node.py").is_file() and (sibling / "__init__.py").is_file():
            source = (sibling / "__init__.py").read_text()
            if "from .local_node import" in source and "LocalVideoPrompt" in source:
                return True
    return False


NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
if legacy_overlay():
    logging.warning("Local Video Prompt deferred to an existing installation. See migration notes.")
else:
    from .local_node import LocalLoaderGate, LocalVideoPrompt

    NODE_CLASS_MAPPINGS.update(LocalVideoPrompt=LocalVideoPrompt, LocalLoaderGate=LocalLoaderGate)
    NODE_DISPLAY_NAME_MAPPINGS.update(
        LocalVideoPrompt="Local Video Prompt", LocalLoaderGate="Local Loader Gate"
    )
