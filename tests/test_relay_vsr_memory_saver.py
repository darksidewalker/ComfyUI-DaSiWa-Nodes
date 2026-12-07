"""Tests for the DaSiWa RelayVSR Memory Saver node (no ComfyUI install required).

The module is loaded by file path instead of ``from nodes import ...``: in a full-suite run
ComfyUI's own ``nodes.py`` can already occupy the ``nodes`` name in ``sys.modules``, which would
shadow the pack's namespace package. A package stub pointing at ``nodes/`` keeps the module's
relative ``helper_logging`` import working.
"""

import importlib.util
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_module():
    pkg = types.ModuleType("dasiwa_nodes_under_test")
    pkg.__path__ = [str(ROOT / "nodes")]
    sys.modules["dasiwa_nodes_under_test"] = pkg
    spec = importlib.util.spec_from_file_location(
        "dasiwa_nodes_under_test.relay_vsr_memory_saver",
        ROOT / "nodes" / "relay_vsr_memory_saver.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["dasiwa_nodes_under_test.relay_vsr_memory_saver"] = module
    spec.loader.exec_module(module)
    return module


rvs = _load_module()


def _stub_vsr(chunk=32768, keyframes=7, seen=None):
    """A stand-in for comfy.ldm.wan.model_vsr with a RelayVSRWanModel.forward_orig sentinel."""
    module = type(sys)("comfy.ldm.wan.model_vsr")
    module.RELAY_WAN_CHUNK_TOKENS = chunk
    module.RELAY_WAN_CACHE_KEYFRAMES = keyframes

    class RelayVSRWanModel:
        def forward_orig(self, *args, **kwargs):
            if seen is not None:
                seen.append((module.RELAY_WAN_CHUNK_TOKENS, module.RELAY_WAN_CACHE_KEYFRAMES))
            return "sentinel"

    module.RelayVSRWanModel = RelayVSRWanModel
    return module


def _install_stubs(vsr):
    comfy = type(sys)("comfy")
    ldm = type(sys)("comfy.ldm")
    wan = type(sys)("comfy.ldm.wan")
    comfy.ldm = ldm
    ldm.wan = wan
    wan.model_vsr = vsr
    sys.modules["comfy"] = comfy
    sys.modules["comfy.ldm"] = ldm
    sys.modules["comfy.ldm.wan"] = wan
    sys.modules["comfy.ldm.wan.model_vsr"] = vsr


def _clear_stubs():
    for name in ("comfy", "comfy.ldm", "comfy.ldm.wan", "comfy.ldm.wan.model_vsr"):
        sys.modules.pop(name, None)


class RelayVSRMemorySaverTest(unittest.TestCase):
    def setUp(self):
        rvs._warned = False
        self.addCleanup(_clear_stubs)

    def test_forward_runs_with_the_low_vram_chunking_and_restores_afterwards(self):
        seen = []
        vsr = _stub_vsr(seen=seen)
        _install_stubs(vsr)
        self.assertTrue(rvs.install_relay_memory_saver())
        model_cls = vsr.RelayVSRWanModel
        instance = model_cls()
        self.assertEqual(instance.forward_orig(object(), t=1, lq_pixels=None), "sentinel")
        # The forward saw the saver constants ...
        self.assertEqual(seen, [(rvs.CHUNK_TOKENS, rvs.CACHE_KEYFRAMES)])
        # ... and the module constants are back to their originals afterwards.
        self.assertEqual(vsr.RELAY_WAN_CHUNK_TOKENS, 32768)
        self.assertEqual(vsr.RELAY_WAN_CACHE_KEYFRAMES, 7)

    def test_restore_happens_even_when_the_forward_raises(self):
        vsr = _stub_vsr()
        _install_stubs(vsr)

        class RelayVSRWanModel:
            def forward_orig(self, *args, **kwargs):
                raise RuntimeError("oom")

        vsr.RelayVSRWanModel = RelayVSRWanModel
        self.assertTrue(rvs.install_relay_memory_saver())
        with self.assertRaises(RuntimeError):
            vsr.RelayVSRWanModel().forward_orig(object())
        self.assertEqual(vsr.RELAY_WAN_CHUNK_TOKENS, 32768)
        self.assertEqual(vsr.RELAY_WAN_CACHE_KEYFRAMES, 7)

    def test_install_is_idempotent(self):
        vsr = _stub_vsr()
        _install_stubs(vsr)
        self.assertTrue(rvs.install_relay_memory_saver())
        wrapped = vsr.RelayVSRWanModel.forward_orig
        self.assertFalse(rvs.install_relay_memory_saver())
        self.assertIs(vsr.RelayVSRWanModel.forward_orig, wrapped)

    def test_missing_core_module_degrades_to_a_pass_through(self):
        _clear_stubs()  # no comfy.ldm.wan.model_vsr at all (ComfyUI without RelayVSR)
        with self.assertRaises(ModuleNotFoundError):
            rvs.install_relay_memory_saver()
        node = rvs.DaSiWa_RelayVSRMemorySaver()
        self.assertEqual(node.pass_model("the-model"), ("the-model",))
        self.assertTrue(rvs._warned)

    def test_node_schema_is_a_model_pass_through(self):
        node = rvs.DaSiWa_RelayVSRMemorySaver()
        self.assertEqual(node.INPUT_TYPES()["required"]["model"][0], "MODEL")
        self.assertEqual(node.RETURN_TYPES, ("MODEL",))
        self.assertEqual(node.FUNCTION, "pass_model")
        self.assertEqual(node.CATEGORY, "DaSiWa/video")


if __name__ == "__main__":
    unittest.main()