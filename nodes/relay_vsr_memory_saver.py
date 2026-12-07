"""DaSiWa RelayVSR Memory Saver.

Credit: the chunking constants (8192 tokens, no cross-chunk keyframe cache) and the benchmark
behind them are by **lonecatone23** — the *LC Relay VSR Upscale* node (`ComfyUI_LC_MaskMaker_nodes`)
and the article *"R.I.P. SeedVR2 \ud83e\udee6 LC Relay VSR is 12x to 22x Faster"*
(civitai.red/articles/38504), which measured them against the native nodes and SeedVR2.

ComfyUI 0.44 shipped native RelayVSR support (``comfy/ldm/wan/model_vsr.py``) with two module
constants that decide how much of the clip goes through the GPU at once::

    RELAY_WAN_CHUNK_TOKENS = 32768
    RELAY_WAN_CACHE_KEYFRAMES = 7

With those defaults a short clip goes through in ONE pass: at x4 that pass is far bigger than 8 GB
of VRAM. Windows (and most drivers) do not crash when VRAM runs out — they spill into system RAM
and keep going at a crawl. Measured by lonecatone23's bench on an 8 GB laptop with a 5 s clip at x4:
the native nodes took 23.5 minutes while the same model with the chunking below finished in 118 s;
on a 32 GB card the peak dropped from 21 GB to 14.4 GB at the same speed. The output differs from
the native one by an average of 0.2 out of 255 per frame — below the visible threshold.

This node is a MODEL pass-through: wiring it between the UNet loader and the KSampler of a native
RelayVSR graph makes the keyframe model run with the low-VRAM chunking (``RELAY_WAN_CHUNK_TOKENS =
8192``, ``RELAY_WAN_CACHE_KEYFRAMES = 0``) for its forward passes only. The previous values are
restored after every forward, so a native RelayVSR graph later in the same session behaves exactly
as before. On ComfyUI versions without ``comfy.ldm.wan.model_vsr`` (or a future rename of the
constants) the node degrades to a pure pass-through and logs once.
"""

from .helper_logging import log_dasiwa

# The chunking lonecatone23's bench proved (LC Relay VSR Upscale, civitai.red/articles/38504):
# a quarter of the Core chunk size and no cross-chunk keyframe cache.
CHUNK_TOKENS = 8192
CACHE_KEYFRAMES = 0

_MARKER = "_dasiwa_relay_memory_saver"
_warned = False


def install_relay_memory_saver() -> bool:
    """Wrap ``RelayVSRWanModel.forward_orig`` so every RelayVSR forward runs with the low-VRAM
    chunking and restores the module constants afterwards. Idempotent; returns False when the
    Core module or the class is absent (older ComfyUI), which leaves the node a pass-through."""
    import comfy.ldm.wan.model_vsr as vsr

    model_cls = getattr(vsr, "RelayVSRWanModel", None)
    original = getattr(model_cls, "forward_orig", None) if model_cls is not None else None
    if original is None or getattr(original, _MARKER, False):
        return False

    def forward_orig(self, *args, **kwargs):
        saved = (vsr.RELAY_WAN_CHUNK_TOKENS, vsr.RELAY_WAN_CACHE_KEYFRAMES)
        vsr.RELAY_WAN_CHUNK_TOKENS = CHUNK_TOKENS
        vsr.RELAY_WAN_CACHE_KEYFRAMES = CACHE_KEYFRAMES
        try:
            return original(self, *args, **kwargs)
        finally:
            vsr.RELAY_WAN_CHUNK_TOKENS, vsr.RELAY_WAN_CACHE_KEYFRAMES = saved

    setattr(forward_orig, _MARKER, True)
    model_cls.forward_orig = forward_orig
    log_dasiwa("RelayVSR Memory Saver", f"installed: chunk tokens {CHUNK_TOKENS}, keyframe cache {CACHE_KEYFRAMES}")
    return True


class DaSiWa_RelayVSRMemorySaver:
    DESCRIPTION = (
        "DaSiWa RelayVSR Memory Saver: passes the model through while making RelayVSR run its "
        "keyframe model in small chunks, so the VRAM stays flat on low-VRAM GPUs."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (
                    "MODEL",
                    {"description": "The RelayVSR diffusion model (UNETLoader output)."},
                ),
            }
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "pass_model"
    CATEGORY = "DaSiWa/video"

    def pass_model(self, model):
        global _warned
        try:
            install_relay_memory_saver()
        except Exception as error:  # older ComfyUI without the RelayVSR module: stay a pass-through
            if not _warned:
                _warned = True
                log_dasiwa(
                    "RelayVSR Memory Saver",
                    f"Core RelayVSR not found ({error}); passing the model through unchanged",
                )
        return (model,)