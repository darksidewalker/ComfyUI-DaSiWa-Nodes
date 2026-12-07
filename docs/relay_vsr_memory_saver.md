# DaSiWa RelayVSR Memory Saver

**Node ID:** `DaSiWa_RelayVSRMemorySaver` · **Category:** DaSiWa/video · **Since:** 0.5.73

A MODEL **pass-through** that makes ComfyUI's native RelayVSR run in small chunks, so the VRAM
stays flat and low-VRAM GPUs finish instead of spilling into system RAM.

**Credit:** the chunking constants and the benchmark behind them are by **lonecatone23** — the
*LC Relay VSR Upscale* node (`ComfyUI_LC_MaskMaker_nodes`) and the article *"R.I.P. SeedVR2 🪦
LC Relay VSR is 12x to 22x Faster"* (civitai.red/articles/38504).

## Why

ComfyUI 0.44 shipped native RelayVSR (`comfy/ldm/wan/model_vsr.py`) with two hard-coded module
constants that decide how much of the clip goes through the GPU at once:

| Constant | Core default | What the saver sets |
|---|---|---|
| `RELAY_WAN_CHUNK_TOKENS` | 32768 | **8192** |
| `RELAY_WAN_CACHE_KEYFRAMES` | 7 | **0** |

With the defaults a short clip goes through in **one pass**: at ×4 that pass is far bigger than
8 GB of VRAM. Drivers do not crash on VRAM exhaustion — they spill into system RAM and keep going
at a crawl. Community bench (lonecatone23; 5 s clip, 960×544, ×4):

- **8 GB laptop:** native nodes 23.5 minutes → with the chunking **118 seconds**.
- **32 GB card:** same speed, peak VRAM **21 GB → 14.4 GB**.
- **Output:** mean frame difference 0.2/255 vs the native graph — below the visible threshold.

## Wiring

Insert the node between the UNet loader and the KSampler of a native RelayVSR graph:

```
UNETLoader ──► DaSiWa RelayVSR Memory Saver ──► KSampler (1 step, cfg 1)
                                                    ▲
RelayVSRConditioning ───────────────────────────────┤
VSR Decode ◄───────────────────────────────────────┘
```

The `RelayVSRConditioning` node only reads model attributes (positive conditioning, latent
stride), so it can stay on the loader; the chunking affects the sampled forward, which is exactly
what the KSampler pulls through the saver. DEAS emits this wiring automatically for its RelayVSR
stage (default on; the switch in Post-Processing / TVE turns it off).

## Behaviour guarantees

- **Restore after every forward.** The saver wraps `RelayVSRWanModel.forward_orig`; each call
  sets the two constants, runs the original, and restores the previous values in a `finally`.
  A native RelayVSR graph later in the same session behaves exactly as before.
- **Idempotent.** Repeated installs (multiple savers in one graph, reloads) wrap once.
- **Graceful degradation.** On ComfyUI versions without `comfy.ldm.wan.model_vsr`, or if the
  constants are ever renamed, the node logs once and stays a pure pass-through — the workflow
  still runs, just without the chunking.
- **No model or graph changes.** Same weights, same sampler settings, same keyframe selection;
  only the chunk size and the cross-chunk keyframe cache differ.

## Tests

`tests/test_relay_vsr_memory_saver.py` (no ComfyUI install required): the forward sees the saver
constants and the module restores afterwards; restore happens even when the forward raises;
install is idempotent; a missing Core module degrades to a pass-through; the schema is a MODEL
pass-through. Live-backend acceptance (real RelayVSR checkpoint, VRAM peak and timing) is tracked
in the DEAS verification records.