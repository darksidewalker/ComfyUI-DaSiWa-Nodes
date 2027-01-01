"""DaSiWa H3 Keystone Attention.

Ported from Geiru Keystone Attention (roycho87/geiru_context_suite, GPL-3.0).
Metadata keys renamed to dasiwa_* (written by DaSiWaH3AnchorProtection).

Geiru Keystone Attention.

Every token's attention is one pie that adds up to 100%: prompt, reference pictures, audio, the new frames,
the carried context (held frames from the last clip) and the keystone (clip 1's clean frame, grafted by
DaSiWaH3AnchorProtection). This node leaves every slice exactly the size H3 would make it, except one: the slice
shared by the keystone and the carried context. Inside that slice only, `balance` moves attention from the
carried context to the keystone (balance > 1) or back (balance < 1). Prompt, references, audio and the new
frames keep exactly what they would normally get.

How it works (per attention call, per token, per head, exact):
- One normal attention pass, with two extra value channels that read out the keystone's share (pK) and the
  context's share (pC) of each token's attention.
- Two small passes over only the keystone keys and only the context keys give what each part contributes.
- Inside the shared slice S = pK + pC, the keystone gets S * b*pK / (b*pK + pC) instead of pK; the context
  gets the rest of S. The output is corrected by that shift. Everything outside S is untouched.

Needs DaSiWaH3AnchorProtection in front (its av_latent goes into `latent`). Follows the
degradation_protection switch: off = pass through, like Keystone / Context Noise.

Which tokens count as the carried context:
- With DaSiWaH3AnchorProtection: only the frames it held from another clip (it writes which ones into the latent).
- Without them (another context node): only frames that are locked from edge to edge.
Either way a token also has to be less than half noised to count, so Context Noise works as before. Anything else
that's locked - a pinned guide strip on the frames being drawn (side-by-side), a locked background, a frame pinned
mid-clip - is left out of the balance and keeps its normal attention. A normal chain gets the same context as
before. Idea from TSC.
"""

import logging
import math
import re
import types
import weakref

import torch
import torch.nn.functional as F

import comfy.ldm.modules.attention as comfy_attention
import comfy.model_management
import comfy.patcher_extension
import comfy.quant_ops
import comfy.utils

WHO = "DaSiWa H3 Keystone Attention"

# Which ways of doing the balanced attention work on this machine: None = not tried yet, True / False once known.
_WORKS = {"sage": None, "own": None, "torch": None, "mask": None, "flash": None}
_HAS_FLASH = {}


def _skips_attention(fn):
    """True for a whole-block replacement that does its own attention and never calls the block's attention forward
    (MAINodes' H3 Streamed Blocks), so an attention patch on that block would be skipped."""
    f = getattr(fn, "__func__", fn)
    mod = str(getattr(f, "__module__", "") or "") + " " + str(getattr(getattr(f, "__code__", None), "co_filename", "") or "")
    return "vram_lab" in mod

def _stream_cfg(fn):
    """The settings of a MAINodes H3 Streamed Blocks replacement (read from its closure), or None."""
    f = getattr(fn, "__func__", fn)
    for cell in getattr(f, "__closure__", None) or ():
        try:
            c = cell.cell_contents
        except ValueError:
            continue
        if isinstance(c, dict) and "q_chunk" in c and "kv_block" in c:
            return c
    return None


def _stream_takes_override(cfg):
    """True when the streamed block does its attention through ComfyUI's attention function (its exact bf16 mode),
    where an attention override is honoured. Its approximate K/V stores and kv_block use their own kernels."""
    return cfg is not None and not cfg.get("kv_block") and not any(
        cfg.get(k) for k in ("kv_int8", "kv_sage", "kv_fp4", "kv_mix"))


def _torch_lse(q, k, v, scale):
    """PyTorch's memory-efficient attention kernel, which also returns each row's log-sum-exp. q, k, v: [B, H, T, D]."""
    o, lse = torch.ops.aten._scaled_dot_product_efficient_attention(q, k, v, None, True, 0.0, False, scale=scale)[:2]
    return o, lse.float()[..., :q.shape[2]]


def _flash_lse(q, k, v, scale):
    """PyTorch's flash attention kernel, which also returns each row's log-sum-exp. It's what ComfyUI's PyTorch
    attention runs on for fp16 / bf16 where PyTorch is built with it (Linux; the Windows builds are not), so the
    balanced attention takes one full pass there instead of two. From claudia (TSC). q, k, v: [B, H, T, D]."""
    r = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, False, False, scale=scale)
    return r[0], r[1].float()[..., :q.shape[2]]


def _has_flash(q):
    """Whether PyTorch's flash kernel runs for this device and dtype (checked once, quietly, with a tiny call)."""
    ck = (str(q.device), str(q.dtype))
    if ck not in _HAS_FLASH:
        try:
            t = torch.zeros(1, 1, 8, 8, device=q.device, dtype=q.dtype)
            _flash_lse(t, t, t, 8 ** -0.5)
            _HAS_FLASH[ck] = True
        except Exception:
            _HAS_FLASH[ck] = False
    return _HAS_FLASH[ck]


def _sage_lse(q, k, v, scale):
    """Sage attention that also returns each row's log-sum-exp (natural log, of the scaled scores)."""
    from sageattention import sageattn
    # Sage reads q, k, v with 32-bit offsets: on long clips a strided view of the fused qkv buffer goes past 2^31
    # and Sage reads garbage (NaN / attention shares over 100%). A contiguous copy keeps every offset in range.
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    o, lse = sageattn(q, k, v, tensor_layout="HND", is_causal=False, sm_scale=scale, return_lse=True)
    return o, lse.float().reshape(q.shape[0], q.shape[1], -1)[..., :q.shape[2]]


def _sage_plain(q, k, v):
    """Plain Sage attention, for cards where Sage can't return the log-sum-exp. q, k, v and the output: [B, H, T, D]."""
    from sageattention import sageattn
    # Sage reads q, k, v with 32-bit offsets: on long clips a strided view of the fused qkv buffer goes past 2^31
    # and Sage reads garbage (NaN / attention shares over 100%). A contiguous copy keeps every offset in range.
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    return sageattn(q, k, v, tensor_layout="HND", is_causal=False)


def _under_sparse(override):
    """ComfyUI's Model Sparse Attention puts its own attention override on the hook. Returns (it is that one,
    the override that was there before it or None)."""
    if not getattr(override, "__module__", "").endswith("nodes_sparse_attention"):
        return False, None
    try:
        under = override.__closure__[override.__code__.co_freevars.index("previous")].cell_contents
    except Exception:
        under = None
    return True, under


def _flat(out, into=None):
    """[B, H, T, d] -> [B, T, H*d]. With `into` (the block's output for these heads, [T, H*d]) it is written there
    in slices of tokens instead, so no second full-size copy is made (from TSC)."""
    B, H, T, d = out.shape
    if into is None:
        return out.transpose(1, 2).reshape(B, T, H * d)
    for t0 in range(0, T, BLEND_SLICE):
        into[t0:t0 + BLEND_SLICE] = out[0, :, t0:t0 + BLEND_SLICE].transpose(0, 1).reshape(-1, H * d)
    return None


def _is_oom(exc):
    return isinstance(exc, getattr(comfy.model_management, "OOM_EXCEPTION", ())) or "out of memory" in str(exc).lower()


def _by_head_groups(run, put, sizes, heads=None, where="head_chunks"):
    """Do the attention one head group at a time (heads are independent, so the result is the same), in the groups
    the user's head_chunks gives. If a group doesn't fit on the card, the out-of-memory error is passed on as it is
    (nothing is caught and carried on with: that aborted ComfyUI on PyTorch's cudaMallocAsync allocator, seen by TSC),
    with one line in the console saying which setting to raise."""
    heads = heads or sum(sizes)
    chunks = len(sizes)
    hs = 0
    for size in sizes:
        a, b = hs, hs + size
        try:
            o = run(a, b)
        except Exception as exc:
            if _is_oom(exc):
                if size <= 1:
                    logging.warning("[%s] out of memory in this node's attention, already at one head at a time: "
                                    "this clip doesn't fit on the card with these settings", WHO)
                else:
                    logging.warning("[%s] out of memory in this node's attention with %s at %d (%d heads at a "
                                    "time). Raise %s (try %d) so it's done in smaller pieces and needs less "
                                    "memory", WHO, where, chunks, size, where, min(heads, chunks * 2))
            raise
        put(a, b, o)
        del o
        hs = b


def _try(name, what, fn):
    """Run one way of doing the balanced attention. The first time it fails it's switched off (and the next way is
    used); once it has worked, a later error is a real one and is raised."""
    if _WORKS[name] is False:
        return None
    try:
        r = fn()
    except Exception as exc:
        if _WORKS[name] or _is_oom(exc):    # running out of memory says nothing about whether this way works
            raise
        _WORKS[name] = False
        logging.warning("[%s] %s doesn't work here (%s), using the next way (slower) until ComfyUI restarts",
                        WHO, what, exc)
        return None
    if _WORKS[name] is None:
        _WORKS[name] = True
        logging.info("[%s] balanced attention: %s", WHO, what)
    return r


KEY = "dasiwa_keystone_balance"
BLEND_SLICE = 8192      # tokens per slice in the last step of the balance (keeps its temporaries small)

# The blocks found to carry brightness on H3 (block search, Nov 2026): balance on these 13 holds a chain's brightness.
LIGHTING_BLOCKS = "31-33, 36-44, 47"
BLOCK_MODES = ["lighting blocks", "custom blocks"]
TAKE_FROM = ["context slice", "whole pie"]


def parse_blocks(text):
    """'31-33, 36-44, 47' or '31,32,33' or '31 - 33 ,47' -> sorted list of block numbers. Spaces don't matter."""
    text = re.sub(r"\s*-\s*", "-", str(text or ""))
    out = set()
    for part in re.split(r"[,;\s]+", text):
        if not part:
            continue
        m = re.fullmatch(r"(\d+)-(\d+)", part)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            out.update(range(min(a, b), max(a, b) + 1))
        elif part.isdigit():
            out.add(int(part))
        else:
            raise ValueError(f"[{WHO}] can't read '{part}' in blocks. Use numbers and ranges, like 31-33, 36-44, 47")
    return sorted(out)


def _ranges(blocks):
    out, i = [], 0
    while i < len(blocks):
        j = i
        while j + 1 < len(blocks) and blocks[j + 1] == blocks[j] + 1:
            j += 1
        out.append(str(blocks[i]) if i == j else f"{blocks[i]}-{blocks[j]}")
        i = j + 1
    return ", ".join(out)


def _held_video_latents(denoise_mask, latent_t):
    """bool [latent_t, H, W] (latent grid) - True where the video latent is held, or None."""
    if denoise_mask is None:
        return None
    m = denoise_mask[0, 0].to(torch.float32)
    if m.dim() != 3:
        return None
    if m.shape[0] == latent_t - 1:            # a back latent tacked on by the keystone back placement: held
        m = torch.cat([m, torch.zeros_like(m[:1])], dim=0)
    if m.shape[0] != latent_t:
        return None
    return m < 0.5


CAPSTONE_STEP = 4       # Geiru Keystone's back_late_lock default: steps without the capstone


def _step(args):
    """Index of the sampling step this model call belongs to."""
    sigmas = (args["c"].get("transformer_options") or {}).get("sample_sigmas")
    if sigmas is None:
        return 0
    return int(torch.argmin((sigmas.float().cpu() - float(args["timestep"].flatten()[0])).abs()))


def _late_keystone_wrapper(lat, until, prev):
    """model_function_wrapper: for the first `until` steps the model sees `lat` (the chain's own latent 0) in the
    keystone's place, so the shot takes its motion from the real context first. From Geiru Keystone's late lock."""
    def wrapper(apply_model, args):
        x, t, c = args["input"], args["timestep"], args["c"]
        shapes = c.get("latent_shapes")
        win = (c.get("transformer_options") or {}).get("context_window")
        if (_step(args) < until and shapes is not None and len(shapes) > 1
                and not (win is not None and win.index_list[0] != 0)):
            parts = list(comfy.utils.unpack_latents(x, shapes))
            v = parts[0].clone()
            v[:, :, 0:1] = lat.to(device=v.device, dtype=v.dtype)
            x = comfy.utils.pack_latents([v] + parts[1:])[0]
        if prev is None:
            return apply_model(x, t, **c)
        return prev(apply_model, {"input": x, "timestep": t, "c": c, "cond_or_uncond": args.get("cond_or_uncond")})
    return wrapper


def _capstone_wrapper(lat, prev):
    """model_function_wrapper: from CAPSTONE_STEP on, add `lat` (one locked video latent) behind the video for each
    model call and cut it off the output again, so the sampler never sees it. From Geiru Keystone."""
    def wrapper(apply_model, args):
        x, t, c = args["input"], args["timestep"], args["c"]

        def run(xx, cc):
            if prev is None:
                return apply_model(xx, t, **cc)
            return prev(apply_model, {"input": xx, "timestep": t, "c": cc, "cond_or_uncond": args.get("cond_or_uncond")})

        to = c.get("transformer_options") or {}
        shapes = c.get("latent_shapes")
        win = to.get("context_window")
        if (_step(args) < CAPSTONE_STEP or shapes is None or len(shapes) < 2
                or (win is not None and win.index_list[-1] != win.total_frames - 1)):
            return run(x, c)
        parts = comfy.utils.unpack_latents(x, shapes)
        v = parts[0]
        n = v.shape[2]
        d = lat.to(device=v.device, dtype=v.dtype).expand(v.shape[0], -1, -1, -1, -1)
        x2, shapes2 = comfy.utils.pack_latents([torch.cat([v, d], dim=2)] + list(parts[1:]))
        dm = c.get("denoise_mask")
        if dm is None:
            dm = torch.ones((v.shape[0], 1, n) + tuple(v.shape[3:]), device=v.device, dtype=torch.float32)
        c2 = {**c, "latent_shapes": shapes2, "denoise_mask": torch.cat([dm, torch.zeros_like(dm[:, :, :1])], dim=2)}
        out = comfy.utils.unpack_latents(run(x2, c2), shapes2)
        return comfy.utils.pack_latents([out[0][:, :, :n]] + list(out[1:]))[0]
    return wrapper


class DaSiWaH3KeystoneAttention:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "The model, after your other model patches (right before the guider)."}),
            "latent": ("LATENT", {"tooltip": "DaSiWaH3AnchorProtection's av_latent output. Tells this node which latents are "
                                             "the keystone (and capstone) and whether degradation protection is on. "
                                             "Only read: the latent still goes from Keystone to the sampler as before."}),
            "balance": ("FLOAT", {"default": 10.0, "min": 0.0, "max": 100000.0, "step": 0.01, "round": 0.01,
                "tooltip": "A weight on the keystone. 20 = each keystone token counts 20 times as much as it "
                           "normally would when attention is shared out. 1 = off.\n"
                           "context slice: shares out only between the keystone and the carried frames, so 20 ends up as "
                           "about 4x the keystone's normal attention (tops out around 6x).\n"
                           "whole pie: shares out with everything, so 20 ends up as about 8x (no limit).\n"
                           "Measured on the lighting blocks; varies by scene. The console shows the exact amount for "
                           "your shot when sampling starts."}),
            "block_mode": (BLOCK_MODES, {"default": "lighting blocks",
                "tooltip": "lighting blocks = the 13 blocks found to carry brightness (31-33, 36-44, 47). "
                           "custom blocks = type your own below."}),
            "blocks": ("STRING", {"default": LIGHTING_BLOCKS, "multiline": False,
                "tooltip": "Which transformer blocks (0-49) to apply it in, for custom blocks. Ranges and single "
                           "numbers, commas between: 31-33, 36-44, 47  or  31,32,33. Spaces don't matter."}),
            "head_chunks": ("INT", {"default": 0, "min": 0, "max": 64,
                "tooltip": "How many pieces this node's attention is done in. More pieces = less memory, a little "
                           "slower. Same result either way.\n"
                           "Only applies to the blocks chosen above (the keystone attention blocks). Every other block "
                           "keeps its normal settings.\n"
                           "0 = auto: follows Kijai's Low VRAM head_chunks if it's set, otherwise 4.\n"
                           "Out of memory in this node? Raise it (try 8, then 14)."}),
            "enabled": ("BOOLEAN", {"default": True}),
            "take_from": (TAKE_FROM, {"default": "context slice",
                "tooltip": "Who gives up attention so the keystone can pull harder.\n"
                           "context slice (default, recommended): only the carried frames give it up; the prompt, "
                           "references, audio and new frames keep their exact share. Holds the keystone's look best, "
                           "at the cost of a slight sampling slowdown (about 5-10%).\n"
                           "whole pie: everything gives up a little. Close to no speed cost on any attention, but holds "
                           "the keystone's look less well."}),
        }, "optional": {
            "keystone_late": ("INT", {"default": 0, "min": 0, "max": 200,
                "tooltip": "Steps before the keystone comes in. Until then the model sees the chain's own frame there, so "
                           "the clip takes its pose and framing from the previous clip first. 0 = from the first step."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "DaSiWa/MiniMax H3"
    DESCRIPTION = ("Moves attention between the keystone and the carried context only, keeping every other part of "
                   "H3's attention exactly the same. Plug DaSiWaH3AnchorProtection's av_latent into latent. Follows the "
                   "degradation_protection switch in the continuity context. Works with any attention setup (plain, Kijai's low "
                   "VRAM or Sage patches): on its own blocks it does the balanced attention itself, only where the balance "
                   "applies, and leaves everything else to whatever attention is set.")

    def patch(self, model, latent, balance, block_mode, blocks, enabled, take_from="context slice", head_chunks=0,
              keystone_late=0, **_old_settings):
        # **_old_settings: start_step / end_step from older workflows are ignored
        whole = str(take_from).strip().lower().startswith("whole")
        if not enabled:
            return (model,)
        if isinstance(latent, dict) and latent.get("dasiwa_protection", True) is False:
            print(f"[{WHO}] degradation protection off - passing through")
            return (model,)
        slots = sorted(set(int(s) for s in (latent.get("dasiwa_keystone_slots") or []))) if isinstance(latent, dict) else []
        has_back = isinstance(latent, dict) and latent.get("dasiwa_keystone_back") is not None
        # the frames Geiru Context / Anchoring held from another clip (latent indices), if they say so
        held_note = None
        if isinstance(latent, dict):
            if latent.get("dasiwa_held_tokens"):
                held_note = [int(i) for i in latent["dasiwa_held_tokens"]]
            elif isinstance(latent.get("dasiwa_held_map"), dict) and int(latent["dasiwa_held_map"].get("n", 0) or 0) > 0:
                hm = latent["dasiwa_held_map"]
                held_note = list(range(int(hm.get("dst", 0)), int(hm.get("dst", 0)) + int(hm["n"])))
        if not slots and not has_back:
            print(f"[{WHO}] no keystone on this shot (first shot, Keystone off or not in front) - passing through")
            return (model,)

        m = model.clone()
        fmt = getattr(getattr(m, "model", None), "latent_format", None)
        scaled = fmt.process_in if fmt is not None else (lambda lat: lat)   # the sampler works on the model's own scale
        if keystone_late > 0 and slots and latent.get("dasiwa_chain_latent0") is not None:
            m.set_model_unet_function_wrapper(_late_keystone_wrapper(
                scaled(latent["dasiwa_chain_latent0"].float()), int(keystone_late),
                m.model_options.get("model_function_wrapper")))
        if has_back:
            m.set_model_unet_function_wrapper(_capstone_wrapper(
                scaled(latent["dasiwa_keystone_back"].float()), m.model_options.get("model_function_wrapper")))
        if abs(balance - 1.0) < 1e-6:
            return (m,)
        chosen = parse_blocks(LIGHTING_BLOCKS if block_mode == "lighting blocks" else blocks)
        if not chosen:
            print(f"[{WHO}] no blocks given - no balance")
            return (m,)
        block_set = frozenset(chosen)
        print(f"[{WHO}] balance x{float(balance):g} on {len(chosen)} blocks ({block_mode}): {_ranges(chosen)}"
              f"{', taken from the whole pie' if whole else ''}")

        b = float(balance)
        stats = {"logged": False}
        m_ref = weakref.ref(m)

        # ComfyUI's Model Sparse Attention swaps a block's whole attention for its sparse one, which would skip this
        # node. On model calls where the balance applies, this node's blocks run with their normal attention instead;
        # every other block stays sparse.
        def keep_dense(topts):
            replace = topts.get("patches_replace")
            dit = replace.get("dit") if isinstance(replace, dict) else None
            if not dit:
                return
            new = None
            for i in chosen:
                fn = dit.get(("double_block", i))
                if fn is None or getattr(fn, "_dasiwa_keeps_dense", False):
                    continue

                def run(args, extra, _fn=fn, _i=i):
                    original = extra["original_block"]
                    if _skips_attention(_fn):
                        # a whole-block replacement that does its own attention (MAINodes' H3 Streamed Blocks)
                        topts = args.get("transformer_options") or {}
                        st = topts.get(KEY)
                        if not (st and st.get("on", True) and st.get("key") is not None):
                            return _fn(args, extra)
                        idx = indices(topts, args["img"].shape[0], args["img"].device)
                        if idx is None:
                            return _fn(args, extra)
                        if _stream_takes_override(_stream_cfg(_fn)):
                            # the streamed block stays as it is (chunked, low memory); each chunk's attention
                            # comes here through ComfyUI's attention override and gets the balance
                            if not stats.get("stream_note"):
                                stats["stream_note"] = True
                                logging.info("[%s] H3 Streamed Blocks is on: this node's blocks (%s) stay streamed, "
                                             "with the balance applied to each chunk's attention", WHO, _ranges(chosen))
                            ki, ci = idx
                            before = topts.get("optimized_attention_override")
                            if before is not None:
                                sparse, under = _under_sparse(before)
                                if sparse:
                                    before = under

                            def override(func, q, k, v, heads, mask=None, _before=before, **kw):
                                def plain(qg, kg, vg, hh, mk):
                                    if _before is not None:
                                        return _before(func, qg, kg, vg, hh, mask=mk, **kw)
                                    return func(qg, kg, vg, hh, mask=mk, **kw)
                                if mask is not None or not kw.get("skip_reshape") or q.dim() != 4:
                                    return plain(q, k, v, heads, mask)

                                def own(qg, kg, vg, mask=None):
                                    hh = qg.shape[1]
                                    o = plain(qg, kg, vg, hh, mask)
                                    return o.reshape(qg.shape[0], qg.shape[2], hh, -1).transpose(1, 2)
                                name = getattr(func, "__name__", "")
                                if _before is not None:
                                    route = "own"
                                elif name == "attention_sage":
                                    route = "sage"
                                elif name == "attention_pytorch":
                                    # no flash (Windows): PyTorch's efficient kernel in one pass. A little slower
                                    # than two passes of the model's own attention, but it needs no extra
                                    # value-sized tensor per chunk, and streamed blocks are there to save memory
                                    route = "flash" if _has_flash(q) else "torch"
                                else:
                                    route = "own"
                                return balanced(q, k, v, ki, ci, _i, route, own)

                            return _fn({**args, "transformer_options": {**topts, "optimized_attention_override": override}},
                                       extra)
                        # its approximate modes use their own attention kernels: on calls where the balance
                        # applies, this block runs H3's normal block so this node's attention is used (more
                        # memory on those blocks); every other call stays on the replacement
                        if not stats.get("stream_note"):
                            stats["stream_note"] = True
                            logging.info("[%s] H3 Streamed Blocks is on: on keystone calls this node's blocks "
                                         "(%s) run H3's normal block so the balance applies (more memory on "
                                         "those blocks); every other block stays streamed", WHO, _ranges(chosen))
                        # run the block itself (not ComfyUI's original_block, which also passes attention=,
                        # a keyword some block patches, e.g. Kijai's Low VRAM block, don't take)
                        # look the model up through a weak reference: holding `m` here made a loop
                        # (m -> its wrapper -> this code -> m) that ComfyUI reports as a memory leak
                        mm = m_ref()
                        if mm is None:
                            return _fn(args, extra)
                        blk = mm.get_model_object("diffusion_model").blocks[_i]
                        return {"img": blk(args["img"], args["t_emb"], args["mod_segments"], args["rope_freqs"],
                                           transformer_options=topts)}

                    def plain(a):
                        st = (a.get("transformer_options") or {}).get(KEY)
                        if a.get("attention") is not None and st and st.get("on", True) and st.get("key") is not None:
                            a = {k: v for k, v in a.items() if k != "attention"}
                            if not stats.get("sparse_note"):
                                stats["sparse_note"] = True
                                logging.info("[%s] sparse attention is on: this node's blocks (%s) stay on normal "
                                             "attention so the balance applies; the other blocks stay sparse",
                                             WHO, _ranges(chosen))
                        return original(a)
                    return _fn(args, {**extra, "original_block": plain})
                run._dasiwa_keeps_dense = True
                if new is None:
                    new = dict(dit)
                new[("double_block", i)] = run
            if new is not None:
                topts["patches_replace"] = {**replace, "dit": new}

        # 1) wrapper: per model call, find the keystone rows and the context rows (video rows only)
        def wrapper(executor, x, timestep, context, transformer_options={}, *args, **kwargs):
            state = {"key": None, "ctx": None, "cache": {}, "on": True}
            try:
                v = x[0] if isinstance(x, (list, tuple)) else x
                lt, lh, lw = v.shape[2], v.shape[3] + (v.shape[3] % 2), v.shape[4] + (v.shape[4] % 2)
                held = _held_video_latents(kwargs.get("denoise_mask"), lt)
                if held is not None:
                    held = F.pad(held.float(), (0, lw - held.shape[-1], 0, lh - held.shape[-2]), mode="replicate") > 0.5
                    held = held.reshape(lt, lh // 2, 2, lw // 2, 2).all(dim=4).all(dim=2)   # [lt, rows_h, rows_w]
                    anchor = torch.zeros(lt, dtype=torch.bool)
                    for s in slots:
                        if 0 <= s < lt:
                            anchor[s] = True
                    if has_back and held.shape[0] >= 1:
                        anchor[-1] = True
                    anchor &= held.reshape(lt, -1).all(dim=1).cpu()   # only fully held latents count as anchors
                    rows = held.reshape(lt, -1).cpu()
                    key = (anchor[:, None] & rows).reshape(-1)
                    # carried context: only the held frames (the protection node's list, else frames locked edge to edge)
                    if held_note is not None:
                        ctx_lat = torch.zeros(lt, dtype=torch.bool)
                        for t in held_note:
                            if 0 <= t < lt:
                                ctx_lat[t] = True
                    else:
                        ctx_lat = rows.all(dim=1)
                    ctx_lat &= ~anchor
                    ctx_rows = ctx_lat[:, None] & rows
                    if not stats.get("ctx_logged"):
                        stats["ctx_logged"] = True
                        n_all = int((~anchor[:, None] & rows).sum())
                        n_ctx = int(ctx_rows.sum())
                        which = [int(i) for i in torch.nonzero(ctx_rows.any(dim=1)).flatten()]
                        src = "the held frames" if held_note is not None else "frames locked edge to edge"
                        msg = f"[{WHO}] carried context = {src}: latents {_ranges(which) if which else 'none'}"
                        if n_all > n_ctx:
                            msg += (f"; {n_all - n_ctx} other locked tokens ({(n_all - n_ctx) * 100.0 / max(1, n_all):.0f}%"
                                    f" of the locked ones) left out of the balance")
                        print(msg)
                    ctx = ctx_rows.reshape(-1)
                    if bool(key.any()) and bool(ctx.any()):
                        state["key"], state["ctx"] = key, ctx
            except Exception as exc:
                logging.warning("[%s] could not read the noise mask: %s", WHO, exc)
            transformer_options[KEY] = state
            if state["key"] is not None:
                try:
                    keep_dense(transformer_options)
                except Exception as exc:
                    logging.warning("[%s] could not keep its blocks off sparse attention: %s", WHO, exc)
            return executor(x, timestep, context, transformer_options, *args, **kwargs)

        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, KEY, wrapper)

        def indices(topts, seq_len, device):
            state = topts.get(KEY)
            layout = topts.get("minimax_h3_layout")
            if not state or not state.get("on", True) or state["key"] is None or layout is None or getattr(layout, "seq_len", None) != seq_len:
                return None
            ck = (id(layout), str(device))
            if ck in state["cache"]:
                return state["cache"][ck]
            res = None
            for a, z, kind in layout.segments:
                if kind == "video" and state["key"].numel() == z - a:
                    ki = torch.nonzero(state["key"]).flatten() + a
                    ci = torch.nonzero(state["ctx"]).flatten() + a
                    res = (ki.to(device), ci.to(device))
                    break
            state["cache"][ck] = res
            return res

        # 2) the balanced attention, for one head group: q, k, v are [1, h, T, D]. Whichever way is used, it needs
        #    the normal output, each token's keystone share and context share, and what the keystone and the context
        #    each contribute (two small passes over only those keys). The ways, fastest that fits first:
        #    - "sage": where Sage is this block's attention. One Sage pass that also returns each row's log-sum-exp;
        #      the shares are exp(log-sum-exp of that part - log-sum-exp of everything).
        #    - "flash": ComfyUI's PyTorch attention where PyTorch has its flash kernel. One flash pass that also returns
        #      each row's log-sum-exp, like Sage.
        #    - "own": any other attention the model is set to (PyTorch, Comfy Kitchen, ...). That attention runs
        #      twice: the normal pass, and once more over two marker channels, which reads the shares straight out.
        #    - "torch": PyTorch's memory-efficient kernel for everything (it returns the log-sum-exp too).
        #    - the old way: PyTorch attention with two extra value channels. Works everywhere, slowest.
        def balanced(qb, kb, vb, ki, ci, blk, route="torch", own=None, into=None):
            d = qb.shape[-1]
            scale = d ** -0.5
            B, H, T, _ = qb.shape
            S_len = kb.shape[2]
            if whole and own is not None and route in ("own", "flash", "torch"):
                # whole pie on an attention that takes a bias: the keystone's scores get +log(balance), one pass
                def with_bias():
                    row = torch.zeros([1, S_len], dtype=kb.dtype, device=kb.device)
                    row[0, ki] = math.log(max(b, 1e-6))
                    return own(qb, kb, vb, mask=row)
                out = _try("mask", "a bias on the keystone, in the attention the model is set to", with_bias)
                if out is not None:
                    if not stats["logged"]:
                        stats["logged"] = True
                        try:                                    # one extra measuring pass, once, for the console
                            _, lse = _torch_lse(qb, kb, vb, scale)
                            _, lseK = _torch_lse(qb, kb.index_select(2, ki), vb.index_select(2, ki), scale)
                            pK = torch.exp(lseK - lse)
                            log_shares(blk, ki, pK, b * pK / (1.0 + (b - 1.0) * pK))
                        except Exception:
                            logging.info("[%s] balance x%.2f from the whole pie on block %s", WHO, b, blk)
                    return _flat(out, into)
            kK, vK = kb.index_select(2, ki), vb.index_select(2, ki)
            kC, vC = (None, None) if whole else (kb.index_select(2, ci), vb.index_select(2, ci))

            def with_lse(main, small=_torch_lse):
                out, lse = main()
                oK, lseK = small(qb, kK, vK, scale)
                if whole:                                # whole pie: the context's part isn't needed
                    return out, oK, None, torch.exp(lseK - lse).unsqueeze(-1), None
                oC, lseC = small(qb, kC, vC, scale)
                return out, oK, oC, torch.exp(lseK - lse).unsqueeze(-1), torch.exp(lseC - lse).unsqueeze(-1)

            def with_own():
                out = own(qb, kb, vb)
                mark = vb.new_zeros(B, H, S_len, d)
                mark[:, :, ki, 0] = 1.0
                mark[:, :, ci, 1] = 1.0
                shares = own(qb, kb, mark)
                del mark
                pK = shares[..., 0:1].float().clamp_(0.0, 1.0)
                pC = shares[..., 1:2].float().clamp_(0.0, 1.0)
                del shares
                oK = F.scaled_dot_product_attention(qb, kK, vK, scale=scale)
                oC = None if whole else F.scaled_dot_product_attention(qb, kC, vC, scale=scale)
                return out, oK, oC, pK, pC

            r = None
            if route == "flash":
                r = _try("flash", "PyTorch's flash kernel, one pass",
                         lambda: with_lse(lambda: _flash_lse(qb, kb, vb, scale), _flash_lse))
            if route == "sage":
                r = _try("sage", "Sage", lambda: with_lse(lambda: _sage_lse(qb, kb, vb, scale)))
            if r is None and own is not None and route in ("sage", "own", "flash"):
                r = _try("own", "the attention the model is set to", with_own)
            if r is None:
                r = _try("torch", "PyTorch's memory-efficient kernel", lambda: with_lse(lambda: _torch_lse(qb, kb, vb, scale)))
            if r is not None:
                out, oK, oC, pK, pC = r
                return finish(out, oK, oC, pK, pC, ki, ci, blk, B, T, H, d, into)
            # the old way: full pass, two extra value channels = keystone share and context share
            ind = vb.new_zeros(S_len, 2)
            ind[ki, 0] = 1.0
            ind[ci, 1] = 1.0
            pad = (-(d + 2)) % 8
            v2 = torch.cat([vb, ind.view(1, 1, S_len, 2).expand(B, H, S_len, 2), vb.new_zeros(B, H, S_len, pad)], dim=-1)
            full = F.scaled_dot_product_attention(qb, kb, v2, scale=scale)
            out = full[..., :d]
            pK = full[..., d:d + 1].float()
            pC = full[..., d + 1:d + 2].float()
            del full, v2
            oK = F.scaled_dot_product_attention(qb, kK, vK, scale=scale)
            oC = None if whole else F.scaled_dot_product_attention(qb, kC, vC, scale=scale)
            return finish(out, oK, oC, pK, pC, ki, ci, blk, B, T, H, d, into)

        def log_shares(blk, ki, pK, new_pK, pC=None, new_pC=None):
            a, n = float(pK.float().mean()), float(new_pK.float().mean())
            msg = (f"[{WHO}] balance x{b:g} ({'whole pie' if whole else 'context slice'}), block {blk}, first step: "
                   f"keystone gets {a * 100:.1f}% -> {n * 100:.1f}% of the attention ({n / max(a, 1e-9):.1f}x)")
            if pC is not None:
                msg += f", carried frames {float(pC.mean()) * 100:.1f}% -> {float(new_pC.mean()) * 100:.1f}%"
            logging.info(msg)

        def finish(out, oK, oC, pK, pC, ki, ci, blk, B, T, H, d, into=None):
            if whole:
                # the keystone's weights x balance, then everything renormalised: every other part gives up a little
                z = 1.0 + (b - 1.0) * pK
                # in slices of tokens (from claudia / TSC): the fp32 temporaries stay slice-sized on long shots
                for t0 in range(0, T, BLEND_SLICE):
                    sl = slice(t0, t0 + BLEND_SLICE)
                    o = out[:, :, sl].float()
                    o.add_((b - 1.0) * pK[:, :, sl] * oK[:, :, sl].float()).div_(z[:, :, sl])
                    out[:, :, sl] = o.to(out.dtype)
                    del o
                if not stats["logged"]:
                    stats["logged"] = True
                    log_shares(blk, ki, pK, b * pK / z)
                return _flat(out, into)
            sh = pK + pC
            denom = b * pK + pC
            new_pK = torch.where(denom > 1e-12, sh * b * pK / denom.clamp_min(1e-12), pK)
            delta = new_pK - pK                                         # keystone gains delta, context loses delta
            # in slices of tokens (from claudia / TSC): the fp32 temporaries stay slice-sized on long shots
            for t0 in range(0, T, BLEND_SLICE):
                sl = slice(t0, t0 + BLEND_SLICE)
                o = oK[:, :, sl].float()
                o.sub_(oC[:, :, sl].float()).mul_(delta[:, :, sl]).add_(out[:, :, sl].float())
                out[:, :, sl] = o.to(out.dtype)
                del o
            if not stats["logged"]:
                stats["logged"] = True
                log_shares(blk, ki, pK, new_pK, pC, sh - new_pK)
            return _flat(out, into)

        # 3) this node's own attention forward on its blocks. It replaces whatever attention forward is there (H3's,
        #    Kijai's low VRAM or Sage patches, ...), but only acts on calls where the balance applies; every other call
        #    goes to that previous forward untouched. Takes the input as a tensor or as Kijai's one-item list.
        def make_forward(prev, blk, stock):
            prev_fn = getattr(prev, "__func__", prev)
            prev_sage = "sage" in getattr(prev_fn, "__name__", "").lower()                 # Kijai's Sage patch
            through_comfy = stock or bool(getattr(prev_fn, "_uses_optimized_attention", False))  # H3's own / low VRAM

            def how(attn, topts):
                """Which attention this block would use without this node -> (route, own attention or None)."""
                if prev_sage:
                    # a Sage patch (Kijai's, the AMD one): Sage with the log-sum-exp when that works on this card,
                    # else plain Sage twice
                    return "sage", _sage_plain
                if not through_comfy:
                    return "torch", None                 # some other attention patch: can't call it, so PyTorch
                override = topts.get("optimized_attention_override")
                if override is not None:
                    sparse, under = _under_sparse(override)
                    if sparse:                           # this block stays dense: call what is under the sparse override
                        topts = dict(topts)
                        if under is None:
                            topts.pop("optimized_attention_override", None)
                        else:
                            topts["optimized_attention_override"] = under
                pref = getattr(attn, "comfy_attention", None) if stock else None
                kw = {"preferred_attention": pref} if pref is not None else {}

                def own(qg, kg, vg, mask=None):
                    h = qg.shape[1]
                    o = comfy_attention.optimized_attention(qg, kg, vg, h, mask=mask, skip_reshape=True,
                                                            transformer_options=topts, **kw)
                    return o.reshape(qg.shape[0], qg.shape[2], h, -1).transpose(1, 2)

                picked = "optimized_attention_override" in topts or getattr(pref, "function", None) is not None
                default = getattr(comfy_attention.optimized_attention, "__name__", "")
                if not picked and default == "attention_sage":
                    return "sage", own
                # ComfyUI on its PyTorch attention: one pass on the flash kernel where PyTorch has it (the forward
                # below checks), otherwise the same two passes as any other attention
                return ("flash" if not picked and default == "attention_pytorch" else "own"), own

            def forward(self, x, rope_freqs=None, transformer_options={}):
                topts = transformer_options if isinstance(transformer_options, dict) else {}
                state = topts.get(KEY)
                if not state or not state.get("on", True) or state.get("key") is None:
                    return prev(x, rope_freqs=rope_freqs, transformer_options=transformer_options)
                xt = x[0] if isinstance(x, list) else x
                s_len = xt.shape[0]
                idx = indices(topts, s_len, xt.device)
                if idx is None:
                    return prev(x, rope_freqs=rope_freqs, transformer_options=transformer_options)
                if isinstance(x, list):
                    x = x.pop()                                          # Kijai's low VRAM block hands h over in a list
                ki, ci = idx
                device, dtype = x.device, x.dtype
                q, k, v = self.qkv_proj(x).split(self.heads * self.head_dim, dim=-1)
                del x
                v = v.view(s_len, self.heads, self.head_dim)
                if rope_freqs is not None:
                    q = q.view(1, s_len, self.heads, self.head_dim)
                    k = k.view(1, s_len, self.heads, self.head_dim)
                    qw = comfy.model_management.cast_to(self.q_norm.weight, device=device)
                    kw = comfy.model_management.cast_to(self.k_norm.weight, device=device)
                    rot = rope_freqs.shape[-3] * 2
                    if comfy.model_management.in_training:
                        q, k = comfy.quant_ops.ck.rms_rope_split_half(
                            q, k, rope_freqs, qw, kw, epsilon=self.q_norm.eps, rot_dim=rot)
                    else:
                        comfy.quant_ops.ck.rms_rope_split_half_(
                            q, k, rope_freqs, qw, kw, epsilon=self.q_norm.eps, rot_dim=rot)
                    q = q[0]
                    k = k[0]
                else:
                    q = self.q_norm(q.view(s_len, self.heads, self.head_dim))
                    k = self.k_norm(k.view(s_len, self.heads, self.head_dim))
                q = q.transpose(0, 1).unsqueeze(0)
                k = k.transpose(0, 1).unsqueeze(0)
                v = v.transpose(0, 1).unsqueeze(0)
                # head groups keep the memory down (heads are independent, so the result is the same);
                # this node's head_chunks, or on auto (0) Kijai's low VRAM head_chunks when it's set
                n = max(1, min(int(head_chunks) or int(topts.get("minimax_head_chunks", 4) or 4), self.heads))
                route, own = how(self, topts)
                if route == "flash" and not _has_flash(q):
                    route = "own"
                out = torch.empty((s_len, self.heads * self.head_dim), dtype=dtype, device=device)
                hd = self.head_dim

                def run(a, b):
                    return balanced(q[:, a:b], k[:, a:b], v[:, a:b], ki, ci, blk, route, own,
                                    into=out[:, a * hd:b * hd])

                def put(a, b, o):
                    if o is not None:           # None: balanced() wrote it straight into out
                        out[:, a * hd:b * hd] = o.squeeze(0)

                _by_head_groups(run, put, [self.heads // n + (1 if i < self.heads % n else 0) for i in range(n)],
                                heads=self.heads)
                del q, k, v
                return self.out_proj(out)
            return forward

        diffusion_model = m.get_model_object("diffusion_model")
        h3_blocks = getattr(diffusion_model, "blocks", None)
        if not h3_blocks or not hasattr(h3_blocks[0], "attn") or not hasattr(h3_blocks[0].attn, "qkv_proj"):
            print(f"[{WHO}] model doesn't look like MiniMax H3 - passing through")
            return (model,)
        others = set()
        for i in chosen:
            if i >= len(h3_blocks):
                continue
            attn = h3_blocks[i].attn
            key_name = f"diffusion_model.blocks.{i}.attn.forward"
            prev = m.object_patches.get(key_name)
            stock = prev is None
            if not stock:
                others.add(getattr(getattr(prev, "__func__", prev), "__name__", "patch"))
            else:
                prev = types.MethodType(type(attn).forward, attn)
            m.add_object_patch(key_name, types.MethodType(make_forward(prev, i, stock), attn))
        if others:
            print(f"[{WHO}] sits on top of the attention patch already on those blocks ({', '.join(sorted(others))}); "
                  f"it takes over only where the balance applies")
        return (m,)


NODE_CLASS_MAPPINGS = {"DaSiWaH3KeystoneAttention": DaSiWaH3KeystoneAttention}
NODE_DISPLAY_NAME_MAPPINGS = {"DaSiWaH3KeystoneAttention": "MiniMaxH3 Keystone Attention"}
