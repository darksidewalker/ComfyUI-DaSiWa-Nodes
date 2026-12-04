# LTX Continuity

Extend an LTX 2.x (2.3 / 2.5) take from a saved latent checkpoint — the LTX counterpart of [H3 Continuity](h3_continuity.md). Three nodes under **DaSiWa/LTX Continuity**; they work with any LTX workflow (the DaSiWa LTX Director, the stock `EmptyLTXVLatentVideo` + `LTXVEmptyLatentAudio` pair, or DEAS).

| Node | Where | What it does |
| --- | --- | --- |
| **LTX Continuity • Prepare** | after the guides (Director Guide / `LTXVAddGuide`), before `LTXVConcatAVLatent` | Empty `source_id` = new take (pass-through). With a checkpoint: pins the **last N latent frames** of its video latent as keyframe tokens at position 0 (core `LTXVAddLatentGuide`) and the matching **audio tail** at the start of the audio latent (noise mask 0). |
| **LTX Continuity • Append & Stage** | after `LTXVCropGuides` / `LTXVSeparateAVLatent`, before decode | Appends the sampled window **minus the pinned overlap** to the unchanged source latent (cumulative timeline) and stages it as a new immutable checkpoint. |
| **LTX Continuity • Publish Export** | after the video exporter (`DaSiWa Enhanced Video Combine` filename) | Checks the exported file's duration against the timeline and marks the checkpoint ready. |

```mermaid
flowchart LR
    D[Director / empty latents] --> G[Guides] --> P[Prepare] --> C[Concat AV] --> S[Sampler] --> X[Separate AV + Crop Guides] --> A[Append & Stage] --> V[Decode + export] --> B[Publish]
    P -->|context| A
    A -->|ticket| B
```

## Timeline rules

- Pixel frames are **8k+1**. **Overlap** is 8k+1 (9–241; default 25) = `(overlap-1)/8+1` latent frames. The window you sample is **overlap + new frames** (also 8k+1); the cumulative clip is `source + window − overlap`. Example: 73-frame source, 97-frame window, overlap 25 → 145 frames.
- Audio tail steps are the same fraction of the window's audio latent as the overlap is of its frames.
- The source stays byte-identical; the window's re-generated overlap is discarded.
- Checkpoints live in `output/df_ltx_continuity/<session>/<clip>/` (`latent.safetensors` with `video` `[1,128,T,h,w]` and `audio` `[1,C,Ta,F]`, plus `clip.json`). `GET /df_ltx_continuity/session/<session>` lists them (same shape as `/df_h3_continuity/session`).

## Multi-pass and latent upscale

A checkpoint holds the cumulative latent at the **last sampled canvas** (`video`) and, on a multi-pass run, the last 31 latent frames of the **first (half-size) pass** (`video_low`, passed to Append as `first_pass_latent`). **Prepare** has `stream`: `first_pass` pins the stored half-size tail for the first pass, `final` pins the full-size tail for every later pass. Run one Prepare per pass with the same session/source; wire the first pass's cropped window latent into Append. A final latent upscale (after Append) never enters the checkpoint. A single-pass checkpoint cannot seed a multi-pass step (error); the reverse works.

## New segment only

Append's 4th output `segment_audio_latent` (the sampled audio without its pinned tail) and its ticket (`segment_frames`, `start_frame`) support exporting just what a run added: decode the *window* latent (Crop Guides output), cut the first `overlap` pictures (`ImageFromBatch`), decode `segment_audio_latent`, export, then **Publish** — it accepts a file of `segment_frames` (records `export.kind = segment` in the session listing) or of the whole timeline. The checkpoint is cumulative either way.

## Seam quality (measured 2026-12-04)

Metric: mean optical-flow magnitude (Farneback) at the seam against the source clip, 73→145 frames, 768×512, 4 seeds. **LTX 2.3: 1.2–1.7×** (seamless to the eye and the metric). **LTX 2.5 (community FP8 distilled merge): 7–13× the source motion**, while one-shot 145-frame takes of the same model never exceed 1.4 px/frame — a real pop of 2–4 px for ~3 frames at the first new latent, same scene and identity. Tried without effect on that pop: Append `join` = crossfade / replace, a larger overlap (49), `freeze_overlap` (+ `use_guide` off), a pixel-frame guide (`LTXVAddGuide` on the decoded tail instead of the latent tail), freeze in the refine passes, and a partial-denoise re-sample of the latent frames around the seam (worse: 4.6–11 px). `freeze_overlap` made the continuation's speed match the source more often on one seed set but not on another, so it stays **off by default**. Candidates not yet tested: the official Lightricks 2.5 weights (the merge bakes in IC-LoRA/detailer/i2v LoRAs that may treat the tail guide as a control reference), 2.5's `keyframes_abs_pos_embedding` handling of a causal first latent.

## Limits

Checkpoint and window must share canvas size, frame rate and audio VAE (checked). No imported-video source and no Join clips yet.

## Measured

LTX 2.3 INT8, 768×512, 8 steps: 73-frame take → 145-frame continuation; mean absolute frame difference across the seam equals the clip baseline (~2/255), audio RMS shows no step. A prompt asking for a camera turn produced a cut mid-window once — write continuing prompts. LTX 2.5: not yet measured.

`tools/ltx_continuity_probe.py` builds and runs this minimal workflow against a running ComfyUI (`--dump` prints the API graph).
