# Node reference

All 51 nodes with their inputs and outputs. Each name links to its guide; open **Inputs and outputs** for the details. [Back to the README](README.md)

Two parts of the pack have no entry here because they have no backend node: **[Lable](docs/lable.md)**, a note for the canvas, and the **[System Monitor](docs/system_monitor.md)**. The **[beta57 scheduler](docs/extra_samplers.md)** appears in the scheduler list of every sampler.

- [Video enhancement and export](#video-enhancement-and-export) (6)
- [Image and resolution](#image-and-resolution) (5)
- [Prompts and language models](#prompts-and-language-models) (5)
- [LoRA, metadata and workflow](#lora-metadata-and-workflow) (7)
- [MiniMax H3: Director](#minimax-h3-director) (3)
- [MiniMax H3: Continuity and clips](#minimax-h3-continuity-and-clips) (9)
- [MiniMax H3: Quality and speed](#minimax-h3-quality-and-speed) (5)
- [Mimics](#mimics) (5)
- [LTX 2.x: Director](#ltx-2x-director) (3)
- [LTX 2.x: Continuity](#ltx-2x-continuity) (3)

## Video enhancement and export

### [RTX Upscaler & Refiner](docs/rtx_upscaler_refiner.md)

NVIDIA denoise, deblur, upscale and optional TrueHDR.

<sub>Node ID `DaSiWa_RTX_UpscalerRefiner` · Category `DaSiWa/Video`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `images` | IMAGE |  | IMAGE batch of still images or decoded video frames, not a VIDEO object. No audio, FPS or timestamps are passed through. Frame order/count stay unchanged; RGB output unless preserve_alpha is enabled. |
| `denoise` | BOOLEAN | False | Enable NVIDIA RTX Denoise pass to clean up image grain and noise. |
| `denoise_quality` | choice | Ultra | Denoise SDK tier: Low favors speed, Medium is the middle tier, High favors quality, Ultra is the highest tier. Active only when denoise is on; actual cost/results depend on source, GPU and SDK. |
| `deblur` | BOOLEAN | False | Enable NVIDIA RTX Deblur pass to reduce motion or focus blur. |
| `deblur_quality` | choice | Ultra | Deblur SDK tier: Low favors speed, Medium is the middle tier, High favors quality, Ultra is the highest tier. Active only when deblur is on; no guaranteed detail recovery. |
| `upscale` | choice | VSR | Upscale mode: - Off: Skip upscale and keep source dimensions; resize controls are ignored. - VSR: Standard reconstruction for typical compressed sources. - High Bitrate: SDK high-bitrate reconstruction for clean/high-bitrate sources. - Streaming Medium / Streaming Ultra: SDK streaming quality presets when available; ignore upscale_quality. These do not stream VIDEO input/output or reduce full IMAGE batch storage. |
| `upscale_quality` | choice | Ultra | VSR / High Bitrate SDK tier: Low favors speed, Medium is the middle tier, High favors quality, Ultra is the highest tier. Ignored for Off and Streaming Medium / Streaming Ultra (preset defines the tier). |
| `resize_type` | choice | Scale | Active only when upscale is not Off. Same Size: exact source dimensions (ignores alignment). Scale: multiply width/height by scale. Keep Ratio: target megapixels and source aspect. Preset Ratio: target megapixels and ratio_preset. Manual: width/height. Other resize modes align by divisible_by; megapixels/aspect can be approximate. |
| `scale` | FLOAT | 2.0 (1.0 to 4.0) | Multiplier for resolution (used by 'Scale' type). 2.0 = 4x the total pixels. |
| `megapixels` | FLOAT | 2.0 (0.01 to 64.0) | Target total area in millions of pixels (used by Ratio types). |
| `width` | INT | 1920 (64 to 8192) | Target width in pixels, active only for Manual with upscale enabled; divisible_by may adjust it. |
| `height` | INT | 1080 (64 to 8192) | Target height in pixels, active only for Manual with upscale enabled; divisible_by may adjust it. |
| `divisible_by` | choice | 8 | For Scale, Keep Ratio, Preset Ratio and Manual with upscale enabled, align dimensions to the selected pixel multiple. 8 matches typical RTX sizes; 16, 32, 64 and 128 select progressively coarser pixel grids and may change requested dimensions. Use larger multiples only if a downstream model requires them. Ignored for Same Size or when upscale is Off. |
| `ratio_preset` | choice | 16:9 | Width:height shape, active only for Preset Ratio with upscale enabled: 1:1 square, 4:3 classic, 3:2 photo, 16:9 widescreen, 21:9 ultrawide, 7:9 portrait, 9:7 landscape. Alignment can slightly approximate the ratio. |
| `resize_method` | choice | Center Crop (Fill) | When upscale is enabled and source/target aspect differs: Center Crop (Fill) removes centered edges to fill the frame; Letterbox (Fit) retains the whole image and adds black padding. No effect for matching aspects or upscale Off. |
| `device_id` | INT | 0 (0 to 8) | CUDA device index for NVIDIA RTX computation (0 is the first GPU). Must identify a supported NVIDIA device; output placement follows the allocator/input device, not necessarily this compute device. |
| `empty_cache` *optional* | BOOLEAN | False | Run a lightweight GC + empty_cache before allocation; also calls model_management.soft_empty_cache() on the selected device (does not unload models). |
| `use_mmap` *optional* | BOOLEAN | False | OFF (default): never use disk; fail clearly if neither budgeted VRAM nor available RAM can hold the complete output. **WARN:** enable this ONLY for very long video batches that genuinely exceed available RAM; when on, disk is used as the last tier of the VRAM -&gt; RAM -&gt; disk chain and a multi-giB .mmap temp file is written to your temp drive for the whole run. |
| `auto_unload_models` *optional* | BOOLEAN | True | Reclaim targeted GPU memory under pressure. Before RAM output allocation, reclaim native execution caches and model pins, then re-check. Never reset the running executor or globally offload GPU models into RAM. Native cache eviction requires ComfyUI RAM-pressure cache support. |
| `chunking` *optional* | BOOLEAN | True | Process frames in bounded internal chunks; output remains one standard IMAGE batch. |
| `lossless_fp16` *optional* | BOOLEAN | True | Use FP16 for output storage only when every FP32 pixel round-trips exactly; otherwise keep FP32. May provide no saving for typical VSR output. |
| `chunk_frames` *optional* | INT | 16 (1 to 1024) | Maximum frames per internal processing chunk when chunking is on; also used by the optional FP16 storage check. Does not limit complete input/output batch allocation. |
| `image_encoding` *optional* | choice | 8-bit RGB | 8-bit RGB: default SDK encoding. 10-bit RGB (RGB10A2): packed 10-bit SDR SDK processing when supported, unpacked to FP32. Not HDR, restored source detail, or smaller IMAGE storage. |
| `denoise_strength` *optional* | FLOAT | 1.0 (0.0 to 1.0) | Denoise SDK strength from 0 to 1; 1.0 retains the SDK default. Active only when the denoise stage is enabled; changing it does not enable a skipped stage. |
| `deblur_strength` *optional* | FLOAT | 1.0 (0.0 to 1.0) | Deblur SDK strength from 0 to 1; 1.0 retains the SDK default. Active only when the deblur stage is enabled; changing it does not enable a skipped stage. |
| `upscale_strength` *optional* | FLOAT | 1.0 (0.0 to 1.0) | Upscale SDK strength from 0 to 1; 1.0 retains the SDK default. Active only when the upscale stage is enabled; changing it does not enable a skipped stage. |
| `preserve_alpha` *optional* | BOOLEAN | False | Keep input alpha separately, applying the same crop/letterbox/resize; no SDK filtering. |
| `channel_integrity_check` *optional* | BOOLEAN | False | Sampled NaN/Inf and channel-collapse diagnosis before clamp. Heuristic: legitimate color changes can trigger it. |
| `hdr_enabled` *optional* | BOOLEAN | False | Final TrueHDR pass: normalized BT.2020/PQ HDR10 values, NOT SDR. IMAGE carries no HDR metadata; use a verified HDR encoder. |
| `hdr_contrast` *optional* | INT | 100 (0 to 200) | TrueHDR contrast control (0-200, default 100); affects light/dark separation. Active only with hdr_enabled. |
| `hdr_saturation` *optional* | INT | 100 (0 to 200) | TrueHDR color saturation control (0-200, default 100); affects color intensity. Active only with hdr_enabled. |
| `hdr_middle_gray` *optional* | INT | 50 (10 to 100) | TrueHDR middle-gray control (10-100, default 50); sets the midtone brightness reference, not peak luminance. Active only with hdr_enabled. |
| `hdr_luminance` *optional* | INT | 650 (400 to 2000) | TrueHDR target peak luminance in nits (400-2000, default 650); choose for the HDR display/export target. Active only with hdr_enabled. |
| `hdr_debanding` *optional* | BOOLEAN | True | On: enable TrueHDR DL-Debander to reduce visible banding; Off: disable it. Active only with hdr_enabled; on is the NVIDIA default. |
| `disk_output` *optional* | choice | off | Where the complete output batch is held when neither budgeted VRAM nor available RAM can hold it. off (default): never use disk; fail with the required bytes and the checked temp directory. auto: fall back to a disk-backed (mmap) output automatically at that point; slower, needs free space on the ComfyUI temp drive. always: write the output disk-backed whenever RAM output is not chosen; equivalent to the legacy use_mmap switch, which wins when it is on. |

**Outputs:** `images` (IMAGE)

</details>

### [RTX Frame Generation](docs/rtx_frame_generation.md)

NVIDIA frame interpolation that keeps every original frame.

<sub>Node ID `DaSiWa_RTX_FrameGeneration` · Category `DaSiWa/Video`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `images` | IMAGE |  | Ordered IMAGE batch: still images or decoded video frames, not a VIDEO object. RGB only; alpha discarded. No FPS, timestamps or audio are passed through. |
| `generation_type` | choice |  | frame rate multiplier: evenly insert M-1 frames per pair, output (N-1)*M+1; encode at source FPS*M. specific timestep: insert one frame per pair, output 2*N-1; only 0.5 is uniformly spaced (encode at source FPS*2). Both preserve endpoints; container duration can differ by a final frame interval. |
| `multiplier` | INT | 2 (2 to 16) | Active only for frame rate multiplier: M subdivisions per source interval, M-1 generated frames per pair. Output (N-1)*M+1; set encoder FPS to source FPS*M. Ignored for specific timestep. |
| `timestep` | FLOAT | 0.5 (0.01 to 0.99) | Active only for specific timestep: fractional position between previous (0) and next (1) source frame. 0.5 is the midpoint; other values produce unequal temporal spacing that a constant-FPS IMAGE encoder cannot reproduce exactly. Ignored for multiplier mode. |
| `mode` | choice | HIGH | SDK interpolation quality preset: LOW favors speed, MEDIUM is the middle tier, HIGH favors quality. These are frame-generation modes, not VSR levels; cost and visual quality depend on SDK, GPU and content, with no fixed speed or quality guarantee. |
| `automatic_shot_change_detection` | BOOLEAN | True | On: ask the SDK to detect cuts automatically between source frames. Off: disable automatic detection; the separate shot_change flag still applies. Cut handling is SDK-defined, not a per-frame cut list. |
| `shot_change` | BOOLEAN | False | On: explicitly mark every submitted source pair as a cut (useful for a single pair). Off: do not force cuts; automatic detection can still apply. This is not a list of cut indices. |
| `device_id` | INT | 0 (0 to 8) | CUDA device index for NVIDIA interpolation (0 is the first GPU). Must identify an available supported NVIDIA device; does not choose encoder or audio device. |
| `image_encoding` *optional* | choice | 8-bit RGB | 8-bit RGB: default SDK encoding, retains source floating output dtype. 10-bit RGB (RGB10A2): packed 10-bit SDR SDK processing, float32 output; not HDR or smaller IMAGE storage. Original frames are copied directly. |
| `auto_unload_models` *optional* | BOOLEAN | True | On: reclaim targeted GPU memory and, under RAM output pressure, native execution caches and model pins; re-check before allocation. Off: no reclamation. Never resets the running executor or globally offloads GPU models into RAM. Native cache eviction requires ComfyUI RAM-pressure cache support; full batches still need storage. |
| `use_mmap` *optional* | BOOLEAN | False | Off: never allocate disk output. On: allow a temporary mmap as the last output tier if budgeted VRAM/RAM cannot fit the complete IMAGE batch. Requires disk space for the full output; not streaming input/output. |

**Outputs:** `images` (IMAGE)

</details>

### [DaSiWa RelayVSR Memory Saver](docs/relay_vsr_memory_saver.md)

Runs ComfyUI's native RelayVSR in small chunks for low-VRAM cards.

<sub>Node ID `DaSiWa_RelayVSRMemorySaver` · Category `DaSiWa/video`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `model` | MODEL |  | The RelayVSR diffusion model (UNETLoader output). |

**Outputs:** `model` (MODEL)

</details>

### [Seamless Loop](docs/seamless_loop.md)

Turns a clip into a loop, with matching sound.

<sub>Node ID `DaSiWa_SeamlessLoop` · Category `DaSiWa/video`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `images` | IMAGE |  |  |
| `model_name` *optional* | choice |  | RIFE / FILM only: native safetensors in models/frame_interpolation. Ignored for RTX Frame Generation. |
| `exact_endpoint` *optional* | BOOLEAN | False | Copy the first frame to the end: exact pixels, but one duplicate frame on repeat. Disable for continuous playback. |
| `interpolation_backend` *optional* | choice | RIFE / FILM | RIFE / FILM: native checkpoint interpolation (default). RTX Frame Generation: NVIDIA VFX pair interpolation without a RIFE/FILM checkpoint; requires a supported NVIDIA GPU and SDK. Both morph only the loop transition, not the whole video's frame rate. |
| `rtx_mode` *optional* | choice | HIGH | RTX only: LOW favors speed, MEDIUM is the middle tier, HIGH favors quality. Ignored for RIFE / FILM. |
| `rtx_device_id` *optional* | INT | 0 (0 to 8) | RTX only: CUDA device index, 0 is the first GPU. Ignored for RIFE / FILM. Output still follows ComfyUI's intermediate-device policy. |
| `audio` *optional* | AUDIO |  | Optional soundtrack of the same clip. It is trimmed and crossfaded with exactly the same frame mapping as the video (sample-exact) and returned on the audio output. Requires frame_rate. |
| `frame_rate` *optional* | FLOAT | 0.0 (0.0 to 240.0) | Video frames per second; required when audio is connected (maps frame f to sample round(f × sample_rate / frame_rate)). Ignored without audio. |
| `audio_loop` *optional* | choice | Crossfade | Crossfade: audio follows the visual loop choice with an equal-power crossfade (default). Beat-aware: estimates the tempo and prefers a loop spanning whole beats if its visual cost stays within 1.25× of the best; falls back to Crossfade when the tempo is unclear. Ignored without audio. |

**Outputs:** `images` (IMAGE), `audio` (AUDIO)

</details>

### [DaSiWa Enhanced Video Combine](docs/enhanced_video_combine.md)

Encodes frames and sound to video, with a preview in the node.

<sub>Node ID `DaSiWa_EnhancedVideoCombine` · Category `DaSiWa/Video`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `images` | IMAGE |  | Frames to encode as a video. |
| `frame_rate` | FLOAT | 24.0 (0.1 to 240.0) |  |
| `codec` | choice | Auto | Auto prefers browser-compatible 8-bit AV1/MP4 (faststart), then VP9/WebM and H.264/MP4 fallbacks. Choose H.265 explicitly when required. |
| `container` | choice | Auto | Auto tries video containers only. Select Animated WebP or Animated AVIF manually; these image animations ignore codec selection and cannot include audio. |
| `bit_depth` | choice | Auto |  |
| `quality` | INT | 20 (0 to 51) | Encoding quality for every encoder. 0 is no compression (largest files); higher values increase compression and reduce quality. 20 is the recommended default. |
| `log_level` | choice | Standard | Legacy workflow compatibility; logging is always concise. |
| `pingpong` | BOOLEAN | False | Append the interior frames in reverse order for seamless forward/reverse playback. |
| `save_metadata` | BOOLEAN | True | Embed ComfyUI prompt and workflow metadata for workflow-aware video loaders and in the saved first/last frame PNGs. |
| `filename_prefix` | STRING | video_%date:hhmmss% | Output path/name prefix. Supports %seed%, %date%, and formatted dates such as video/%date:yyyy-MM-dd%/%date:hhmmss%. Connect the optional seed input to expand %seed%. |
| `save_output` | BOOLEAN | True |  |
| `pass_frames` | BOOLEAN | False | Return the encoded frame sequence for downstream processing. |
| `crop_to_audio` | BOOLEAN | False | When audio is connected, end the output video at the audio duration. |
| `audio_codec` | choice | Auto | Audio codec. Auto uses Opus for WebM and AAC for MKV/MP4. |
| `audio_bitrate` | choice | 192k | Target bitrate for the connected audio stream. |
| `save_first_frame` | BOOLEAN | False | Write the first frame as a PNG beside the encoded video. |
| `save_last_frame` | BOOLEAN | False | Write the last frame as a PNG beside the encoded video. |
| `audio` *optional* | AUDIO |  | Optional ComfyUI audio to mux into the encoded video. |
| `seed` *optional* | INT |  | Optional generation seed used to expand %seed% in filename_prefix. |
| `free_memory_if_needed` *optional* | BOOLEAN | False | Under RAM pressure, request native ComfyUI cache and pinned-memory release before encoding and at most every 5 seconds. May evict reusable caches. Never globally unloads GPU models or frees live IMAGE inputs; cannot guarantee swap-free encoding. |

**Outputs:** `frames` (IMAGE), `filename` (STRING)

</details>

### [DaSiWa Watermark Overlay](docs/watermark.md)

Places a watermark on images or video.

<sub>Node ID `DaSiWa_Watermark` · Category `DaSiWa/Video`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `images` | IMAGE |  | Input image or video batch. |
| `watermark_path` | choice |  | Select the watermark file (PNG recommended for transparency). |
| `position` | choice | bottom-right | Static placement, or starting placement when randomize_position is enabled. |
| `scale` | FLOAT | 0.2 (0.01 to 1.0) | Size relative to image width (0.2 = 20% width). |
| `resampling` | choice | bicubic | Scaling filter used when resizing the watermark. Bicubic is smooth; nearest keeps hard pixel edges. |
| `transparency` | FLOAT | 1.0 (0.0 to 1.0) | 1.0 = Opaque, 0.0 = Invisible. |
| `rotation` | INT | 0 (0 to 359) | Clockwise watermark rotation in degrees. |
| `padding_x` | INT | 20 (0 to 4096) | Horizontal inset from the selected edge, in pixels. |
| `padding_y` | INT | 20 (0 to 4096) | Vertical inset from the selected edge, in pixels. |
| `optical_padding` | BOOLEAN | False | Adjust placement by the watermark's visual center (useful for wide/rotated marks). |
| `optical_strength` | FLOAT | 0.4 (0.0 to 1.0) | Strength of optical-padding correction. 0 disables correction; 1 applies the full visual-center offset. |
| `random_switches` | INT | 3 (1 to 64) | Number of times to switch position when randomize_position is enabled. |
| `fade` | BOOLEAN | False | Enable fade in at start and end. |
| `fade_margin` | FLOAT | 0.1 (0.01 to 0.5) | Fade duration as a percentage of total frames (0.1 = 10%). |
| `randomize_position` | BOOLEAN | False | Cycle through corner positions, starting at the selected position. |
| `random_seed` | INT | 0 | 0 derives a stable seed from the watermark file name. |

**Outputs:** `IMAGE` (IMAGE)

</details>

## Image and resolution

### [DaSiWa Torch Resize](docs/torch_resize.md)

Resizes image batches with PyTorch only.

<sub>Node ID `DaSiWa_TorchResize` · Category `DaSiWa/Scaling`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `image` | IMAGE |  |  |
| `size_mode` | choice | Multiplier | Choose whether to scale by a factor or resize into a target width and height. |
| `aspect_mode` | choice | Fit | How a target resolution handles the source aspect ratio. Multiplier always preserves it. |
| `target_width` | INT | 1920 (1 to 16384) | Target box width. Used in Target resolution mode. |
| `target_height` | INT | 1080 (1 to 16384) | Target box height. Used in Target resolution mode. |
| `scale_multiplier` | FLOAT | 2.0 (0.01 to 16.0) | Scale factor. Used in Multiplier mode. |
| `interpolation` | choice | Lanczos |  |
| `gamma_correct` | BOOLEAN | True |  |
| `divisible_by` | INT | 1 (1 to 4096) | Floor output dimensions to this multiple. |
| `pad_color` | STRING | 0, 0, 0 |  |
| `crop_position` | choice | center |  |
| `batch_size` | INT | 0 (0 to 4096) |  |
| `max_batch_megapixels` | FLOAT | 16.0 (0.25 to 512.0) |  |
| `cache_size` | INT | 64 (1 to 512) |  |

**Outputs:** `image` (IMAGE)

</details>

### [DaSiWa Resolution Scale Calculator](docs/ResolutionScaleCalculator.md)

Calculates a resolution from a pixel budget and an aspect ratio.

<sub>Node ID `DaSiWa_ResolutionScaleCalculator` · Category `DaSiWa/Scaling`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `resolution_preset` | choice | 0.52 MP - SD | Target visual resolution / pixel budget. Pick either a standard resolution label or an optimized megapixel tier. |
| `no_scale` | BOOLEAN | False | Bypass all calculations and output the source dimensions exactly. |
| `scale_from_image` | BOOLEAN | True | IMAGE ASPECT ignores the aspect controls below and uses the connected image shape. USE ASPECT BELOW uses the visible aspect controls. |
| `aspect_preset_when_not_image` | choice | 9:16 - Social | Used only when scale_from_image is USE ASPECT BELOW. Ignored while IMAGE ASPECT is selected. |
| `swap_aspect_when_not_image` | BOOLEAN | False | Used only when scale_from_image is USE ASPECT BELOW. Flip width and height. |
| `custom_aspect_width` | INT | 16 (1 to 8192) | Used only when scale_from_image is USE ASPECT BELOW and aspect preset is CUSTOM. Ratio width, not final pixels. |
| `custom_aspect_height` | INT | 9 (1 to 8192) | Used only when scale_from_image is USE ASPECT BELOW and aspect preset is CUSTOM. Ratio height, not final pixels. |
| `mode` | choice |  | Snapping engine. Use WAN/LTX (Div32) for modern video models. |
| `custom_divisor` | INT | 8 (1 to 256) | Custom pixel boundary snapping. |
| `image` *optional* | IMAGE |  | The source image used to calculate the target aspect ratio. |

**Outputs:** `width_int` (INT), `height_int` (INT), `width_float` (FLOAT), `height_float` (FLOAT)

</details>

### [Tiled Diffusion (Image)](docs/tiled_diffusion.md)

Samples in overlapping tiles, for canvases larger than the model's own size.

<sub>Node ID `DaSiWaTiledDiffusion` · Category `DaSiWa/Image`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `model` | MODEL |  | Image diffusion model to patch; use the native checkpoint resolution as tile size. |
| `tile_width` | INT | 1024 (64 to 8192) | Tile width in pixels (multiple of the model's latent scale, usually 8). |
| `tile_height` | INT | 1024 (64 to 8192) | Tile height in pixels (multiple of the model's latent scale, usually 8). |
| `overlap` | INT | 128 (0 to 1024) | Overlap between neighbouring tiles in pixels; 64 or more hides seams. |
| `tile_memory_estimate` *optional* | BOOLEAN | True | Size ComfyUI's pre-sampling memory reservation for one tile instead of the whole canvas, so the model is not offloaded for memory a tiled step never uses. Changes model residency only, never the result. |
| `tile_references` *optional* | choice | full | MiniMax H3 only: what each tile sees of Reference to Video blocks. full: every reference uncropped (character/style). crop_video: reference videos cropped to the tile (video edits). crop_all: reference images too (a picture that is a frame of this shot). Ignored for other models. |
| `weight_residency` *optional* | choice | auto | With the tile memory estimate: auto keeps the whole model loaded when it fits beside one tile's working memory, otherwise streams it from RAM with almost nothing resident; keep loads as much as fits; stream keeps as little as possible loaded. Never changes the result. |
| `max_resident_gb` *optional* | FLOAT | 0.0 (0.0 to 1024.0) | With the tile memory estimate, auto/keep: cap the model weights kept on the GPU. 0 = no cap. |

**Outputs:** `MODEL` (MODEL)

</details>

### [DaSiWa Inpaint Crop Prep](FEATURES.md#-inpaint-crop-prep--composite)

Crops to the mask and scales it for an inpainter.

<sub>Node ID `DaSiWa_InpaintCropPrep` · Category `DaSiWa/Inpaint`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `image` | IMAGE |  |  |
| `mask` | MASK |  |  |
| `target_width` | INT | 1024 (64 to 8192) |  |
| `target_height` | INT | 1024 (64 to 8192) |  |
| `mask_blur` | FLOAT | 4.0 (0.0 to 64.0) |  |
| `mask_min` | FLOAT | 0.01 (0.0 to 1.0) |  |
| `mask_max` | FLOAT | 1.0 (0.0 to 1.0) |  |
| `grow_px` | INT | 32 (0 to 2048) |  |
| `can_shrink` | BOOLEAN | True |  |

**Outputs:** `cropped_image` (IMAGE), `cropped_mask` (MASK), `bbox_x` (INT), `bbox_y` (INT), `bbox_w` (INT), `bbox_h` (INT)

</details>

### [DaSiWa Inpaint Composite](FEATURES.md#-inpaint-crop-prep--composite)

Blends the inpainted patch back into the picture.

<sub>Node ID `DaSiWa_InpaintComposite` · Category `DaSiWa/Inpaint`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `destination` | IMAGE |  |  |
| `source` | IMAGE |  |  |
| `mask` | MASK |  |  |
| `x` | INT | 0 |  |
| `y` | INT | 0 |  |
| `w` | INT | 512 (1 to 8192) |  |
| `h` | INT | 512 (1 to 8192) |  |
| `correction_method` | choice | Match Channels |  |

**Outputs:** `image` (IMAGE)

</details>

## Prompts and language models

### [LLM Prompt Writer](docs/llm_nodes.md)

Writes a prompt from an idea, in the style of the chosen model.

<sub>Node ID `DaSiWa_LLMPromptWriter` · Category `DaSiWa/LLM`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `model` | choice |  | Models in ComfyUI/models/llm plus cached Ollama and OpenAI-compatible server models. Uses saved DaSiWa LLM server settings automatically in single-user mode; service environment values take priority. Discovery runs in the background; press R afterwards. A vision model can read connected images. |
| `write_for` | choice | Anima | The image, video or music target. YuE2 Song Style and Instrumental Style return Style text; YuE2 Lyrics returns section-tagged sung words. Connect separate writers to separate YuE2 fields. |
| `start_with` | STRING |  | Quality tags, LoRA trigger words or anything else that must lead the prompt. Put at the very top exactly as typed; the model never sees or changes it. |
| `idea` | STRING |  | Your visual or musical idea. For YuE2 include genre, voice, language, tempo and instruments for Style, or theme, language and supplied lines for Lyrics. |
| `style` | choice | None | A visual look to carry through image/video prompts. Tag models get tags, prose models a description. Ignored for YuE2; describe the musical style in idea instead. None adds nothing. |
| `detail` | INT | 5 (1 to 10) | How much gets written. 5 is standard; lower is shorter, higher covers more. |
| `creativity` | INT | 5 (1 to 10) | How far past your idea the writer may go. 1 adds nothing, 5 is balanced, 10 builds well past it. |
| `max_tokens` | INT | 2048 (128 to 8192) | The most the model may write. Lower it to stop a model that runs on; set it too low and the prompt stops mid-sentence. |
| `seed` | INT | 0 | Change it for a different take on the same idea. |
| `keep_loaded` | BOOLEAN | False | Off frees the memory after every prompt so the image model has it. On is faster for repeated prompts. |
| `images` *optional* | IMAGE |  | Optional reference pictures, one image or a batch, as on the Analyze node. Needs a vision model. Up to 8 are sent; a longer batch is sampled evenly from the first image to the last. For Wan and LTX the first image is the first frame. |

**Outputs:** `prompt` (STRING)

</details>

### [DaSiWa LLM Model Selector (Advanced)](docs/llm_nodes.md)

Chooses a local model or a configured server.

<sub>Node ID `DaSiWa_LLMModelSelector` · Category `DaSiWa/LLM`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `model` | choice |  | Local model under ComfyUI/models/llm, or a cached 'Ollama:' / 'Server:' choice that sets its backend automatically. Uses saved DaSiWa LLM server settings automatically in single-user mode; service environment values take priority. Discovery runs in the background; press R afterwards. |
| `custom_path` | STRING |  | Optional absolute path, or relative path under ComfyUI/models/llm. Overrides model when set. |
| `backend` | choice | transformers | Transformers loads local model folders; llama.cpp loads local GGUFs; ollama is legacy loopback. openai/ollama_server use operator-configured endpoints. |
| `task` | choice | auto | Use vision when analyzing connected images/frame batches. |
| `device` | choice | auto | Device placement for the model. |
| `dtype` | choice | auto | Model dtype. Auto follows the model config when possible. |
| `quantization` | choice | none | Optional bitsandbytes quantization. Requires bitsandbytes installed. |
| `cache_mode` | choice | unload_after_run | Cached is faster. Unload after run frees RAM/VRAM after every output. |
| `attention_implementation` | choice | auto | Optional attention backend override. |
| `kv_cache_implementation` | choice | default | Transformers KV-cache strategy. Quantized reduces generation memory but requires a compatible Transformers cache backend. |
| `kv_cache_quant_backend` | choice | quanto | Backend used only by the quantized Transformers KV cache. |
| `kv_cache_nbits` | choice | 4 | Bit width used only by the quantized Transformers KV cache. |
| `kv_cache_residual_length` | INT | 128 (0 to 16384) | Recent KV tokens retained at full precision before older tokens are quantized. |
| `llama_n_ctx` | INT | 8192 (512 to 1048576) | llama.cpp context size for a local GGUF model. |
| `llama_n_gpu_layers` | INT | -1 (-1 to 1000) | llama.cpp layers offloaded to GPU. -1 requests full offload; 0 is CPU-only. |
| `llama_n_threads` | INT | 0 (0 to 256) | llama.cpp CPU threads. 0 lets llama.cpp choose. |
| `llama_chat_format` | STRING |  | Optional llama.cpp chat format, for example chatml. Leave empty to use GGUF metadata. |
| `ollama_model` | STRING |  | Ollama model name, for example qwen3:8b. Required when backend is ollama. |
| `ollama_timeout` | INT | 300 (1 to 3600) | Ollama/server request timeout in seconds. |
| `server_model` *optional* | STRING |  | Model ID on the operator-configured OpenAI-compatible or Ollama server. |

**Outputs:** `llm_config` (DASIWA_LLM_CONFIG)

</details>

### [DaSiWa LLM Analyze (Advanced)](docs/llm_nodes.md)

Runs a text or vision model on text, images or video frames.

<sub>Node ID `DaSiWa_LLMAnalyze` · Category `DaSiWa/LLM`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `llm_config` | DASIWA_LLM_CONFIG |  | Config from DaSiWa LLM Model Selector. |
| `system_prompt_preset` | choice | custom | Preset system instruction. Custom uses the system_prompt widget. |
| `system_prompt` | STRING |  | Custom system prompt used only when system_prompt_preset is custom. |
| `prompt` | STRING |  | User prompt/task instruction. |
| `max_new_tokens` | INT | 256 (1 to 8192) | Maximum generated response tokens. |
| `max_input_tokens` | INT | 0 (0 to 131072) | Optional prompt/context token limit. 0 lets the tokenizer/model decide. |
| `temperature` | FLOAT | 0.2 (0.0 to 2.0) | 0 disables sampling for deterministic output. |
| `top_p` | FLOAT | 0.9 (0.01 to 1.0) | Nucleus sampling value when temperature is above 0. |
| `repetition_penalty` | FLOAT | 1.0 (0.1 to 3.0) | Penalty for repeated text. |
| `use_kv_cache` | BOOLEAN | True | Keeps attention key/value cache during generation. Faster on, lower peak memory off for some models. |
| `seed` | INT | -1 | -1 leaves the current RNG state untouched. |
| `max_frames` | INT | 8 (0 to 256) | Maximum images/frames sent to the VLM. 0 ignores connected images. |
| `frame_stride` | INT | 1 (1 to 4096) | Stride used by the every_nth frame strategy. |
| `frame_strategy` | choice | evenly_spaced | How to sample image batches from Load Image or VHS nodes. |
| `resize_max_px` | INT | 768 (0 to 4096) | Downscale frames so the longest side is at most this many pixels. 0 disables resizing. |
| `resize_algorithm` | choice | lanczos | Resampling filter used when resize_max_px downscales images. |
| `memory_cleanup` | choice | off | Optionally clear cached DaSiWa LLM models before and/or after this node runs. |
| `images` *optional* | IMAGE |  | Native ComfyUI IMAGE input. Works with Load Image and VHS/image-sequence frame batches. |
| `text_input` *optional* | STRING |  | Connected text to analyze. |
| `h3_mode` *optional* | choice | T2VA | Mode for the PromptForge H3 preset; REF2VA uses the Director. |
| `h3_duration` *optional* | FLOAT | 10.0 (1.0 to 120.0) | Clip duration for the PromptForge H3 preset. |

**Outputs:** `response` (STRING), `info` (STRING)

</details>

### [DaSiWa Wildcard & Preset Prompt Builder](docs/wildcard_preset_prompt_builder.md)

Builds positive and negative prompts from an editable library.

<sub>Node ID `DaSiWa_WildcardPresetPromptBuilder` · Category `DaSiWa/Text`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `style` | choice | Booru |  |
| `seed` | INT | 0 |  |
| `token_budget` | INT | 200 (1 to 10000) |  |
| `selection_state` | STRING |  |  |
| `reroll` | INT | 0 |  |
| `auto_reroll` | BOOLEAN | False |  |
| `positive_input` *optional* | STRING |  |  |
| `negative_input` *optional* | STRING |  |  |
| `variables_json` *optional* | STRING |  |  |
| `variable_selections` *optional* | STRING |  |  |

**Outputs:** `positive_prompt` (STRING), `negative_prompt` (STRING)

</details>

### [DaSiWa Random String Picker](docs/random_string_picker.md)

Replaces every {A\|B\|C} with one random option.

<sub>Node ID `DaSiWa_RandomStringPicker` · Category `DaSiWa/Text`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `text` | STRING |  | Text input. Each {A\|B\|C} group is replaced with one random option. |

**Outputs:** `text` (STRING)

</details>

## LoRA, metadata and workflow

### [Advanced LoRA Loader](docs/advanced_lora_loader.md)

Stacks up to 10 LoRAs, with separate picture and sound strength for LTX-2.3.

<sub>Node ID `DaSiWa_LTX2LoraLoader` · Category `DaSiWa/loaders/lora`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `model` | MODEL |  | Base model that will receive the active LoRA stack. |
| `clip` | CLIP |  | CLIP/text encoder paired with the model; LoRA weights are applied when compatible. |
| `stack_data` | STRING |  | JSON-encoded LoRA slot data managed by the custom UI. Each slot stores on/off, LoRA file, master strength, video multiplier, and audio multiplier. |
| `model_type` | choice | Basic | Basic loads all LoRA tensors universally; LTX-2.3 enables video/audio separation. |
| `use_cache` *optional* | BOOLEAN | False | Activate caching of the loaded LoRA file + metadata. Off by default; when on, each unique LoRA file is read once instead of once per slot. |

**Outputs:** `MODEL` (MODEL), `CLIP` (CLIP)

</details>

### [DaSiWa Metadata Image Saver](docs/metadata_image_saver.md)

Saves PNG or WebP with metadata that Civitai reads.

<sub>Node ID `DaSiWa_MetadataImageSaver` · Category `DaSiWa/IO`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `filename_prefix` | STRING | DaSiWa_%date:yyyyMMdd%_%seed% | The name of the file. Placeholders: %seed%, %model%, %width%, %height%, %date%. |
| `file_format` | choice | webp | WebP (modern/small) or PNG (lossless/high compatibility). |
| `compression` | INT | 0 (0 to 100) | 0=Best Quality, 100=Max Compression. PNG maps 0-100 to level 0-9. WebP maps 0-100 to quality 100-0. |
| `save_output` | BOOLEAN | True | If False, images are saved to the temp folder for preview only. |
| `images` *optional* | IMAGE |  | The image(s) to save. When no image is received, the node skips saving without an error. |
| `metadata_config` *optional* | METADATA_CONFIG |  | Config bundle from DaSiWa Metadata Config. Values in this config override or fill saver metadata settings. |
| `extra_metadata` *optional* | EXTRA_METADATA |  | Optional custom key/value metadata bundle created by DaSiWa Create Extra Metadata. |

**Outputs:** `filename` (STRING), `metadata` (STRING)

</details>

### [DaSiWa Metadata Image Saver (Full)](docs/metadata_image_saver.md)

The same saver with every metadata input on the node.

<sub>Node ID `DaSiWa_MetadataImageSaverFull` · Category `DaSiWa/IO/Advanced`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `filename_prefix` | STRING | DaSiWa_%date:yyyyMMdd%_%seed% | The name of the file. Placeholders: %seed%, %model%, %width%, %height%, %date%. |
| `file_format` | choice | webp | WebP (modern/small) or PNG (lossless/high compatibility). |
| `compression` | INT | 0 (0 to 100) | 0=Best Quality, 100=Max Compression. PNG maps 0-100 to level 0-9. WebP maps 0-100 to quality 100-0. |
| `save_output` | BOOLEAN | True | If False, images are saved to the temp folder for preview only. |
| `images` *optional* | IMAGE |  | The image(s) to save. When no image is received, the node skips saving without an error. |
| `metadata_config` *optional* | METADATA_CONFIG |  | Config bundle from DaSiWa Metadata Config. Values in this config override or fill saver metadata settings. |
| `extra_metadata` *optional* | EXTRA_METADATA |  | Optional custom key/value metadata bundle created by DaSiWa Create Extra Metadata. |
| `save_workflow` *optional* | BOOLEAN | True | Include the ComfyUI workflow JSON so the saved image can be loaded back into ComfyUI. |
| `model_hash` *optional* | STRING |  | Optional model hash to embed in A1111/Civitai-style metadata. Leave empty to auto-detect from the model file when possible. |
| `node_positive` *optional* | CONDITIONING |  | Connect the positive conditioning or prompt path so the saver can auto-detect the positive prompt. |
| `node_negative` *optional* | CONDITIONING |  | Connect the negative conditioning or prompt path so the saver can auto-detect the negative prompt. |
| `node_model` *optional* | MODEL |  | Connect the model path so the saver can auto-detect checkpoint or diffusion model name and hash. |
| `node_latent` *optional* | LATENT |  | Connect the latent/sampler path so the saver can trace steps, CFG, sampler, scheduler, and seed. |
| `node_noise` *optional* | NOISE |  | Optional noise source used to auto-detect seed when it is separate from the sampler path. |
| `node_sigmas` *optional* | SIGMAS |  | Optional sigmas/scheduler source used to auto-detect steps and scheduler when they are separate. |
| `node_sampler` *optional* | SAMPLER |  | Optional sampler source used to auto-detect sampler name when it is separate from the latent path. |
| `text_positive` *optional* | STRING |  | Manual positive prompt override. Connect a string to force this exact prompt into saved metadata. |
| `text_negative` *optional* | STRING |  | Manual negative prompt override. Connect a string to force this exact negative prompt into saved metadata. |
| `text_steps` *optional* | INT | 0 (0 to 10000) | Manual steps override. Use 0 to prefer auto-detected steps when available. |
| `text_cfg` *optional* | FLOAT | 0.0 (0.0 to 100.0) | Manual CFG scale override. Use 0.0 to prefer auto-detected CFG when available. |
| `text_sampler` *optional* | choice |  | Manual sampler override. Leave blank to prefer auto-detected sampler when available. |
| `text_scheduler` *optional* | choice |  | Manual scheduler override. Leave blank to prefer auto-detected scheduler when available. |
| `text_seed` *optional* | INT | 0 | Manual seed override. Use 0 to prefer auto-detected seed when available. |
| `text_model` *optional* | STRING |  | Manual model filename override. Leave blank to prefer auto-detected model when available. |

**Outputs:** `filename` (STRING), `metadata` (STRING)

</details>

### [DaSiWa Metadata Config](docs/metadata_image_saver.md)

Collects metadata settings for the saver.

<sub>Node ID `DaSiWa_MetadataConfig` · Category `DaSiWa/IO`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `save_workflow` | BOOLEAN | True | Include the ComfyUI workflow JSON so the saved image can be loaded back into ComfyUI. |
| `model_hash` | STRING |  | Optional model hash to embed in A1111/Civitai-style metadata. Leave empty to auto-detect from the model file when possible. |
| `node_positive` *optional* | CONDITIONING |  | Connect the positive conditioning or prompt path so the saver can auto-detect the positive prompt. |
| `node_negative` *optional* | CONDITIONING |  | Connect the negative conditioning or prompt path so the saver can auto-detect the negative prompt. |
| `node_model` *optional* | MODEL |  | Connect the model path so the saver can auto-detect checkpoint or diffusion model name and hash. |
| `node_latent` *optional* | LATENT |  | Connect the latent/sampler path so the saver can trace steps, CFG, sampler, scheduler, and seed. |
| `node_noise` *optional* | NOISE |  | Optional noise source used to auto-detect seed when it is separate from the sampler path. |
| `node_sigmas` *optional* | SIGMAS |  | Optional sigmas/scheduler source used to auto-detect steps and scheduler when they are separate. |
| `node_sampler` *optional* | SAMPLER |  | Optional sampler source used to auto-detect sampler name when it is separate from the latent path. |
| `extra_metadata` *optional* | EXTRA_METADATA |  | Optional custom key/value metadata bundle created by DaSiWa Create Extra Metadata. |
| `text_positive` *optional* | STRING |  | Manual positive prompt override. Connect a string to force this exact prompt into saved metadata. |
| `text_negative` *optional* | STRING |  | Manual negative prompt override. Connect a string to force this exact negative prompt into saved metadata. |
| `text_steps` *optional* | INT | 0 (0 to 10000) | Manual steps override. Use 0 to prefer auto-detected steps when available. |
| `text_cfg` *optional* | FLOAT | 0.0 (0.0 to 100.0) | Manual CFG scale override. Use 0.0 to prefer auto-detected CFG when available. |
| `text_sampler` *optional* | choice |  | Manual sampler override. Leave blank to prefer auto-detected sampler when available. |
| `text_scheduler` *optional* | choice |  | Manual scheduler override. Leave blank to prefer auto-detected scheduler when available. |
| `text_seed` *optional* | INT | 0 | Manual seed override. Use 0 to prefer auto-detected seed when available. |
| `text_model` *optional* | STRING |  | Manual model filename override. Leave blank to prefer auto-detected model when available. |
| `save_output` *optional* | BOOLEAN |  | When connected, overrides whether files are saved to the output folder or temp preview folder. |

**Outputs:** `config` (METADATA_CONFIG)

</details>

### [DaSiWa Create Extra Metadata](docs/metadata_image_saver.md)

Adds your own metadata fields.

<sub>Node ID `DaSiWa_CreateExtraMetadata` · Category `DaSiWa/IO`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `key` | STRING | CustomField | The label for the custom metadata field. |
| `value` | STRING |  | The text content for the custom metadata field. |
| `extra_metadata` *optional* | EXTRA_METADATA |  | Link another metadata node to chain multiple custom fields. |

**Outputs:** `EXTRA_METADATA` (EXTRA_METADATA)

</details>

### [Seed Control](docs/seed_control.md)

Random or fixed 64-bit seed with a history of ten.

<sub>Node ID `DaSiWa_SeedControl` · Category `DaSiWa`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `seed` *optional* | INT | 0 | Optional external seed. When linked, the local controls are disabled and this value is passed through. |

**Outputs:** `seed` (INT), `noise` (NOISE)

</details>

### [DaSiWa Node Status Switch](docs/node_status_switch.md)

Mutes or bypasses connected nodes with one toggle.

<sub>Node ID `DaSiWa_NodeStatusSwitch` · Category `DaSiWa/utils`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `enabled` | BOOLEAN | True | Master toggle to activate or deactivate the switch. |
| `trigger_on` | choice | true → active | Define if the switch is active when the boolean is True or False. |
| `action` | choice | bypass | Choose whether to Mute (stop execution) or Bypass (pass through) targets. |

**Outputs:** `enabled_out` (BOOLEAN)

</details>

## MiniMax H3: Director

### [MiniMaxH3 Director](docs/minimax_h3_director.md)

Timeline, references, prompt, canvas and continuity settings for an H3 video with sound.

<sub>Node ID `DaSiWaMiniMaxH3Director` · Category `DaSiWa/MiniMax H3`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `mode` | choice | FL2VA |  |
| `prompt` | STRING |  |  |
| `width` | INT | 1344 (16 to 8192) |  |
| `height` | INT | 768 (16 to 8192) |  |
| `duration` | FLOAT | 5.0 (0.1 to 1000) | Seconds for a new take, or newly added seconds when Continuity is active (up to 15). Native H3 timing is rounded to its frame grid. |
| `ref_image_size` | choice | match |  |
| `frame_rate` | FLOAT | 24.0 (0.1 to 240.0) |  |
| `fl2va_model` *optional* | MODEL |  |  |
| `ref2va_model` *optional* | MODEL |  |  |
| `external_width_overwrite` *optional* | INT |  |  |
| `external_height_overwrite` *optional* | INT |  |  |
| `external_prompt_overwrite` *optional* | STRING |  |  |

**Outputs:** `guide` (MINIMAX_H3_DIRECTOR_GUIDE), `duration` (INT), `positive_prompt` (STRING), `width` (INT), `height` (INT), `model` (MODEL), `fl2va_requested` (BOOLEAN), `inpaint_requested` (BOOLEAN), `frame_rate` (FLOAT)

</details>

### [MiniMaxH3 Director Guide](docs/minimax_h3_director.md)

Checks the Director's guide and calls ComfyUI's native H3 nodes.

<sub>Node ID `MiniMaxH3DirectorGuide` · Category `DaSiWa/MiniMax H3`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `clip` | CLIP |  |  |
| `vae` | VAE |  |  |
| `guide` | MINIMAX_H3_DIRECTOR_GUIDE |  |  |
| `audio_vae` *optional* | VAE |  |  |

**Outputs:** `positive` (CONDITIONING), `latent` (LATENT), `continuity_context` (DF_H3_CONTINUITY_CONTEXT)

</details>

### [MiniMaxH3 Create RefMod](docs/minimax_h3_director.md)

Saves selected media as a reusable RefMod.

<sub>Node ID `DaSiWaH3RefModExport` · Category `DaSiWa/MiniMax H3`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `timeline_data` | STRING |  | Selected Director snapshot, including disabled/hidden references. |
| `request_id` | STRING |  | Unique export request ID to prevent cached button results. |
| `name` | STRING |  | Safe basename without paths; empty generates a unique director name. Never overwrites. |
| `description` | STRING |  | Descriptive bundle metadata, not a training instruction. |
| `concept_type` | choice |  | Metadata label: general, identity, style, motion, or audio; does not alter encoding. |
| `vae` *optional* | VAE |  | MiniMax H3 video VAE, required for raw images/video. |
| `audio_vae` *optional* | VAE |  | MiniMax H3 audio VAE, required for raw audio or selected video sound. |

**Outputs:** `refmod_name` (STRING)

</details>

## MiniMax H3: Continuity and clips

### [MiniMaxH3 Continuity • Append & Stage](docs/h3_continuity.md)

Joins the pinned source latent with the new sample and stages it as a checkpoint.

<sub>Node ID `DaSiWaH3ContinuityAppend` · Category `DaSiWa/MiniMax H3`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `sampled` | LATENT |  |  |
| `context` | DF_H3_CONTINUITY_CONTEXT |  |  |

**Outputs:** `cumulative_latent` (LATENT), `ticket` (DF_H3_CONTINUITY_TICKET)

</details>

### [MiniMaxH3 Continuity • Publish Export](docs/h3_continuity.md)

Checks the exported video and marks its checkpoint ready.

<sub>Node ID `DaSiWaH3ContinuityPublish` · Category `DaSiWa/MiniMax H3`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `filename` | STRING |  |  |
| `ticket` | DF_H3_CONTINUITY_TICKET |  |  |

**Outputs:** `status` (STRING)

</details>

### [MiniMaxH3 Continuity • Segment Prepare](docs/h3_continuity.md)

Prepares only the new segment for rendering and stores it as a small delta.

<sub>Node ID `DaSiWaH3ContinuitySegmentPrepare` · Category `DaSiWa/MiniMax H3`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `sampled` | LATENT |  | Source-resolution H3 sampler output; hidden sampled overlap is discarded, not rendered. |
| `context` | DF_H3_CONTINUITY_CONTEXT |  | This sampler’s Director Guide continuity_context. Works in both Director output modes: Full timeline behaves like Append & Stage, New segment only renders the bounded segment. |

**Outputs:** `render_latent` (LATENT), `segment_context` (DF_H3_CONTINUITY_CONTEXT), `ticket` (DF_H3_CONTINUITY_TICKET)

</details>

### [MiniMaxH3 Continuity • Segment Decode](docs/h3_continuity.md)

Decodes only the new visible frames and their sound.

<sub>Node ID `DaSiWaH3ContinuitySegmentDecode` · Category `DaSiWa/MiniMax H3`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `latent` | LATENT |  | Segment Prepare.render_latent, optionally spatially upscaled; do not connect the raw sampler or stored delta. |
| `vae` | VAE |  | Native MiniMax H3 video VAE. Other temporal layouts are rejected. |
| `audio_vae` | VAE |  | Native MiniMax H3 32 kHz audio VAE. In New segment only, audio is cropped at cumulative sample boundaries without whole-clip loudness normalization; Full timeline decodes exactly like VAE Decode Audio. |
| `context` | DF_H3_CONTINUITY_CONTEXT |  | The matching Segment Prepare.segment_context; retain it unchanged through optional Upscale. |

**Outputs:** `images` (IMAGE), `audio` (AUDIO)

</details>

### [MiniMaxH3 Anchor Protection](docs/h3_continuity.md)

Masks the previous clip's tail into the new target and holds the chain's first frame.

<sub>Node ID `DaSiWaH3AnchorProtection` · Category `DaSiWa/MiniMax H3`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `latent` | LATENT |  | Fresh continuation target from MiniMaxH3 Director Guide. |
| `context` | DF_H3_CONTINUITY_CONTEXT |  |  |
| `drop_last` | INT | 17 (0 to 68) | Frames at the end of the held overlap left free for the model to remake (17n). Lowered when fewer than 22 held frames would stay. |
| `context_noise` | FLOAT | 1.0 (0.0 to 1.0) | Noise on the first held frame, fading to 0 at the join. 0 = off. |
| `context_noise_fade` | choice | linear |  |
| `placement` *optional* | choice | keystone front | keystone front: anchor frame 0 into latent 0. keystone front + capstone back: also show the model the anchor's last single-frame latent behind the clip, from step 5 on. Needs MiniMaxH3 Keystone Attention. |

**Outputs:** `av_latent` (LATENT)

</details>

### [MiniMaxH3 Keystone Attention](docs/h3_continuity.md)

Moves attention between that first frame and the carried frames.

<sub>Node ID `DaSiWaH3KeystoneAttention` · Category `DaSiWa/MiniMax H3`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `model` | MODEL |  | The model, after your other model patches (right before the guider). |
| `latent` | LATENT |  | DaSiWaH3AnchorProtection's av_latent output. Tells this node which latents are the keystone (and capstone) and whether degradation protection is on. Only read: the latent still goes from Keystone to the sampler as before. |
| `balance` | FLOAT | 10.0 (0.0 to 100000.0) | A weight on the keystone. 20 = each keystone token counts 20 times as much as it normally would when attention is shared out. 1 = off. context slice: shares out only between the keystone and the carried frames, so 20 ends up as about 4x the keystone's normal attention (tops out around 6x). whole pie: shares out with everything, so 20 ends up as about 8x (no limit). Measured on the lighting blocks; varies by scene. The console shows the exact amount for your shot when sampling starts. |
| `block_mode` | choice | lighting blocks | lighting blocks = the 13 blocks found to carry brightness (31-33, 36-44, 47). custom blocks = type your own below. |
| `blocks` | STRING | 31-33, 36-44, 47 | Which transformer blocks (0-49) to apply it in, for custom blocks. Ranges and single numbers, commas between: 31-33, 36-44, 47 or 31,32,33. Spaces don't matter. |
| `head_chunks` | INT | 0 (0 to 64) | How many pieces this node's attention is done in. More pieces = less memory, a little slower. Same result either way. Only applies to the blocks chosen above (the keystone attention blocks). Every other block keeps its normal settings. 0 = auto: follows Kijai's Low VRAM head_chunks if it's set, otherwise 4. Out of memory in this node? Raise it (try 8, then 14). |
| `enabled` | BOOLEAN | True |  |
| `take_from` | choice | context slice | Who gives up attention so the keystone can pull harder. context slice (default, recommended): only the carried frames give it up; the prompt, references, audio and new frames keep their exact share. Holds the keystone's look best, at the cost of a slight sampling slowdown (about 5-10%). whole pie: everything gives up a little. Close to no speed cost on any attention, but holds the keystone's look less well. |

**Outputs:** `MODEL` (MODEL)

</details>

### [MiniMaxH3 • Join Clips](docs/h3_continuity.md)

Joins Continuity exports or uploaded videos into one file.

<sub>Node ID `DaSiWaH3ClipAssemble` · Category `DaSiWa/MiniMax H3/Continuity`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `assembly_data` | STRING |  | Ordered uploaded media or checkpoint chain JSON. No AI repair. Matching 24-fps SDR canvases only; video/audio are re-encoded. |
| `filename_prefix` | STRING | H3_Joined | New unique MP4 in ComfyUI output; 1–80 letters, numbers, underscores or hyphens. Existing files are never replaced. |

**Outputs:** `filename` (STRING)

</details>

### [MiniMaxH3 • Transition Guide](docs/h3_continuity.md)

Plans an H3 transition between two clips.

<sub>Node ID `DaSiWaH3TransitionGuide` · Category `DaSiWa/MiniMax H3/Continuity`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `clip` | CLIP |  |  |
| `vae` | VAE |  | Native MiniMax H3 video VAE; encodes both edge clips as guides. |
| `guide` | MINIMAX_H3_DIRECTOR_GUIDE |  | Director settings: mode, canvas and references. Its prompt and Continuity are replaced for the transition. |
| `transition_data` | STRING |  | Set by Director → Join clips. Two uploaded clips, context frames per side, bridge length and optional description. |
| `audio_vae` | VAE |  | Native MiniMax H3 audio VAE; encodes both edge soundtracks as guides. |

**Outputs:** `positive` (CONDITIONING), `latent` (LATENT), `transition` (DF_H3_TRANSITION)

</details>

### [MiniMaxH3 • Transition Render](docs/h3_continuity.md)

Decodes a sampled transition.

<sub>Node ID `DaSiWaH3TransitionRender` · Category `DaSiWa/MiniMax H3/Continuity`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `latent` | LATENT |  | Sampler output for the Transition Guide window. |
| `vae` | VAE |  | Native MiniMax H3 video VAE. |
| `audio_vae` | VAE |  | Native MiniMax H3 32 kHz audio VAE. |
| `transition` | DF_H3_TRANSITION |  | Transition Guide plan for this window. |

**Outputs:** `filename` (STRING)

</details>

## MiniMax H3: Quality and speed

### [MiniMaxH3 Enhanced Upscale](docs/minimax_h3_tiled_upscale.md)

Upscales a finished H3 latent and refines it in tiles, with the original sound kept.

<sub>Node ID `DaSiWaH3TiledUpscale` · Category `DaSiWa/MiniMax H3`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `model` | MODEL |  |  |
| `conditioning` | CONDITIONING |  |  |
| `latent` | LATENT |  |  |
| `scale` | FLOAT | 2.0 (1.0 to 8.0) |  |
| `upscale_model` | choice |  |  |
| `steps` | INT | 1 (1 to 100) |  |
| `denoise` | FLOAT | 0.2 (0.0 to 1.0) |  |
| `seed` | INT | 0 |  |
| `director_guide` *optional* | MINIMAX_H3_DIRECTOR_GUIDE |  |  |
| `vae` *optional* | VAE |  |  |
| `start_image` *optional* | IMAGE |  |  |
| `negative` *optional* | CONDITIONING |  |  |
| `cfg` *optional* | FLOAT | 1.0 (0 to 20) |  |
| `sampler_name` *optional* | choice | euler |  |
| `scheduler` *optional* | choice | simple |  |
| `memory_budget_mb` *optional* | INT | 0 (0 to 131072) | 0: automatic device-memory estimate. Nonzero caps the planning budget; not a hard allocator limit. |
| `sampler` *optional* | SAMPLER |  |  |
| `noise` *optional* | NOISE |  |  |
| `continuity_context` *optional* | DF_H3_CONTINUITY_CONTEXT |  |  |
| `upscale_precision` *optional* | choice | auto | Learned latent-upscaler compute precision only. Auto uses ComfyUI device/backend policy. Does not change the incoming diffusion model or VAE. Interpolation does not use this setting. |
| `continuity_soft_refine` *optional* | BOOLEAN | False | Active Continuity only: smoothly introduce video refinement over the source-tail overlap. Not RGB color matching. |
| `continuity_mask_strength` *optional* | FLOAT | 1.0 (0.0 to 1.0) | 0: original hard mask. 1: full smoothstep ramp over the existing Continuity overlap. Ignored unless soft refine is enabled and Continuity is active. |
| `spatial_tiling` *optional* | BOOLEAN | True | Allow automatic spatial tiling for diffusion. A single full-canvas tile uses native sampling without a tiled wrapper. Off always uses the full canvas. Independent of memory-budget enforcement. |
| `temporal_chunking` *optional* | BOOLEAN | True | Allow automatic temporal windows for learned upscale and diffusion, up to 30 latent tokens per planned window. Short videos may use one window. Off processes the complete video. Independent of memory-budget enforcement. |
| `spike_guard` *optional* | BOOLEAN | False | Optional correction for unusually strong local latent deviations introduced by learned upscaling, which may appear as blown-out or discolored patches after decoding. Compares the upscaled result with the source and gently corrects detected regions before diffusion refinement. Experimental and default off: may suppress real detail. Evaluated signature is specific to 3d_conv_v1; other checkpoints are not validated. Ignored for interpolation. |
| `guard_sensitivity` *optional* | FLOAT | 4.3 (1.5 to 12.0) | Detection threshold, not correction strength. Lower values detect more regions and increase the risk of correcting real detail; higher values target only stronger outliers. Default 4.3. Ignored when Spike Guard is off, interpolation is selected, or strength is 0. |
| `guard_strength` *optional* | FLOAT | 1.0 (0.0 to 1.0) | How strongly detected regions are corrected toward the source-consistent low-resolution signal, with soft edges. 0 leaves the latent unchanged and skips guard allocations; 1 applies the full correction. Does not control the detection threshold. Ignored when Spike Guard is off or interpolation is selected. |
| `guard_mode` *optional* | choice | burn_direction | burn_direction (default): detect outliers matching one known 24-channel latent artifact pattern. Direction means the sign of that channel pattern, not a direction in the image or a brightness threshold. both: also detect the opposite sign of the same pattern, not all artifact types; broader detection can correct legitimate detail. Ignored when Spike Guard is off, interpolation is selected, or strength is 0. |
| `enforce_memory_budget` *optional* | BOOLEAN | True | On: enforce the estimated diffusion budget with the selected memory reserve. Off: skip estimated budget rejection; you are responsible for actual OOM risk. Spatial/temporal planning, ComfyUI memory management and host RAM/spike guard checks remain active. |
| `memory_reserve_pct` *optional* | FLOAT | 5.0 (0.0 to 100.0) | Workspace reserve after device and model reservations. Default 5% is aggressive, not a VRAM guarantee. 0% still enforces explicit estimated costs; 100% leaves no refinement budget. Ignored when Memory Planning is off. |
| `upscale_sharpness` *optional* | INT | 1 (1 to 6) | Sharpness tier of the 2D learned upscaler (2d_conv_v1): 1 = most faithful (default, lowest error), 6 = sharpest with slightly more color shift. Ignored by the 3D upscaler and interpolation, which have no tiers. |
| `temporal_join` *optional* | choice | crossfade | How refinement windows after the first continue from the previous one (only with more than one temporal window). crossfade (default, previous behaviour): the next window gets the previous window's overlap token as an anchor keyframe and the overlap is crossfaded. prefix: the previous window's finished overlap tokens start the next window frozen (denoise mask 0), so the hand-off is exact, nothing is crossfaded and no anchor-keyframe tokens are added (less memory). |
| `tile_references` *optional* | choice | full | With spatial tiles: what each tile sees of Reference to Video blocks. full (default): every reference, uncropped (character, product or style references). crop_video: reference videos are cropped to the tile, so each tile follows its own part of the plate and attends to a tile-sized share of its tokens (video edits). crop_all: reference images are cropped too (only when the picture is a frame of this shot). Audio references are never cropped. |
| `tile_memory_estimate` *optional* | BOOLEAN | True | With spatial tiles: size ComfyUI's pre-sampling memory reservation for one tile instead of the whole frame, so the model is not offloaded for memory a tiled step never uses (a 4K window is otherwise estimated at ~100 GB). Changes model residency only, never the result. Turn off only to compare or diagnose out-of-memory errors. |
| `weight_residency` *optional* | choice | auto | With the tile memory estimate: how much of the model stays on the GPU while tiles are refined. auto (default): keep the whole model loaded when it fits beside one tile's working memory, otherwise stream it from RAM with almost nothing resident (a partly loaded model was not faster on a compute-bound card, and streaming uses less VRAM). keep: load as much as fits. stream: always keep as little as possible loaded. Never changes the result. |
| `max_resident_gb` *optional* | FLOAT | 0.0 (0.0 to 1024.0) | With the tile memory estimate, auto/keep: cap the model weights kept on the GPU, for example to leave room for other programs. 0 (default) = no cap. Ignored by stream. |

**Outputs:** `latent` (LATENT), `plan` (STRING)

</details>

### [MiniMaxH3 • Hi-Res Regenerate](docs/minimax_h3_tiled_upscale.md#hi-res-regenerate-preset)

Regenerates a draft at 1080P, 2K or 4K with the Open-H3-Regenerate-2K recipe.

<sub>Node ID `DaSiWaH3HiResRegenerate` · Category `DaSiWa/MiniMax H3`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `model` | MODEL |  | Native MiniMax H3 model without Turbo/Sharp LoRAs. |
| `conditioning` | CONDITIONING |  | Positive H3 conditioning for refinement. CFG is fixed at 1; no negative conditioning is needed. |
| `latent` | LATENT |  | Completed native H3 packed video+audio latent. Original audio passes through unchanged. |
| `lora_name` | choice |  | Open-H3-Regenerate-2K LoRA converted to native H3 keys (exact or SVD). |
| `strength` | FLOAT | 1.0 (0.0 to 2.0) | Refiner LoRA strength, default 1 as in the reference recipe. Zero disables the LoRA, not diffusion refinement; use denoise to control refinement. |
| `upscale_model` | choice |  | Learned latent upscaler from latent_upscale_models. Prefers 3D, then 2D when installed; interpolation uses no learned checkpoint and differs from the reference recipe. Ignored for target Original. |
| `target` | choice | 2K | 1080P/4K are computed at 1088/2176 rows like the reference; crop after decode if needed. Near-16:9 drafts get the exact 16:9 grid, other aspects keep their aspect at this short side. Original regenerates at the input draft resolution without resizing or loading an upscaler. |
| `seed` | INT | 0 | Refinement noise seed. A connected noise input supplies the noise instead. |
| `director_guide` *optional* | MINIMAX_H3_DIRECTOR_GUIDE |  | Optional matching Director Guide for endpoint re-encoding at the target size; also connect the H3 video VAE. |
| `vae` *optional* | VAE |  | H3 video VAE for optional endpoint image re-encoding, not the audio VAE. |
| `start_image` *optional* | IMAGE |  | Optional explicit first-frame image for target-size re-encoding; requires the H3 video VAE. |
| `noise` *optional* | NOISE |  | Optional ComfyUI noise source replacing the seed-generated refinement noise. |
| `continuity_context` *optional* | DF_H3_CONTINUITY_CONTEXT |  | Matching continuity context: Append & Stage context, or Segment Prepare.segment_context in New segment only mode (render_latent → this node → Segment Decode). Protects the old prefix from diffusion refinement. |
| `spatial_tiling` *optional* | BOOLEAN | True | Allow automatic spatial tiling. Off samples the full canvas like the reference (more VRAM). |
| `temporal_chunking` *optional* | BOOLEAN | True | Allow automatic temporal windows (up to 30 latent tokens each). Every window runs the complete refinement schedule, so a long video shows the same steps once per window. Off refines the whole video in one window like the reference (more VRAM). |
| `denoise` *optional* | FLOAT | 1.0 (0.0 to 1.0) | Refinement denoise, independent of LoRA strength. 1 keeps the published three-step schedule; lower values take its tail with native SplitSigmasDenoise rounding. 0 (or zero retained steps) skips diffusion, not latent upscaling. Original audio is unchanged. |
| `upscale_sharpness` *optional* | INT | 1 (1 to 6) | 2D learned upscaler tier: 1 = most faithful (default), 6 = sharpest with slightly more color shift. Ignored by the 3D upscaler, interpolation and target Original (no upscale). |
| `temporal_join` *optional* | choice | crossfade | How refinement windows after the first continue from the previous one (only with more than one temporal window). crossfade (default, previous behaviour): the next window gets the previous window's overlap token as an anchor keyframe and the overlap is crossfaded. prefix: the previous window's finished overlap tokens start the next window frozen (denoise mask 0), so the hand-off is exact, nothing is crossfaded and no anchor-keyframe tokens are added (less memory). |
| `tile_references` *optional* | choice | full | With spatial tiles: what each tile sees of Reference to Video blocks. full (default): every reference, uncropped (character, product or style references). crop_video: reference videos are cropped to the tile, so each tile follows its own part of the plate and attends to a tile-sized share of its tokens (video edits). crop_all: reference images are cropped too (only when the picture is a frame of this shot). Audio references are never cropped. |
| `tile_memory_estimate` *optional* | BOOLEAN | True | With spatial tiles: size ComfyUI's pre-sampling memory reservation for one tile instead of the whole frame, so the model is not offloaded for memory a tiled step never uses (a 4K window is otherwise estimated at ~100 GB). Changes model residency only, never the result. Turn off only to compare or diagnose out-of-memory errors. |
| `weight_residency` *optional* | choice | auto | With the tile memory estimate: how much of the model stays on the GPU while tiles are refined. auto (default): keep the whole model loaded when it fits beside one tile's working memory, otherwise stream it from RAM with almost nothing resident (a partly loaded model was not faster on a compute-bound card, and streaming uses less VRAM). keep: load as much as fits. stream: always keep as little as possible loaded. Never changes the result. |
| `max_resident_gb` *optional* | FLOAT | 0.0 (0.0 to 1024.0) | With the tile memory estimate, auto/keep: cap the model weights kept on the GPU, for example to leave room for other programs. 0 (default) = no cap. Ignored by stream. |
| `refine_start` *optional* | FLOAT | 0.6 (0.0 to 0.909375) | Noise level the refinement starts from: two Euler steps on the official Open-H3 two-step shape (0.70 = that schedule exactly). Higher adds detail and moves the composition: measured sweet spot 0.70, changes from 0.75, invented content at the published 0.909. Default 0.6. 0 uses Upscale Refine Strength (published 3-step schedule tail); the maximum runs the full published 3-step schedule. |

**Outputs:** `latent` (LATENT), `plan` (STRING)

</details>

### [MiniMaxH3 Cache](docs/minimax_h3_cache.md)

Skips repeated transformer work. Approximate: higher thresholds trade fidelity for speed.

<sub>Node ID `MiniMaxH3Cache` · Category `DaSiWa/MiniMax H3`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `model` | MODEL |  |  |
| `reuse_threshold` | FLOAT | 0.05 (0.0 to 1.0) |  |
| `start_percent` | FLOAT | 0.15 (0.0 to 1.0) |  |
| `end_percent` | FLOAT | 0.9 (0.0 to 1.0) |  |
| `max_steps` | INT | 2 (1 to 10) |  |
| `device` | choice | auto |  |
| `verbose` | BOOLEAN | False |  |

**Outputs:** `MODEL` (MODEL)

</details>

### [MiniMaxH3 • De-rope Prepare](docs/minimax_h3_derope.md)

Finds fast motion and slows those frames for a second pass.

<sub>Node ID `DaSiWaH3DeropePrepare` · Category `DaSiWa/MiniMax H3`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `images` | IMAGE |  | decoded baseline frames |
| `samples` | LATENT |  | baseline H3 latent the frames were decoded from |
| `vae` | VAE |  |  |
| `preset` | choice | balanced | balanced: q 0.75 x4; max quality: q 0.70 x4 (wider spans); economy: q 0.85 x3 (cheaper) |
| `frame_rate` | FLOAT | 24.0 (1.0 to 120.0) |  |
| `audio` *optional* | AUDIO |  | baseline audio; seeds pass 2 so dialogue keeps its timing |
| `audio_vae` *optional* | VAE |  |  |
| `conditioning` *optional* | CONDITIONING |  | generation conditioning; its keyframes are moved onto the slowed clock |
| `keep_keyframes` *optional* | BOOLEAN | True | off for continuations: their keyframes index the sampled clip, not these frames, so pass 2 runs without them (the init carries their content) |

**Outputs:** `latent` (LATENT), `hold_map` (STRING), `report` (STRING), `conditioning` (CONDITIONING)

</details>

### [MiniMaxH3 • De-rope Recover](docs/minimax_h3_derope.md)

Returns the second pass to the original timing.

<sub>Node ID `DaSiWaH3DeropeRecover` · Category `DaSiWa/MiniMax H3`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `images` | IMAGE |  |  |
| `hold_map` | STRING |  |  |
| `baseline` *optional* | IMAGE |  |  |
| `keep_background` *optional* | BOOLEAN | False | Preserve static baseline detail; motion/changed regions use de-rope. Broad motion uses the complete second pass. Off is exact legacy recovery. |

**Outputs:** `IMAGE` (IMAGE)

</details>

## Mimics

### [Mimic • Mark People & Objects](docs/mimics.md)

Follows exactly the people or objects you mark on the first frame.

<sub>Node ID `DaSiWaMimicMarks` · Category `DaSiWa/Mimic`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `sam_model` | MODEL |  | SAM 3.1 from Load Checkpoint. |
| `images` | IMAGE |  | The video frames; only the first one is looked at. |
| `marks` | STRING |  | One entry per person or object on the first frame. points: [x, y, 1] lies on it, [x, y, 0] does not belong to it; fractions of the picture. |
| `person` *optional* | CONDITIONING |  | SAM text prompt person:16. With it one dot selects the whole person. |

**Outputs:** `initial_mask` (MASK), `people` (INT), `preview` (IMAGE)

</details>

### [Mimic • Remove Background](docs/mimics.md)

Keeps what stands out and removes the background.

<sub>Node ID `DaSiWaMimicForeground` · Category `DaSiWa/Mimic`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `background_model` | BACKGROUND_REMOVAL |  | BiRefNet from Load Background Removal Model. |
| `images` | IMAGE |  | The video frames. |
| `marks` | STRING |  | Corrections on the first frame, [] for none: {"kind": "remove", "points": [[0.8, 0.2, 1]]} leaves a thing out, "keep" adds one. Dots as in Mimic Mark People & Objects. |
| `sam_model` *optional* | MODEL |  | SAM 3.1 from Load Checkpoint; only needed with marks or complete_people. |
| `person` *optional* | CONDITIONING |  | SAM text prompt person:16. With it one dot selects a whole person. |
| `complete_people` *optional* | BOOLEAN | False | Brings back heads, arms and legs that drop out behind something bright or fast, and removes flashes of up to three frames. Needs sam_model and person; about 0.15 s per frame. |

**Outputs:** `mask` (MASK), `preview` (IMAGE)

</details>

### [Mimic • Clay Figures](docs/mimics.md)

Turns filmed people into plain grey figures.

<sub>Node ID `DaSiWaMimicClay` · Category `DaSiWa/Mimic`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `normals` | IMAGE |  | Normal map of the video from Render MoGe Geometry, output normal_opengl. |
| `soften` | INT | 1 (0 to 16) | Blurs folds and faces, so that less of the look is copied. 0 = as filmed; 6 with detail 0 = a smooth figure. |
| `track_data` *optional* | SAM3_TRACK_DATA |  | The people from SAM3 Video Track over the same frames: each gets another grey. |
| `mask` *optional* | MASK |  | Instead of track_data: everything to show in one grey, from Mimic Remove Background. |
| `depth` *optional* | IMAGE |  | With mask: Render MoGe Geometry, output depth. Nearer things get a paler grey, so people who touch stay apart. |
| `detail` *optional* | FLOAT | 0.55 (0.0 to 1.0) | Emphasises faces, hands and folds, so that the model can tell front from back. 0 = plain light. |

**Outputs:** `figures` (IMAGE), `people` (INT)

</details>

### [Mimic • Save](docs/mimics.md)

Stores the movement as a RefMod.

<sub>Node ID `DaSiWaMimicSave` · Category `DaSiWa/Mimic`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `figures` | IMAGE |  | The grey figures at 24 fps: Mimic Clay Figures, Render 3D Body Pose or your own render. 0.2 to 15 seconds. |
| `vae` | VAE |  | The MiniMax H3 video VAE. |
| `name` | STRING |  | Name of the movement; the file becomes models/refmods/&lt;name&gt;_mimic_&lt;type&gt;_refmod.safetensors. Never overwrites. |
| `movement` | STRING |  | The movement in one or two sentences. It is stored with the file as the instruction for the model. |
| `size` | choice | Full | Full follows best (about 8,100 tokens for 5 s of a 16:9 clip). Light needs half of that and follows a little less closely. |
| `people` | INT | 1 (1 to 8) | How many figures the clip shows. |
| `style` *optional* | choice | clay | How the figures were made. It is part of the file name and decides how the greys are called: clay (Mimic Clay Figures), body (Render 3D Body Pose), all (everything but the background), custom (your own render). |
| `who` *optional* | STRING |  | Optional: who or what each figure is, one per line, in the order they were marked. It goes into the instruction. |

**Outputs:** `mimic_name` (STRING)

</details>

### [Mimic • Load](docs/mimics.md)

Reads the clip and its instruction out of a Mimic.

<sub>Node ID `DaSiWaMimicLoad` · Category `DaSiWa/Mimic`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `mimic` | choice |  | Mimics in models/refmods. |

**Outputs:** `figures` (IMAGE), `instruction` (STRING), `fps` (FLOAT), `people` (INT)

</details>

## LTX 2.x: Director

### [DaSiWa LTX Director](docs/ltx_director.md)

Timeline with prompts per segment, guide images, motion video and sound.

<sub>Node ID `DaSiWaLTXDirector` · Category `DaSiWa/LTX Director`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `model` | MODEL |  |  |
| `clip` | CLIP |  |  |
| `start_second` | FLOAT | 0.0 (0.0 to 1000.0) | Start time in seconds of the timeline generation. |
| `end_second` | FLOAT | 5.0 (0.0 to 1000.0) | End time in seconds of the timeline generation. |
| `duration_seconds` | FLOAT | 5.0 (0.1 to 1000.0) | Total timeline duration in seconds (computed/synced from frames). |
| `start_frame` | INT | 0 (0 to 10000) | Start frame of the timeline generation. |
| `end_frame` | INT | 120 (1 to 10000) | End frame of the timeline generation. |
| `duration_frames` | INT | 120 (1 to 10000) | Total timeline length in pixel-space frames. Used by the editor for visual scale only. |
| `timeline_data` | STRING |  | JSON state of the timeline editor (auto-managed; do not edit by hand). |
| `local_prompts` | STRING |  | Auto-populated from the timeline editor. |
| `segment_lengths` | STRING |  | Auto-populated from the timeline editor (pixel-space frame counts). |
| `epsilon` | FLOAT | 0.001 (0.0001 to 0.99) | Penalty decay parameter. Values below ~0.1 all produce sharp boundaries (paper default 0.001). For softer transitions, try 0.5 or higher. |
| `guide_strength` | STRING |  | Auto-populated from the timeline editor (comma-separated guide strengths for image segments). |
| `audio_vae` *optional* | VAE |  | Optional. Connect an Audio VAE to generate audio latents. |
| `optional_latent` *optional* | LATENT |  | Optional. Connect a latent to override the auto-generated one. |
| `global_prompt` *optional* | STRING |  | Conditions the entire video. Anchors persistent characters, objects, and scene context. |
| `use_custom_audio` *optional* | BOOLEAN | False | Toggle between using timeline audio (ON) and generating audio from scratch (OFF). |
| `use_custom_motion` *optional* | BOOLEAN | True | Toggle between using timeline motion guidance (ON) and ignoring motion video segments (OFF). |
| `inpaint_audio` *optional* | BOOLEAN | True | Toggle whether empty gaps in the audio track are inpainted with generated audio. |
| `frame_rate` *optional* | FLOAT | 24 (1 to 240) | Frames per second — only affects how time is displayed in the timeline editor when time_units is set to 'seconds'. |
| `display_mode` *optional* | choice | seconds | Display the ruler, segment ranges, length input, and total in frames or seconds. Internal storage is always pixel-space frames. |
| `custom_width` *optional* | INT | 0 (0 to 8192) | Target output width for all image segments. Set to 0 to use the original image width. |
| `custom_height` *optional* | INT | 0 (0 to 8192) | Target output height for all image segments. Set to 0 to use the original image height. |
| `resize_method` *optional* | choice | maintain aspect ratio | How to resize image segments to fit the target dimensions. |
| `divisible_by` *optional* | INT | 32 (1 to 256) | Snap the final output image dimensions to be divisible by this number (e.g. 32 for LTX). |
| `img_compression` *optional* | INT | 18 (0 to 100) | H.264 CRF compression to apply to each guide image. 0 = no compression, higher = more artefacts. |
| `override_audio` *optional* | BOOLEAN | False | Use the audio from the IC-LoRA video instead of using the audio track. |

**Outputs:** `model` (MODEL), `positive` (CONDITIONING), `video_latent` (LATENT), `audio_latent` (LATENT), `guide_data` (GUIDE_DATA), `motion_guide_data` (MOTION_GUIDE_DATA), `frame_rate` (FLOAT), `combined_audio` (AUDIO)

</details>

### [DaSiWa LTX Director Guide](docs/ltx_director.md)

Applies the timeline's guides to conditioning and latent.

<sub>Node ID `DaSiWaLTXDirectorGuide` · Category `DaSiWa/LTX Director`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `positive` | CONDITIONING |  | Positive conditioning to add guide keyframe info to. |
| `negative` | CONDITIONING |  | Negative conditioning to add guide keyframe info to. |
| `vae` | VAE |  | Video VAE used to encode the guide images. |
| `latent` | LATENT |  | Video latent — guides are inserted into this latent. |
| `guide_data` | GUIDE_DATA |  | Guide data produced by Prompt Relay Encode (Timeline). |
| `motion_guide_data` *optional* | MOTION_GUIDE_DATA |  | Connect motion guide data from the timeline node to use IC-LoRA video guidance. |
| `model` *optional* | MODEL |  | Connect model if using IC-LoRA for motion guidance. |
| `ic_lora_name` *optional* | choice | None | Select the IC-LoRA model to use for motion guidance. |
| `ic_lora_strength` *optional* | FLOAT | 1.0 (-100.0 to 100.0) |  |
| `scale_by` *optional* | FLOAT | 1.0 (0.01 to 8.0) | Scale the latent by this factor. |
| `upscale_method` *optional* | choice | bicubic | Method used to upscale/downscale the latent. |
| `image_attention_strength` *optional* | FLOAT | 1.0 (0.0 to 1.0) |  |
| `crop` *optional* | choice | center |  |
| `auto_snap_ic_grid` *optional* | BOOLEAN | True |  |
| `use_tiled_encode` *optional* | BOOLEAN | False |  |
| `tile_size` *optional* | INT | 256 (64 to 512) |  |
| `tile_overlap` *optional* | INT | 64 (16 to 256) |  |
| `retake_mode` *optional* | BOOLEAN | False | Force Retake Mode. If false, it will still auto-detect Retake Mode from the timeline data. |

**Outputs:** `positive` (CONDITIONING), `negative` (CONDITIONING), `latent` (LATENT), `model` (MODEL), `latent_downscale_factor` (FLOAT)

</details>

### [DaSiWa LTX Director Crop Guides](docs/ltx_director.md)

Removes the guide frames after sampling.

<sub>Node ID `DaSiWaLTXDirectorCropGuides` · Category `DaSiWa/LTX Director`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `positive` | CONDITIONING |  |  |
| `negative` | CONDITIONING |  |  |
| `latent` | LATENT |  |  |

**Outputs:** `positive` (CONDITIONING), `negative` (CONDITIONING), `latent` (LATENT)

</details>

## LTX 2.x: Continuity

### [LTX Continuity • Prepare](docs/ltx_continuity.md)

Pins the last frames and sound of a saved take before sampling.

<sub>Node ID `DaSiWaLTXContinuityPrepare` · Category `DaSiWa/LTX Continuity`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `positive` | CONDITIONING |  |  |
| `negative` | CONDITIONING |  |  |
| `vae` | VAE |  |  |
| `video_latent` | LATENT |  |  |
| `audio_latent` | LATENT |  |  |
| `session` | STRING | ltx-session |  |
| `source_id` | STRING |  | Checkpoint clip to continue; empty starts a new take. |
| `overlap_frames` | INT | 25 (9 to 241) | Pinned tail, 8k+1 pixel frames. |
| `strength` | FLOAT | 1.0 (0.0 to 1.0) |  |
| `fps` | FLOAT | 24.0 (1.0 to 120.0) |  |
| `capture` | BOOLEAN | True | Stage the result as a new checkpoint. |
| `stream` *optional* | choice | final | first_pass pins the checkpoint's half-size tail for the first sampling pass of a multi-pass run. |
| `use_guide` *optional* | BOOLEAN | True | Attend the tail as keyframe tokens (core LTXVAddLatentGuide). Turn off together with freeze_overlap to pin the tail in place only. |
| `freeze_overlap` *optional* | BOOLEAN | False | Also write the source tail into the window's first frames and freeze them (for refine passes, which would otherwise redraw the overlap and shift the seam). |

**Outputs:** `positive` (CONDITIONING), `negative` (CONDITIONING), `video_latent` (LATENT), `audio_latent` (LATENT), `context` (DF_LTX_CONTINUITY_CONTEXT)

</details>

### [LTX Continuity • Append & Stage](docs/ltx_continuity.md)

Adds the new part to the unchanged source and stages a checkpoint.

<sub>Node ID `DaSiWaLTXContinuityAppend` · Category `DaSiWa/LTX Continuity`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `video_latent` | LATENT |  |  |
| `audio_latent` | LATENT |  |  |
| `context` | DF_LTX_CONTINUITY_CONTEXT |  |  |
| `prompt` *optional* | STRING |  |  |
| `join` *optional* | choice | prefix | prefix keeps the whole source and adds what follows the overlap; crossfade blends the source's last overlap frames into the window's regenerated overlap in latent space (a smoother seam); replace uses the window's overlap outright. |
| `first_pass_latent` *optional* | LATENT |  | Multi-pass: the first pass's window latent (guides cropped), kept as the checkpoint's half-size tail. |

**Outputs:** `video_latent` (LATENT), `audio_latent` (LATENT), `ticket` (DF_LTX_CONTINUITY_TICKET), `segment_audio_latent` (LATENT)

</details>

### [LTX Continuity • Publish Export](docs/ltx_continuity.md)

Checks the exported file and marks the checkpoint ready.

<sub>Node ID `DaSiWaLTXContinuityPublish` · Category `DaSiWa/LTX Continuity`</sub>

<details><summary>Inputs and outputs</summary>

| Input | Type | Default | Notes |
|---|---|---|---|
| `filename` | STRING |  |  |
| `ticket` | DF_LTX_CONTINUITY_TICKET |  |  |

**Outputs:** `status` (STRING)

</details>
