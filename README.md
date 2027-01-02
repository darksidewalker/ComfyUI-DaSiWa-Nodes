<div align="center">

<img src="assets/readme/hero.webp" alt="DaSiWa Custom Nodes: video, image, prompt and workflow tools for ComfyUI" width="880">

# DaSiWa Custom Nodes

**51 nodes for ComfyUI: video export and enhancement, image tools, prompts, LoRAs, metadata<br>and workflow helpers, plus complete directors for MiniMax H3 and LTX video.**

[![Version](https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fraw.githubusercontent.com%2Fdarksidewalker%2FComfyUI-DaSiWa-Nodes%2Fmain%2Fpyproject.toml&query=%24.project.version&label=version&color=a31d25)](docs/news_and_changelog.md)
[![Registry downloads](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fapi.comfy.org%2Fnodes%2FComfyUI-DaSiWa-Nodes&query=%24.downloads&label=registry%20downloads&color=7a1a21)](https://registry.comfy.org/nodes/ComfyUI-DaSiWa-Nodes)
[![Stars](https://img.shields.io/github/stars/darksidewalker/ComfyUI-DaSiWa-Nodes?style=flat&color=7a1a21)](https://github.com/darksidewalker/ComfyUI-DaSiWa-Nodes/stargazers)
[![License](https://img.shields.io/badge/license-GPL--3.0-7a1a21)](LICENSE)

**[Install](#install)** · **[What's inside](#whats-inside)** · **[Example](#example-an-h3-video)** · **[Features](FEATURES.md)** · **[Node reference](NODES.md)** · **[Example workflows](examples)** · **[Changelog](docs/news_and_changelog.md)**

</div>

---

<table>
<tr>
<td width="33%"><a href="docs/enhanced_video_combine.md"><img src="assets/readme/export.jpg" alt="Video Export and Loops: the Video Combine, Seamless Loop and Watermark nodes"></a></td>
<td width="33%"><a href="docs/rtx_upscaler_refiner.md"><img src="assets/readme/rtx.jpg" alt="RTX Enhancement: the Frame Generation and Upscaler nodes"></a></td>
<td width="33%"><a href="docs/torch_resize.md"><img src="assets/readme/image-tools.jpg" alt="Resize and Resolution: the Torch Resize and Resolution Scale Calculator nodes"></a></td>
</tr>
<tr>
<td colspan="3"><a href="docs/minimax_h3_director.md"><img src="assets/readme/director.jpg" alt="MiniMaxH3 Director: the reference timeline, Prompt Forge, saved RefMods and the Join clips dialog"></a></td>
</tr>
<tr>
<td width="33%"><a href="docs/wildcard_preset_prompt_builder.md"><img src="assets/readme/prompt-builder.jpg" alt="Wildcards and Presets: colored categories in the prompt builder"></a></td>
<td width="33%"><a href="docs/metadata_image_saver.md"><img src="assets/readme/metadata.jpg" alt="Civitai-ready Images: the Metadata Image Saver wired into a workflow"></a></td>
<td width="33%"><a href="docs/system_monitor.md"><img src="assets/readme/system-monitor.jpg" alt="System Monitor: live CPU, RAM, disk and GPU values in three layouts"></a></td>
</tr>
</table>

---

<div align="center">

## What's inside

</div>

### For any workflow

<table>
<tr>
<td width="50%" valign="top">

<img src="assets/readme/icons/video.svg" width="56" align="left" hspace="10" alt="">

**[Video export and loops](docs/enhanced_video_combine.md)**<br>
AV1, VP9, H.265, H.264, animated WebP and AVIF with sound and a seekable preview. Seamless loops, watermarks and low-VRAM RelayVSR.<br>
<sub>[Export](docs/enhanced_video_combine.md) · [Loop](docs/seamless_loop.md) · [Watermark](docs/watermark.md) · [RelayVSR](docs/relay_vsr_memory_saver.md)</sub>

</td>
<td width="50%" valign="top">

<img src="assets/readme/icons/rtx.svg" width="56" align="left" hspace="10" alt="">

**[RTX enhancement](docs/rtx_upscaler_refiner.md)**<br>
Denoise, deblur, upscale and frame generation with the NVIDIA Video Effects SDK, in bounded frame windows.<br>
<sub>[Upscaler](docs/rtx_upscaler_refiner.md) · [Frame generation](docs/rtx_frame_generation.md)</sub>

</td>
</tr>
<tr></tr>
<tr>
<td width="50%" valign="top">

<img src="assets/readme/icons/image.svg" width="56" align="left" hspace="10" alt="">

**[Resize, tile and inpaint](docs/torch_resize.md)**<br>
Sharp batch resizing, resolutions from a pixel budget, tiled sampling for large canvases, and crop-and-restore inpainting.<br>
<sub>[Resize](docs/torch_resize.md) · [Resolution](docs/ResolutionScaleCalculator.md) · [Tiled](docs/tiled_diffusion.md) · [Inpaint](FEATURES.md#-inpaint-crop-prep--composite)</sub>

</td>
<td width="50%" valign="top">

<img src="assets/readme/icons/lora.svg" width="56" align="left" hspace="10" alt="">

**[Advanced LoRA Loader](docs/advanced_lora_loader.md)**<br>
Ten slots with search, themes, trigger words and Civitai previews. Separate picture and sound strength for LTX-2.3.<br>
<sub>[Guide](docs/advanced_lora_loader.md)</sub>

</td>
</tr>
<tr></tr>
<tr>
<td width="50%" valign="top">

<img src="assets/readme/icons/prompts.svg" width="56" align="left" hspace="10" alt="">

**[Prompts and language models](docs/llm_nodes.md)**<br>
Write prompts for Anima, Illustrious, Krea2, Wan, LTX and YuE2 with a local or hosted model, or build them from wildcards and presets.<br>
<sub>[LLM](docs/llm_nodes.md) · [Wildcards](docs/wildcard_preset_prompt_builder.md) · [Picker](docs/random_string_picker.md)</sub>

</td>
<td width="50%" valign="top">

<img src="assets/readme/icons/metadata.svg" width="56" align="left" hspace="10" alt="">

**[Civitai-ready image saver](docs/metadata_image_saver.md)**<br>
Saves PNG or WebP with prompts, LoRA hashes and the workflow, or leaves the workflow out when you share.<br>
<sub>[Guide](docs/metadata_image_saver.md)</sub>

</td>
</tr>
<tr></tr>
<tr>
<td colspan="2" valign="top">

<img src="assets/readme/icons/workflow.svg" width="56" align="left" hspace="10" alt="">

**[Workflow tools](FEATURES.md#-node-status-switch)**<br>
Mute or bypass groups with one switch, keep the last ten seeds, label the canvas and watch CPU, RAM and every GPU live.<br>
<sub>[Switch](docs/node_status_switch.md) · [Seed](docs/seed_control.md) · [Lable](docs/lable.md) · [Monitor](docs/system_monitor.md)</sub>

</td>
</tr>
</table>

### For MiniMax H3 and LTX video

<table>
<tr>
<td colspan="2" valign="top">

<img src="assets/readme/icons/director.svg" width="56" align="left" hspace="10" alt="">

**[MiniMaxH3 Director](docs/minimax_h3_director.md)**<br>
Arrange pictures, clips and sounds on a timeline, trim them, write the prompt and choose the canvas. One node covers text, first frame, last frame, both frames, up to 12 references and image inpainting, and hands everything to ComfyUI's native H3 nodes.<br>
<sub>[Guide](docs/minimax_h3_director.md) · [Features](FEATURES.md#-minimaxh3-director) · [Nodes](NODES.md#minimax-h3-director)</sub>

</td>
</tr>
<tr></tr>
<tr>
<td colspan="2" valign="top">

<img src="assets/readme/icons/continuity.svg" width="56" align="left" hspace="10" alt="">

**[Continuity, segments and Join Clips](docs/h3_continuity.md)**<br>
Extend a finished H3 take from its saved latent, with the source kept as it is. Render the whole timeline or only the new segment, then join clips in any order, with transitions that H3 generates between them.<br>
<sub>[Guide](docs/h3_continuity.md) · [Which option to use](docs/h3_continuity.md#which-option-to-use) · [Example workflow](examples/H3_Continuity_Segments.json)</sub>

</td>
</tr>
<tr></tr>
<tr>
<td width="50%" valign="top">

<img src="assets/readme/icons/forge.svg" width="56" align="left" hspace="10" alt="">

**[Prompt Forge and RefMods](docs/minimax_h3_director.md#prompt-forge-optional)**<br>
Turns an idea and your references into an H3 prompt that you review before it is used. Save people, styles and motion as RefMods and use them again.<br>
<sub>[Create a RefMod](docs/minimax_h3_director.md#create-a-refmod)</sub>

</td>
<td width="50%" valign="top">

<img src="assets/readme/icons/mimic.svg" width="56" align="left" hspace="10" alt="">

**[Mimics](docs/mimics.md)**<br>
Copies a movement out of a video without the person's look: plain grey figures in one small file, with no training.<br>
<sub>[Example workflow](examples/Mimic.json)</sub>

</td>
</tr>
<tr></tr>
<tr>
<td width="50%" valign="top">

<img src="assets/readme/icons/upscale.svg" width="56" align="left" hspace="10" alt="">

**[H3 upscale and regenerate](docs/minimax_h3_tiled_upscale.md)**<br>
Upscales and refines a finished latent in tiles and keeps the original sound. Hi-Res Regenerate goes to 1080P, 2K or 4K.<br>
<sub>[Hi-Res Regenerate](docs/minimax_h3_tiled_upscale.md#hi-res-regenerate-preset)</sub>

</td>
<td width="50%" valign="top">

<img src="assets/readme/icons/speed.svg" width="56" align="left" hspace="10" alt="">

**[H3 speed and motion repair](docs/minimax_h3_cache.md)**<br>
Cache skips repeated model work, trading some fidelity for speed. De-rope repairs the smear in fast motion.<br>
<sub>[Cache](docs/minimax_h3_cache.md) · [De-rope](docs/minimax_h3_derope.md)</sub>

</td>
</tr>
<tr></tr>
<tr>
<td colspan="2" valign="top">

<img src="assets/readme/icons/ltx.svg" width="56" align="left" hspace="10" alt="">

**[LTX 2.x Director and Continuity](docs/ltx_director.md)**<br>
A timeline with a prompt per segment, guide images, motion video and sound, plus takes extended from a saved latent.<br>
<sub>[Director](docs/ltx_director.md) · [Continuity](docs/ltx_continuity.md)</sub>

</td>
</tr>
</table>

<div align="center">

Every node with its inputs and outputs is in **[NODES.md](NODES.md)**. Every feature in detail is in **[FEATURES.md](FEATURES.md)**.

</div>

---

## What's new

- **0.6.3:** [Mimics](docs/mimics.md) follow much better in videos shorter than the Mimic, and RefMods match the original pictures exactly.
- **0.6.1 and 0.6.2, security:** the LLM server address comes only from your saved settings, and models open only from the configured LLM folders. Please update.
- **0.6.0, breaking:** the MiniMaxH3 Director has a [new node ID](docs/news_and_changelog.md#news), because another pack uses the old one. Workflows are updated when you open them; API graphs need a script once.
- **0.5.97:** H3 continuations can [hold the first frame](docs/h3_continuity.md) of the chain (opt-in).
- **0.5.96:** [Mimics](docs/mimics.md) copy a movement from a video without copying the person.
- **0.5.95:** RefMods can say what they are for, and Cast cards work in continuations.

[All releases →](docs/news_and_changelog.md)

---

## Example: an H3 video

The Director prepares an H3 video and ComfyUI's own nodes sample it. Dashed steps are optional.

```mermaid
flowchart LR
    D["MiniMaxH3<br>Director"] --> G["Director<br>Guide"] --> S["Sampler"] --> V["Video and<br>audio decode"] --> E["Enhanced<br>Video Combine"]
    S -.-> U["Enhanced Upscale or<br>Hi-Res Regenerate"] -.-> V
    V -.-> R["RTX Upscaler or<br>Frame Generation"] -.-> E
```

---

## Why this pack

<table>
<tr>
<td width="50%" valign="top">

### 🧰 Useful in every workflow
Resizing, export, metadata, seeds, prompts and the System Monitor do not depend on a certain model.

</td>
<td width="50%" valign="top">

### 🎬 Complete video directors
For H3 and LTX, write the prompt, direct the shot, extend it and export it with sound, on ComfyUI's own models.

</td>
</tr>
<tr>
<td valign="top">

### 🪶 Made for limited VRAM
Tiled sampling, temporal windows, chunked resizing and bounded RTX passes keep memory peaks down.

</td>
<td valign="top">

### 🔁 Saved workflows still open
Node IDs stay the same when a node gets a new name, and older settings are carried over. The one ID that had to change, the MiniMaxH3 Director's in 0.6.0, is updated when you open the workflow.

</td>
</tr>
<tr>
<td valign="top">

### 🔑 Keys stay out of workflows
Server addresses and API keys for language models are never written into the workflow file.

</td>
<td valign="top">

### 🔍 Interfaces on the node
Timelines, previews, pickers and help open where you work, in the classic canvas and in Nodes 2.0.

</td>
</tr>
</table>

---

## Works with

| | |
|---|---|
| **Image models** | SD · SDXL · Flux and others, for LoRAs, tiled sampling and every image tool |
| **Video models** | MiniMax H3 · LTX 2.3 and 2.5 · RelayVSR |
| **Prompt styles** | MiniMax H3 · Anima · Illustrious · Krea2 · Wan 2.2 · LTX 2.3 · YuE2 |
| **Language models** | Transformers folders · GGUF · Ollama · any OpenAI-compatible server |
| **Video encoders** | NVIDIA NVENC · Intel QSV · AMD AMF · VAAPI · software |
| **System Monitor** | NVIDIA · AMD · Intel, on Linux and Windows |

---

## Install

**ComfyUI-Manager:** search for **DaSiWa-Nodes** and install.

**Manual:** activate ComfyUI's Python environment, then:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/darksidewalker/ComfyUI-DaSiWa-Nodes
cd ComfyUI-DaSiWa-Nodes
pip install -r requirements.txt
```

Restart ComfyUI. The installed version is shown in **Settings → About**, the pack's options in **Settings → Other → DaSiWa**.

> [!NOTE]
> The RTX nodes need an NVIDIA RTX card with driver 530 or newer. Windows may also need the NVIDIA Broadcast SDK. Mimics need ComfyUI 0.47 or newer.

Where the pack stores its files: [Repository contents versus local data](docs/repository_contents.md).

---

## Credits

- The RTX implementation in this collection is based on the excellent work by [Deno2026/comfyui-deno-custom-nodes](https://github.com/Deno2026/comfyui-deno-custom-nodes).
- Lora-Loader is based on [Brojakhoeman/Loradaddyloaderltx](https://github.com/Brojakhoeman/Loradaddyloaderltx/tree/main).
- Ideas for Watermark Overlay are inspired by [Artificial-Sweetener/comfyui-WhiteRabbit](https://github.com/Artificial-Sweetener/comfyui-WhiteRabbit)
- MiniMaxH3 Director was inspired by the LTX Director concept from [whatdreamscost](https://github.com/whatdreamscost)
- MiniMaxH3 Director RefMod integration (saved person references, `.safetensors` latent format, strength scaling) is based on the design and file format established in [Luisacaotica/ComfyUI-MiniMaxH3Mod](https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod). The DaSiWa implementation was contributed by [kasimalperenyavuz-design](https://github.com/kasimalperenyavuz-design) in [PR #45](https://github.com/darksidewalker/ComfyUI-DaSiWa-Nodes/pull/45). It is standalone — no runtime dependency on the upstream pack — but both can be installed side-by-side and share the same RefMod files in `models/refmods/`.
- The LTX Director is a renamed fork of [WhatDreamsCost's LTX Director](https://github.com/WhatDreamsCost/WhatDreamsCost-ComfyUI).
- De-rope is ported from [MATLOWAI's MAINodes Motion Lab](https://github.com/matlowai/ComfyUI-MAINodes).
- The RelayVSR chunking constants and benchmark are by [lonecatone23](https://github.com/lonecatone23/ComfyUI_LC_MaskMaker_nodes).
- Page icons: [Phosphor Icons](https://phosphoricons.com) (MIT).
- Anchor Protection and Keystone Attention follow Geiru Context Suite by roycho87.

---

<div align="center">

**[Report a bug or ask for a feature](https://github.com/darksidewalker/ComfyUI-DaSiWa-Nodes/issues/new/choose)** · **[Changelog](docs/news_and_changelog.md)** · **[License: GPL-3.0](LICENSE)**

<a href="https://github.com/darksidewalker/ComfyUI-DaSiWa-Nodes/graphs/contributors"><img src="https://contrib.rocks/image?repo=darksidewalker/ComfyUI-DaSiWa-Nodes" alt="Contributors"></a>

<sub>MiniMax, LTX, NVIDIA and other names belong to their owners. No endorsement is implied.</sub>

</div>
