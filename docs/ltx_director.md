# DaSiWa LTX Director

A fork of [WhatDreamsCost's LTX Director](https://github.com/WhatDreamsCost/WhatDreamsCost-ComfyUI) (GPL-3.0, same licence as this pack): the visual timeline editor with per-segment prompts (Prompt Relay), guide images, motion/IC-LoRA video and audio segments. Nodes **DaSiWa LTX Director**, **DaSiWa LTX Director Guide** and **DaSiWa LTX Director Crop Guides** (category **DaSiWa/LTX Director**).

Differences from upstream: node ids, the editor extension and the `/dasiwa_ltx_director_*` upload/audio routes are renamed, so both packs can be installed together; nothing else is changed yet. Continuity is added by wiring [LTX Continuity](ltx_continuity.md) behind the Guide: Director → Guide → **Continuity Prepare** → concat → sampler → Crop Guides → **Continuity Append** → decode → export → **Publish**. Upstream credit and history: see the files' headers. Not yet verified in the browser editor (node registration only).

DEAS uses only the node's Prompt Relay half (`optional_latent`, `local_prompts` joined with `|`, `segment_lengths` in frames, `epsilon`; leave `timeline_data` empty): its model patch and relay conditioning replace the plain text encode; latents, guides and audio come from DEAS. The relay mask is built for the connected latent's token grid, so use it with a single sampling pass.
