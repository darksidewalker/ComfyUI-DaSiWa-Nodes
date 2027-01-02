#!/usr/bin/env python3
"""Write NODES.md from a running ComfyUI's /object_info.

    python tools/build_nodes_reference.py --url http://127.0.0.1:8188

Only reads. Dropdown choices are never written, because they list the files on
the machine that runs the script. A node missing from GROUPS stops the build.
"""
import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Heading, guide, {node id: one-line summary}
GROUPS = [
    ("Video enhancement and export", "docs/enhanced_video_combine.md", {
        "DaSiWa_RTX_UpscalerRefiner": "NVIDIA denoise, deblur, upscale and optional TrueHDR.",
        "DaSiWa_RTX_FrameGeneration": "NVIDIA frame interpolation that keeps every original frame.",
        "DaSiWa_RelayVSRMemorySaver": "Runs ComfyUI's native RelayVSR in small chunks for low-VRAM cards.",
        "DaSiWa_SeamlessLoop": "Turns a clip into a loop, with matching sound.",
        "DaSiWa_EnhancedVideoCombine": "Encodes frames and sound to video, with a preview in the node.",
        "DaSiWa_Watermark": "Places a watermark on images or video.",
    }),
    ("Image and resolution", "docs/torch_resize.md", {
        "DaSiWa_TorchResize": "Resizes image batches with PyTorch only.",
        "DaSiWa_ResolutionScaleCalculator": "Calculates a resolution from a pixel budget and an aspect ratio.",
        "DaSiWaTiledDiffusion": "Samples in overlapping tiles, for canvases larger than the model's own size.",
        "DaSiWa_InpaintCropPrep": "Crops to the mask and scales it for an inpainter.",
        "DaSiWa_InpaintComposite": "Blends the inpainted patch back into the picture.",
    }),
    ("Prompts and language models", "docs/llm_nodes.md", {
        "DaSiWa_LLMPromptWriter": "Writes a prompt from an idea, in the style of the chosen model.",
        "DaSiWa_LLMModelSelector": "Chooses a local model or a configured server.",
        "DaSiWa_LLMAnalyze": "Runs a text or vision model on text, images or video frames.",
        "DaSiWa_WildcardPresetPromptBuilder": "Builds positive and negative prompts from an editable library.",
        "DaSiWa_RandomStringPicker": "Replaces every {A|B|C} with one random option.",
    }),
    ("LoRA, metadata and workflow", "docs/advanced_lora_loader.md", {
        "DaSiWa_LTX2LoraLoader": "Stacks up to 10 LoRAs, with separate picture and sound strength for LTX-2.3.",
        "DaSiWa_MetadataImageSaver": "Saves PNG or WebP with metadata that Civitai reads.",
        "DaSiWa_MetadataImageSaverFull": "The same saver with every metadata input on the node.",
        "DaSiWa_MetadataConfig": "Collects metadata settings for the saver.",
        "DaSiWa_CreateExtraMetadata": "Adds your own metadata fields.",
        "DaSiWa_SeedControl": "Random or fixed 64-bit seed with a history of ten.",
        "DaSiWa_NodeStatusSwitch": "Mutes or bypasses connected nodes with one toggle.",
    }),
    ("MiniMax H3: Director", "docs/minimax_h3_director.md", {
        "DaSiWaMiniMaxH3Director": "Timeline, references, prompt, canvas and continuity settings for an H3 video with sound.",
        "MiniMaxH3DirectorGuide": "Checks the Director's guide and calls ComfyUI's native H3 nodes.",
        "DaSiWaH3RefModExport": "Saves selected media as a reusable RefMod.",
    }),
    ("MiniMax H3: Continuity and clips", "docs/h3_continuity.md", {
        "DaSiWaH3ContinuityAppend": "Joins the pinned source latent with the new sample and stages it as a checkpoint.",
        "DaSiWaH3ContinuityPublish": "Checks the exported video and marks its checkpoint ready.",
        "DaSiWaH3ContinuitySegmentPrepare": "Prepares only the new segment for rendering and stores it as a small delta.",
        "DaSiWaH3ContinuitySegmentDecode": "Decodes only the new visible frames and their sound.",
        "DaSiWaH3AnchorProtection": "Masks the previous clip's tail into the new target and holds the chain's first frame.",
        "DaSiWaH3KeystoneAttention": "Moves attention between that first frame and the carried frames.",
        "DaSiWaH3ClipAssemble": "Joins Continuity exports or uploaded videos into one file.",
        "DaSiWaH3TransitionGuide": "Plans an H3 transition between two clips.",
        "DaSiWaH3TransitionRender": "Decodes a sampled transition.",
    }),
    ("MiniMax H3: Quality and speed", "docs/minimax_h3_tiled_upscale.md", {
        "DaSiWaH3TiledUpscale": "Upscales a finished H3 latent and refines it in tiles, with the original sound kept.",
        "DaSiWaH3HiResRegenerate": "Regenerates a draft at 1080P, 2K or 4K with the Open-H3-Regenerate-2K recipe.",
        "MiniMaxH3Cache": "Skips repeated transformer work. Approximate: higher thresholds trade fidelity for speed.",
        "DaSiWaH3DeropePrepare": "Finds fast motion and slows those frames for a second pass.",
        "DaSiWaH3DeropeRecover": "Returns the second pass to the original timing.",
    }),
    ("Mimics", "docs/mimics.md", {
        "DaSiWaMimicMarks": "Follows exactly the people or objects you mark on the first frame.",
        "DaSiWaMimicForeground": "Keeps what stands out and removes the background.",
        "DaSiWaMimicClay": "Turns filmed people into plain grey figures.",
        "DaSiWaMimicSave": "Stores the movement as a RefMod.",
        "DaSiWaMimicLoad": "Reads the clip and its instruction out of a Mimic.",
    }),
    ("LTX 2.x: Director", "docs/ltx_director.md", {
        "DaSiWaLTXDirector": "Timeline with prompts per segment, guide images, motion video and sound.",
        "DaSiWaLTXDirectorGuide": "Applies the timeline's guides to conditioning and latent.",
        "DaSiWaLTXDirectorCropGuides": "Removes the guide frames after sampling.",
    }),
    ("LTX 2.x: Continuity", "docs/ltx_continuity.md", {
        "DaSiWaLTXContinuityPrepare": "Pins the last frames and sound of a saved take before sampling.",
        "DaSiWaLTXContinuityAppend": "Adds the new part to the unchanged source and stages a checkpoint.",
        "DaSiWaLTXContinuityPublish": "Checks the exported file and marks the checkpoint ready.",
    }),
]
# Nodes whose guide is not the one of their group.
GUIDES = {
    "MiniMaxH3Cache": "docs/minimax_h3_cache.md",
    "DaSiWaH3DeropePrepare": "docs/minimax_h3_derope.md",
    "DaSiWaH3DeropeRecover": "docs/minimax_h3_derope.md",
    "DaSiWaH3HiResRegenerate": "docs/minimax_h3_tiled_upscale.md#hi-res-regenerate-preset",
    "DaSiWa_RTX_UpscalerRefiner": "docs/rtx_upscaler_refiner.md",
    "DaSiWa_RTX_FrameGeneration": "docs/rtx_frame_generation.md",
    "DaSiWa_RelayVSRMemorySaver": "docs/relay_vsr_memory_saver.md",
    "DaSiWa_SeamlessLoop": "docs/seamless_loop.md",
    "DaSiWa_Watermark": "docs/watermark.md",
    "DaSiWa_ResolutionScaleCalculator": "docs/ResolutionScaleCalculator.md",
    "DaSiWaTiledDiffusion": "docs/tiled_diffusion.md",
    "DaSiWa_InpaintCropPrep": "FEATURES.md#-inpaint-crop-prep--composite",
    "DaSiWa_InpaintComposite": "FEATURES.md#-inpaint-crop-prep--composite",
    "DaSiWa_WildcardPresetPromptBuilder": "docs/wildcard_preset_prompt_builder.md",
    "DaSiWa_RandomStringPicker": "docs/random_string_picker.md",
    "DaSiWa_MetadataImageSaver": "docs/metadata_image_saver.md",
    "DaSiWa_MetadataImageSaverFull": "docs/metadata_image_saver.md",
    "DaSiWa_MetadataConfig": "docs/metadata_image_saver.md",
    "DaSiWa_CreateExtraMetadata": "docs/metadata_image_saver.md",
    "DaSiWa_SeedControl": "docs/seed_control.md",
    "DaSiWa_NodeStatusSwitch": "docs/node_status_switch.md",
}


def cell(text):
    text = re.sub(r"\s+", " ", str(text)).strip()
    return text.replace("|", "\\|").replace("<", "&lt;").replace(">", "&gt;")


def slug(title):
    """GitHub's heading anchor."""
    return re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")


def input_row(name, spec, optional):
    kind = spec[0]
    options = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
    if options.get("hidden"):
        return None
    choice = isinstance(kind, list) or kind == "COMBO"
    default = options.get("default")
    shown = ""
    if default not in (None, "") and not isinstance(default, (dict, list)):
        shown = str(default)
        # A file on this machine, or stored editor state, is no useful default.
        if len(shown) > 60 or shown[0] in "{[" or (choice and re.search(r"\w[/\\]\w|\.\w{2,11}$", shown)):
            shown = ""
    if shown and "min" in options and "max" in options:
        low, high = options["min"], options["max"]
        if abs(high) < 1e9:
            shown += f" ({low} to {high})"
    note = options.get("tooltip") or options.get("description") or ""
    label = f"`{name}`" + (" *optional*" if optional else "")
    return f"| {label} | {'choice' if choice else cell(kind)} | {cell(shown)} | {cell(note)} |"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8188")
    args = parser.parse_args()
    with urllib.request.urlopen(args.url.rstrip("/") + "/object_info", timeout=60) as reply:
        info = json.load(reply)

    registered = set(re.findall(r'^\s+"(\w+)": [A-Z]\w+,$', (ROOT / "__init__.py").read_text(encoding="utf-8"), re.M))
    listed = {node for _, _, nodes in GROUPS for node in nodes}
    if registered != listed or listed - set(info):
        sys.exit(f"missing in GROUPS: {sorted(registered - listed)}\nunknown: {sorted(listed - registered)}\n"
                 f"not loaded in ComfyUI: {sorted(listed - set(info))}")

    out = ["# Node reference", "",
           f"All {len(listed)} nodes with their inputs and outputs. Each name links to its guide; "
           "open **Inputs and outputs** for the details. [Back to the README](README.md)", "",
           "Two parts of the pack have no entry here because they have no backend node: "
           "**[Lable](docs/lable.md)**, a note for the canvas, and the **[System Monitor](docs/system_monitor.md)**. "
           "The **[beta57 scheduler](docs/extra_samplers.md)** appears in the scheduler list of every sampler.", ""]
    out += [f"- [{title}](#{slug(title)}) ({len(nodes)})" for title, _, nodes in GROUPS]
    for title, guide, nodes in GROUPS:
        out += ["", f"## {title}"]
        for node, summary in nodes.items():
            data = info[node]
            out += ["", f"### [{data['display_name']}]({GUIDES.get(node, guide)})", "", cell(summary), "",
                    f"<sub>Node ID `{node}` · Category `{data['category']}`</sub>", "",
                    "<details><summary>Inputs and outputs</summary>", "",
                    "| Input | Type | Default | Notes |", "|---|---|---|---|"]
            for section in ("required", "optional"):
                for name, spec in data["input"].get(section, {}).items():
                    row = input_row(name, spec, section == "optional")
                    if row:
                        out.append(row)
            kinds = ["choice" if isinstance(kind, list) else kind for kind in data["output"]]
            outputs = ", ".join(f"`{name}` ({cell(kind)})" for name, kind in zip(data["output_name"], kinds))
            out += ["", f"**Outputs:** {outputs or 'none'}", "", "</details>"]
    (ROOT / "NODES.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"NODES.md: {len(listed)} nodes")


if __name__ == "__main__":
    main()
