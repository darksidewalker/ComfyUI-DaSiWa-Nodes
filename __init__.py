if __package__:
    import os
    from server import PromptServer
    from .nodes.nodes_scaling import DaSiWa_ResolutionScaleCalculator, DaSiWa_TorchResize
    from .nodes.nodes_status_switch import DaSiWa_NodeStatusSwitch
    from .nodes.nodes_rtx_upscaler_refiner import DaSiWa_RTX_UpscalerRefiner
    from .nodes.nodes_rtx_frame_generation import DaSiWa_RTX_FrameGeneration
    from .nodes.nodes_metadata import DaSiWa_MetadataImageSaver, DaSiWa_MetadataImageSaverFull, DaSiWa_MetadataConfig, DaSiWa_CreateExtraMetadata
    from .nodes.nodes_advanced_lora_loader import DaSiWa_AdvancedLoRALoader
    from .nodes.nodes_watermark import DaSiWa_Watermark
    from .nodes.nodes_random_string_picker import DaSiWa_RandomStringPicker
    from .nodes.nodes_seed_control import DaSiWa_SeedControl
    from .nodes.nodes_wildcard_preset_prompt_builder import DaSiWa_WildcardPresetPromptBuilder
    from .nodes.nodes_llm import DaSiWa_LLMModelSelector, DaSiWa_LLMAnalyze
    from .nodes.nodes_llm_simple import DaSiWa_LLMPromptWriter
    from .nodes.nodes_inpaint import DaSiWa_InpaintCropPrep, DaSiWa_InpaintComposite
    from .nodes.nodes_enhanced_video_combine import DaSiWa_EnhancedVideoCombine
    from .nodes.nodes_seamless_loop import DaSiWa_SeamlessLoop
    from .nodes.relay_vsr_memory_saver import DaSiWa_RelayVSRMemorySaver
    from .nodes.nodes_minimax_h3_director import MiniMaxH3Director
    from .nodes.nodes_minimax_h3_director_guide import MiniMaxH3DirectorGuide
    from .nodes.refmod_export import DaSiWaH3RefModExport
    from .nodes.nodes_mimic import DaSiWaMimicMarks, DaSiWaMimicForeground, DaSiWaMimicClay, DaSiWaMimicSave, DaSiWaMimicLoad
    from .nodes.h3_continuity.nodes import DaSiWaH3ContinuityAppend, DaSiWaH3ContinuityPublish
    from .nodes.h3_continuity.segment_nodes import DaSiWaH3ContinuitySegmentPrepare, DaSiWaH3ContinuitySegmentDecode
    from .nodes.h3_continuity.assembly_node import DaSiWaH3ClipAssemble
    from .nodes.h3_continuity.transition import DaSiWaH3TransitionGuide, DaSiWaH3TransitionRender
    from .nodes.h3_continuity import routes as continuity_routes
    continuity_routes.register_routes(getattr(PromptServer, "instance", None))
    from .nodes.h3_protection.protection import DaSiWaH3AnchorProtection
    from .nodes.h3_protection.attention import DaSiWaH3KeystoneAttention
    from .nodes.nodes_minimax_h3_cache import MiniMaxH3Cache
    from .nodes.nodes_minimax_h3_tiled_upscale import DaSiWaH3TiledUpscale
    from .nodes.nodes_minimax_h3_regenerate import DaSiWaH3HiResRegenerate
    from .nodes.nodes_minimax_h3_derope import DaSiWaH3DeropePrepare, DaSiWaH3DeropeRecover
    from .nodes.nodes_tiled_diffusion import DaSiWaTiledDiffusion
    from .nodes.ltx_continuity.nodes import DaSiWaLTXContinuityPrepare, DaSiWaLTXContinuityAppend, DaSiWaLTXContinuityPublish
    from .nodes.ltx_continuity import routes as ltx_continuity_routes
    ltx_continuity_routes.register_routes(getattr(PromptServer, "instance", None))
    from .nodes.ltx_director.director import DaSiWaLTXDirector
    from .nodes.ltx_director.guide import DaSiWaLTXDirectorGuide, DaSiWaLTXDirectorCropGuides

    from .nodes import nodes_system_monitor
    from .nodes import extra_samplers
    extra_samplers.register()  # beta57 scheduler in every KSampler/BasicScheduler list
    from .nodes import about  # registers /dasiwa/version route
    from .nodes import input_images  # registers /dasiwa/input-images route
    from .nodes import h3_forge  # registers /dasiwa/h3/forge routes
    from .nodes import refmod_library
    refmod_library.register_routes(getattr(PromptServer, "instance", None))
    from .nodes import lora_info  # registers /dasiwa/ltx2/lorainfo + /dasiwa/ltx2/loraimg
    from .nodes.deas_compat import legacy_nodes
    from .nodes.helper_logging import log_startup_summary

    NODE_CLASS_MAPPINGS = {
        "DaSiWa_ResolutionScaleCalculator": DaSiWa_ResolutionScaleCalculator,
        "DaSiWa_TorchResize": DaSiWa_TorchResize,
        "DaSiWa_NodeStatusSwitch": DaSiWa_NodeStatusSwitch,
        "DaSiWa_RTX_UpscalerRefiner": DaSiWa_RTX_UpscalerRefiner,
        "DaSiWa_RTX_FrameGeneration": DaSiWa_RTX_FrameGeneration,
        "DaSiWa_MetadataImageSaver": DaSiWa_MetadataImageSaver,
        "DaSiWa_MetadataImageSaverFull": DaSiWa_MetadataImageSaverFull,
        "DaSiWa_MetadataConfig": DaSiWa_MetadataConfig,
        "DaSiWa_CreateExtraMetadata": DaSiWa_CreateExtraMetadata,
        "DaSiWa_LTX2LoraLoader": DaSiWa_AdvancedLoRALoader,
        "DaSiWa_Watermark": DaSiWa_Watermark,
        "DaSiWa_RandomStringPicker": DaSiWa_RandomStringPicker,
        "DaSiWa_SeedControl": DaSiWa_SeedControl,
        "DaSiWa_WildcardPresetPromptBuilder": DaSiWa_WildcardPresetPromptBuilder,
        "DaSiWa_LLMModelSelector": DaSiWa_LLMModelSelector,
        "DaSiWa_LLMAnalyze": DaSiWa_LLMAnalyze,
        "DaSiWa_LLMPromptWriter": DaSiWa_LLMPromptWriter,
        "DaSiWa_EnhancedVideoCombine": DaSiWa_EnhancedVideoCombine,
        "DaSiWa_SeamlessLoop": DaSiWa_SeamlessLoop,
        "DaSiWa_RelayVSRMemorySaver": DaSiWa_RelayVSRMemorySaver,
        "DaSiWa_InpaintCropPrep": DaSiWa_InpaintCropPrep,
        "DaSiWa_InpaintComposite": DaSiWa_InpaintComposite,
        "DaSiWaMiniMaxH3Director": MiniMaxH3Director,
        "MiniMaxH3DirectorGuide": MiniMaxH3DirectorGuide,
        "DaSiWaH3RefModExport": DaSiWaH3RefModExport,
        "DaSiWaMimicMarks": DaSiWaMimicMarks,
        "DaSiWaMimicForeground": DaSiWaMimicForeground,
        "DaSiWaMimicClay": DaSiWaMimicClay,
        "DaSiWaMimicSave": DaSiWaMimicSave,
        "DaSiWaMimicLoad": DaSiWaMimicLoad,
        "DaSiWaH3ContinuityAppend": DaSiWaH3ContinuityAppend,
        "DaSiWaH3ContinuityPublish": DaSiWaH3ContinuityPublish,
        "DaSiWaH3ContinuitySegmentPrepare": DaSiWaH3ContinuitySegmentPrepare,
        "DaSiWaH3ContinuitySegmentDecode": DaSiWaH3ContinuitySegmentDecode,
        "DaSiWaH3ClipAssemble": DaSiWaH3ClipAssemble,
        "DaSiWaH3TransitionGuide": DaSiWaH3TransitionGuide,
        "DaSiWaH3TransitionRender": DaSiWaH3TransitionRender,
        "DaSiWaH3AnchorProtection": DaSiWaH3AnchorProtection,
        "DaSiWaH3KeystoneAttention": DaSiWaH3KeystoneAttention,
        "MiniMaxH3Cache": MiniMaxH3Cache,
        "DaSiWaH3TiledUpscale": DaSiWaH3TiledUpscale,
        "DaSiWaH3HiResRegenerate": DaSiWaH3HiResRegenerate,
        "DaSiWaH3DeropePrepare": DaSiWaH3DeropePrepare,
        "DaSiWaH3DeropeRecover": DaSiWaH3DeropeRecover,
        "DaSiWaTiledDiffusion": DaSiWaTiledDiffusion,
        "DaSiWaLTXContinuityPrepare": DaSiWaLTXContinuityPrepare,
        "DaSiWaLTXContinuityAppend": DaSiWaLTXContinuityAppend,
        "DaSiWaLTXContinuityPublish": DaSiWaLTXContinuityPublish,
        "DaSiWaLTXDirector": DaSiWaLTXDirector,
        "DaSiWaLTXDirectorGuide": DaSiWaLTXDirectorGuide,
        "DaSiWaLTXDirectorCropGuides": DaSiWaLTXDirectorCropGuides,

    }

    NODE_DISPLAY_NAME_MAPPINGS = {
        "DaSiWa_ResolutionScaleCalculator": "DaSiWa Resolution Scale Calculator",
        "DaSiWa_TorchResize": "DaSiWa Torch Resize",
        "DaSiWa_NodeStatusSwitch": "DaSiWa Node Status Switch",
        "DaSiWa_RTX_UpscalerRefiner": "RTX Upscaler & Refiner",
        "DaSiWa_RTX_FrameGeneration": "RTX Frame Generation",
        "DaSiWa_MetadataImageSaver": "DaSiWa Metadata Image Saver",
        "DaSiWa_MetadataImageSaverFull": "DaSiWa Metadata Image Saver (Full)",
        "DaSiWa_MetadataConfig": "DaSiWa Metadata Config",
        "DaSiWa_CreateExtraMetadata": "DaSiWa Create Extra Metadata",
        "DaSiWa_LTX2LoraLoader": "Advanced LoRA Loader",
        "DaSiWa_Watermark": "DaSiWa Watermark Overlay",
        "DaSiWa_RandomStringPicker": "DaSiWa Random String Picker",
        "DaSiWa_SeedControl": "Seed Control",
        "DaSiWa_WildcardPresetPromptBuilder": "DaSiWa Wildcard & Preset Prompt Builder",
        "DaSiWa_LLMModelSelector": "DaSiWa LLM Model Selector (Advanced)",
        "DaSiWa_LLMAnalyze": "DaSiWa LLM Analyze (Advanced)",
        "DaSiWa_LLMPromptWriter": "LLM Prompt Writer",
        "DaSiWa_EnhancedVideoCombine": "DaSiWa Enhanced Video Combine",
        "DaSiWa_SeamlessLoop": "Seamless Loop",
        "DaSiWa_RelayVSRMemorySaver": "DaSiWa RelayVSR Memory Saver",
        "DaSiWa_InpaintCropPrep": "DaSiWa Inpaint Crop Prep",
        "DaSiWa_InpaintComposite": "DaSiWa Inpaint Composite",
        "DaSiWaMiniMaxH3Director": "MiniMaxH3 Director",
        "MiniMaxH3DirectorGuide": "MiniMaxH3 Director Guide",
        "DaSiWaH3RefModExport": "MiniMaxH3 Create RefMod",
        "DaSiWaMimicMarks": "Mimic • Mark People & Objects",
        "DaSiWaMimicForeground": "Mimic • Remove Background",
        "DaSiWaMimicClay": "Mimic • Clay Figures",
        "DaSiWaMimicSave": "Mimic • Save",
        "DaSiWaMimicLoad": "Mimic • Load",
        "DaSiWaH3ContinuityAppend": "MiniMaxH3 Continuity • Append & Stage",
        "DaSiWaH3ContinuityPublish": "MiniMaxH3 Continuity • Publish Export",
        "DaSiWaH3ContinuitySegmentPrepare": "MiniMaxH3 Continuity • Segment Prepare",
        "DaSiWaH3ContinuitySegmentDecode": "MiniMaxH3 Continuity • Segment Decode",
        "DaSiWaH3ClipAssemble": "MiniMaxH3 • Join Clips",
        "DaSiWaH3TransitionGuide": "MiniMaxH3 • Transition Guide",
        "DaSiWaH3TransitionRender": "MiniMaxH3 • Transition Render",
        "DaSiWaH3AnchorProtection": "MiniMaxH3 Anchor Protection",
        "DaSiWaH3KeystoneAttention": "MiniMaxH3 Keystone Attention",
        "MiniMaxH3Cache": "MiniMaxH3 Cache",
        "DaSiWaH3TiledUpscale": "MiniMaxH3 Enhanced Upscale",
        "DaSiWaH3HiResRegenerate": "MiniMaxH3 • Hi-Res Regenerate",
        "DaSiWaH3DeropePrepare": "MiniMaxH3 • De-rope Prepare",
        "DaSiWaH3DeropeRecover": "MiniMaxH3 • De-rope Recover",
        "DaSiWaTiledDiffusion": "Tiled Diffusion (Image)",
        "DaSiWaLTXContinuityPrepare": "LTX Continuity • Prepare",
        "DaSiWaLTXContinuityAppend": "LTX Continuity • Append & Stage",
        "DaSiWaLTXContinuityPublish": "LTX Continuity • Publish Export",
        "DaSiWaLTXDirector": "DaSiWa LTX Director",
        "DaSiWaLTXDirectorGuide": "DaSiWa LTX Director Guide",
        "DaSiWaLTXDirectorCropGuides": "DaSiWa LTX Director Crop Guides",

    }
    log_startup_summary(len(NODE_CLASS_MAPPINGS))
    # The Director's old id, for DEAS only (#115).
    NODE_CLASS_MAPPINGS.update(legacy_nodes(os.path.dirname(__file__), MiniMaxH3Director))
else:
    NODE_CLASS_MAPPINGS = {}
    NODE_DISPLAY_NAME_MAPPINGS = {}

WEB_DIRECTORY = "./js"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
