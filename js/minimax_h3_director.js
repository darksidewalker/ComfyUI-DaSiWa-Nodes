import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { openDaSiWaRefModExport } from "./refmod_export.js";
import { openClipAssembly } from "./minimax_h3_clips.js";
import { forgeReferences, refPromptFields, refTemplate, inheritedDefinitions, referenceSnapshot, refModDescription, refModRole } from "./minimax_h3_forge_state.js";
import { CONTINUITY_DEFAULTS as DEFAULT_CONTINUITY, continuityTiming, normalizeContinuity, installSegmentGraphValidation, newContinuitySession, sourceId as continuitySourceId } from "./minimax_h3_continuity.js";
import { DIRECTOR_ID, migrateWorkflow, installApiGraphMigration } from "./minimax_h3_director_migration.js";

let h3VaeErrorPopupInstalled = false;
let loadingGraph = false;

function installH3VaeErrorPopup() {
  if (h3VaeErrorPopupInstalled) return;
  h3VaeErrorPopupInstalled = true;
  const knownErrors = [
    { match: "Audio VAE is connected to the 'vae'", title: "VAE MISMATCH", text: "Connect the video VAE to vae and the audio VAE to audio_vae." },
    { match: "Video VAE is connected to the 'audio_vae'", title: "VAE MISMATCH", text: "Connect the video VAE to vae and the audio VAE to audio_vae." },
    { match: "REF2VA supports at most 9 images", title: "TOO MANY IMAGE REFERENCES", text: "REF2VA allows at most 9 images." },
    { match: "REF2VA supports at most 3 video clips", title: "TOO MANY VIDEO REFERENCES", text: "REF2VA allows at most 3 videos (including RefMods)." },
    { match: "REF2VA supports at most 3 audio clips", title: "TOO MANY AUDIO REFERENCES", text: "REF2VA allows at most 3 audio clips (including RefMods)." },
    { match: "REF2VA supports at most 12 reference files", title: "TOO MANY REFERENCES", text: "REF2VA allows at most 12 references combined." },
    { match: "REF2VA audio must be accompanied by an image or video", title: "AUDIO REFERENCE NEEDS A VISUAL", text: "Add at least one image, video, or visual RefMod alongside the audio." },
    { match: "REF2VA video duration total must not exceed 15 seconds", title: "VIDEO REFERENCES TOO LONG", text: "Trim the combined reference videos to at most 15 seconds." },
    { match: "REF2VA audio duration total must not exceed 15 seconds", title: "AUDIO REFERENCES TOO LONG", text: "Trim the combined reference audio to at most 15 seconds." },
  ];

  api.addEventListener("execution_error", ({ detail }) => {
    if (detail?.node_type !== DIRECTOR_ID && detail?.node_type !== "MiniMaxH3DirectorGuide") return;
    const message = String(detail?.exception_message || "");
    const known = knownErrors.find(entry => message.includes(entry.match));
    if (known) window.alert(`MINIMAX H3: ${known.title}\n\n${known.text}\n\n${message}`);
    else if (message) window.alert(`MINIMAX H3 ERROR (${detail.node_type})\n\n${message}`);
  });
}

const DEFAULT_BUILDER_STATE = mode => {
  if (mode === "REF2VA") {
    return { version: 2, mode: "REF2VA", duration: 5, ref: { subject_definitions: "", summary: "", retention_analysis: "", detailed_description: "", soundscape: "", music: "" } };
  }
  return { version: 1, mode: mode || "FL2VA", imd: "", soundscape: "", music: "", duration: 5, ref: { subject_defs: [], summary_types: ["reference generation"], summary_text: "", retention: [], style_line: "", detail: "", soundscape: "", music: "" } };
};
const DEFAULT_STATE = { version: 1, items: [], prompt_blocks: [], builder_state: null, resolution: null };
const MAX = { image: 9, video: 3, audio: 3, total: 12 };
// H3's VAE emits 16px latent cells and the diffusion transformer patchifies
// them in 2×2 groups, so both canvas edges must be divisible by 32.
const MINIMAX_MULTIPLE = 32;
const ASPECT_OPTIONS = [["auto", "Auto"], ["1:1", "1:1"], ["16:9", "16:9"], ["9:16", "9:16"], ["2:1", "2:1"], ["1:2", "1:2"], ["3:2", "3:2"], ["2:3", "2:3"], ["4:3", "4:3"], ["3:4", "3:4"], ["4:5", "4:5"], ["5:4", "5:4"], ["custom", "CUSTOM"], ["7:9", "7:9"], ["9:7", "9:7"]];
const RESOLUTION_PRESETS = {
  "144p": 0.0352, "240p": 0.0977, "360p": 0.22, "480p": 0.391, "540p": 0.494, "576p": 0.5625,
  "720p": 0.879, "900p": 1.373, "1024p": 1.00, "1080p": 1.978, "1152p": 2.25, "1440p": 3.516,
  "2160p": 7.91, "2K": 3.906, "4K": 7.91,
  "0.26 MP - Preview": 0.26, "0.36 MP - Small": 0.36, "0.52 MP - SD": 0.52, "0.65 MP - Balanced": 0.65,
  "0.83 MP - HD": 0.83, "1.00 MP - 1024p": 1.00, "1.05 MP - HD+": 1.05, "1.20 MP - HD++": 1.20,
  "1.35 MP - 2K lite": 1.35, "1.55 MP - 2K": 1.55, "1.65 MP - 2K+": 1.65, "1.75 MP - QHD": 1.75,
  "2.10 MP - FHD": 2.10, "3.30 MP - QHD+": 3.30, "4.75 MP - 2K Pro": 4.75, "6.50 MP - Production": 6.50, "8.30 MP - UHD": 8.30,
};
const REPOSITORY_URL = "https://github.com/darksidewalker/ComfyUI-DaSiWa-Nodes/blob/main/docs/minimax_h3_director.md";
const IMAGE_EXTENSIONS = new Set(["avif", "bmp", "gif", "heic", "heif", "jpeg", "jpg", "jxl", "png", "tif", "tiff", "webp"]);
const VIDEO_EXTENSIONS = new Set(["3gp", "avi", "flv", "m2ts", "m4v", "mkv", "mov", "mp4", "mpeg", "mpg", "mts", "ts", "webm", "wmv"]);
const AUDIO_EXTENSIONS = new Set(["aac", "aif", "aiff", "alac", "amr", "ape", "caf", "flac", "m4a", "mka", "mp3", "oga", "ogg", "opus", "wav", "wave", "weba", "wma"]);
let cssInstalled = false;

function installStyles() {
  if (cssInstalled) return;
  cssInstalled = true;
  const style = document.createElement("style");
  style.textContent = `
    .ds-h3{box-sizing:border-box;width:100%;min-width:0;min-height:0;align-self:stretch;background:transparent;border:0;border-radius:0;padding:0 0 25px 0;font:12px system-ui,sans-serif;display:flex;flex-direction:column;gap:6px;overflow:visible}
    .ds-h3 button{background:#202b35;color:#dbe7f0;border:1px solid #40515e;border-radius:4px;padding:4px 7px;cursor:pointer}.ds-h3 button:hover{background:#2c3c49}.ds-h3-lane-add{position:absolute;right:6px;z-index:3;width:22px;height:22px;padding:0!important;border-radius:50%!important;font-size:17px;line-height:18px;background:rgba(70,150,105,.3)!important;border-color:rgba(126,210,157,.75)!important;color:#bff3d0!important}
    .ds-h3-continuity-row{width:100%;box-sizing:border-box;gap:7px;flex-wrap:wrap;padding:7px 9px;background:#17120f;border:1px solid #624027;border-radius:9px}
    .ds-h3-continuity-title{white-space:nowrap}.ds-h3-continuity-state{margin-left:auto;text-align:right;white-space:nowrap;color:#e9a262;font-size:11px;font-weight:600}
    .ds-h3-continuity-row button{border-radius:999px!important;color:#dba677!important;border:1px solid #775032!important;background:#251a12!important;transition:background .15s,box-shadow .15s,border-color .15s}
    .ds-h3-continuity-row button:hover:not(:disabled){color:#ffe0ba!important;background:#493020!important;border-color:#ac6834!important;box-shadow:0 0 10px #b9643266}
    .ds-h3-continuity-row button.active{color:#ffd8ad!important;background:#382418!important;border-color:#ac6834!important;box-shadow:0 0 9px #b9643255}
    .ds-h3-continuity-row button:disabled{opacity:.45;cursor:default;box-shadow:none}
    .ds-h3-continuity-row select,.ds-h3-continuity-row input{min-width:0;max-width:100%;background:#211913;color:#e7c4a2;border:1px solid #644730;border-radius:6px;padding:4px}
    .ds-h3-continuity-row .ds-h3-source{max-width:380px}.ds-h3-continuity-info{width:100%;color:#baaa9c;font-size:11px;white-space:pre-wrap}
    .ds-h3-actions{display:flex;align-items:center;gap:7px;flex-wrap:wrap}.ds-h3-modebar{display:flex;gap:4px;padding:4px;background:#0d1217;border:1px solid #344452;border-radius:6px}.ds-h3-modebar button{padding:4px 9px!important;border-radius:999px!important;background:transparent!important;color:#9fb3c2!important}.ds-h3-modebar button:hover{background:rgba(126,235,167,.10)!important;box-shadow:0 0 10px rgba(126,235,167,.5)}.ds-h3-modebar button.active{color:#efe6ff!important;border-color:rgba(177,128,255,.8)!important;box-shadow:0 0 10px rgba(151,91,255,.6);font-weight:700}.ds-h3-clear-btn,.ds-h3-remove-btn{padding:3px 7px!important;font-size:11px;border-radius:999px!important}.ds-h3-modebar .ds-h3-clear-btn{background:rgba(255,100,100,.08)!important;color:#ffb0b0!important;border:1px solid rgba(255,100,100,.35)!important}.ds-h3-modebar .ds-h3-remove-btn{background:rgba(255,150,60,.08)!important;color:#ffcfab!important;border:1px solid rgba(255,150,60,.3)!important}.ds-h3-modebar .ds-h3-clear-btn:hover{background:rgba(255,100,100,.35)!important;color:#ffe2e2!important;border-color:rgba(255,100,100,.95)!important;box-shadow:0 0 14px rgba(255,100,100,.75)}.ds-h3-modebar .ds-h3-remove-btn:hover{background:rgba(255,150,60,.35)!important;color:#ffeadb!important;border-color:rgba(255,150,60,.95)!important;box-shadow:0 0 14px rgba(255,150,60,.75)}.ds-h3-modebar .ds-h3-clear-btn-empty{opacity:.45}.ds-h3-modebar .ds-h3-clear-btn-empty:hover{opacity:1}.ds-h3-modebar .ds-h3-io-dropdown{min-width:0!important;display:inline-flex!important}.ds-h3-modebar .ds-h3-io-dropdown .ds-h3-res-btn{min-height:0!important;padding:3px 8px!important;font-size:11px!important;border-radius:999px!important;gap:4px!important;font-weight:400}.ds-h3-modebar .ds-h3-io-dropdown.load .ds-h3-res-btn{background:rgba(90,160,255,.08)!important;border:1px solid rgba(90,160,255,.35)!important;color:#bcd9ff!important}.ds-h3-modebar .ds-h3-io-dropdown.load .ds-h3-res-btn:hover{background:rgba(90,160,255,.35)!important;border-color:rgba(90,160,255,.95)!important;box-shadow:0 0 14px rgba(90,160,255,.75)!important;color:#e5f1ff!important}.ds-h3-modebar .ds-h3-io-dropdown.save .ds-h3-res-btn{background:rgba(90,220,140,.08)!important;border:1px solid rgba(90,220,140,.35)!important;color:#bdf5d3!important}.ds-h3-modebar .ds-h3-io-dropdown.save .ds-h3-res-btn:hover{background:rgba(90,220,140,.35)!important;border-color:rgba(90,220,140,.95)!important;box-shadow:0 0 14px rgba(90,220,140,.75)!important;color:#e3fff0!important}.ds-h3-modebar .ds-h3-io-dropdown .ds-h3-res-caret{color:inherit!important;font-size:8px!important}.ds-h3-modebar .ds-h3-io-dropdown .ds-h3-res-menu.cols.open{gap:4px!important}.ds-h3-modebar .ds-h3-io-dropdown .ds-h3-res-col{min-width:110px!important}.ds-h3-prompt{width:100%;min-height:88px;box-sizing:border-box;background:#0d1217;color:#e5eef4;border:1px solid #40515e;border-radius:4px;padding:7px;resize:vertical}.ds-h3-prompt-panel{width:100%;box-sizing:border-box;border:0;border-radius:0;padding:0;display:flex;flex-direction:column;gap:6px;background:transparent;flex-shrink:0}.ds-h3-status{min-height:16px;color:#f3c67a;flex-shrink:0}.ds-h3-info-field{box-sizing:border-box;min-height:28px;border:1px solid #40515e;border-radius:4px;padding:6px 7px;background:#0d1217}.ds-h3-status.error{color:#ff6f6f;font-weight:700}.ds-h3-small{font-size:11px;color:#9fb3c2}.ds-h3-ruler{position:relative;height:19px;color:#8fa3b2;font-size:10px;white-space:nowrap;overflow:hidden}.ds-h3-ruler span{position:absolute;top:1px;border-left:1px solid #587084;padding-left:2px;height:16px}.ds-h3-track{position:relative;min-height:0;max-width:100%;overflow-x:auto;overflow-y:auto;background:#0b1015;border:1px solid #344452;border-radius:5px;padding:7px 6px 6px;flex-shrink:0}.ds-h3-track::before{content:none}.ds-h3-track-inner{position:relative;min-width:100%;height:360px;overflow:visible;background:repeating-linear-gradient(90deg,#111a21 0,#111a21 49px,#1b2933 50px)}.ds-h3-track-inner::after{content:'';position:absolute;left:var(--insert-x,-8px);top:0;height:100%;border-left:2px solid #f3c67a;pointer-events:none}.ds-h3-track-inner.over{outline:2px solid #8dd7ff;outline-offset:-2px}.ds-h3-timeline-lane{position:absolute;left:0;right:0;height:120px;box-sizing:border-box;border-bottom:1px solid #344452;cursor:pointer}.ds-h3-empty-slot{position:absolute;top:21px;height:88px;box-sizing:border-box;border:1px dashed #587084;border-radius:4px;display:flex;align-items:center;justify-content:center;color:#7890a0;font-size:10px;pointer-events:none}.ds-h3-timeline-lane.disabled .ds-h3-empty-slot{display:none}.ds-h3-timeline-lane.visual{top:0;background:rgba(17,30,39,.72)}.ds-h3-timeline-lane.audio{top:120px;background:rgba(22,49,36,.55)}.ds-h3-timeline-lane.selected{box-shadow:inset 0 0 0 2px #8dd7ff}.ds-h3-timeline-lane.disabled{background:rgba(51,55,60,.72);filter:grayscale(1);cursor:not-allowed}.ds-h3-timeline-lane.disabled::after{content:"Not supported by the selected mode";position:absolute;inset:0;display:flex;align-items:center;justify-content:center;color:#a1a8ad;font-size:11px;font-weight:600;background:rgba(0,0,0,.35);pointer-events:none}.ds-h3-lane-label{position:absolute;left:5px;top:2px;color:#8fa3b2;font-size:10px;text-transform:uppercase;pointer-events:none;z-index:1}.ds-h3-grip{position:absolute;top:0;width:11px;height:100%;cursor:ew-resize;background:rgba(255,255,255,.22);z-index:4}.ds-h3-grip.left{left:0;border-right:1px solid rgba(255,255,255,.65)}.ds-h3-grip.right{right:0;border-left:1px solid rgba(255,255,255,.65)}.ds-h3-clip{position:absolute;top:18px;height:48px;min-width:64px;box-sizing:border-box;border:1px solid #73c7ef;border-radius:4px;background:#1b4558;color:#e5eef4;padding:6px 14px 19px;cursor:grab;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.ds-h3-clip.image,.ds-h3-clip.video{min-width:112px!important;width:112px!important;height:112px;top:7px}.ds-h3-clip.audio{border-color:#7ecf9d;background:#254b38;top:7px;height:112px}.ds-h3-waveform{position:absolute;inset:22px 12px 55px;width:calc(100% - 24px);height:calc(100% - 77px);pointer-events:none;opacity:.9}.ds-h3-crop-marker,.ds-h3-audio-crop-marker{position:absolute;top:20px;bottom:18px;width:4px;background:#fff;box-shadow:0 0 4px #000;cursor:ew-resize;z-index:6}.ds-h3-crop-marker.start,.ds-h3-audio-crop-marker.start{background:#f3c67a}.ds-h3-crop-marker.end,.ds-h3-audio-crop-marker.end{background:#8dd7ff;transform:translateX(-4px)}.ds-h3-crop-readout{position:absolute;left:14px;right:14px;bottom:3px;font-size:10px;line-height:12px;color:#d9f5e2;background:rgba(0,0,0,.36);pointer-events:none;text-align:center;overflow:hidden;white-space:nowrap}.ds-h3-clip-close{position:absolute!important;right:2px;top:2px;width:18px;height:18px;padding:0!important;line-height:15px!important;font-size:16px;color:#fff!important;background:rgba(105,28,28,.9)!important;border-color:#f08080!important;z-index:5}.ds-h3-clip.video{border-color:#b887d8;background:#432e52}.ds-h3-clip.text{border-color:#83c98a;background:#27442d}
  `;
  style.textContent += `.ds-h3-prompt-toolbar{width:100%;box-sizing:border-box;flex-wrap:wrap;gap:6px;padding:6px;background:#0d1217;border:1px solid #344452;border-radius:6px}.ds-h3-prompt-toolbar .ds-h3-small{color:#9fb3c2;font-weight:600;margin-right:6px}.ds-h3-prompt-toolbar button{white-space:nowrap;transition:background .16s ease,box-shadow .16s ease}`;
  style.textContent += `.ds-h3-number-popover{position:fixed;z-index:10003;box-sizing:border-box;width:194px;padding:9px;display:flex;flex-direction:column;gap:7px;background:#111820;color:#dbe7f0;border:1px solid #5d7387;border-radius:8px;box-shadow:0 10px 25px rgba(0,0,0,.65);font:12px system-ui,sans-serif}.ds-h3-number-popover label{font-weight:600;color:#b7c8d5}.ds-h3-number-popover input{width:100%;box-sizing:border-box;padding:5px 7px;background:#0d1217;color:#dbe7f0;border:1px solid #40515e;border-radius:5px;font:inherit}.ds-h3-number-popover button{align-self:flex-end;padding:4px 12px;background:#273645;color:#e6f0f8;border:1px solid #5d7387;border-radius:999px;cursor:pointer}.ds-h3-number-popover button:hover{background:#354b5e;box-shadow:0 0 8px rgba(126,235,167,.35)}`;
  style.textContent += `.ds-h3-preview-overlay{position:fixed;inset:0;z-index:10001;display:flex;align-items:center;justify-content:center;background:rgba(8,10,14,.6)}.ds-h3-preview-panel{width:min(600px,90vw);max-height:85vh;display:flex;flex-direction:column;background:#111820;border:1px solid #40515e;border-radius:10px;overflow:hidden;box-shadow:0 8px 32px #000}.ds-h3-preview-header,.ds-h3-preview-meta{padding:8px 12px;background:#0d1217;color:#dbe7f0}.ds-h3-preview-header{display:flex;justify-content:space-between;border-bottom:1px solid #344452}.ds-h3-preview-body{padding:12px;background:#090d11;display:flex;justify-content:center}.ds-h3-preview-media{max-width:100%;max-height:40vh;object-fit:contain}.ds-h3-preview-controls{padding:8px 12px;background:#0d1217;display:flex;flex-direction:column;gap:6px}.ds-h3-preview-row{display:flex;align-items:center;gap:6px;flex-wrap:wrap;font-size:11px;color:#9fb3c2}.ds-h3-preview-row input[type="number"]{width:60px;padding:2px 4px;background:#111a21;color:#dbe7f0;border:1px solid #40515e;border-radius:3px}.ds-h3-preview-row input[type="text"],.ds-h3-preview-row textarea{flex:1;min-width:150px;padding:3px 5px;background:#111a21;color:#dbe7f0;border:1px solid #40515e;border-radius:3px;font-size:11px}.ds-h3-preview-row textarea{resize:vertical;min-height:30px}.ds-h3-preview-meta{font-size:11px;color:#9fb3c2;border-top:1px solid #344452}`;
  style.textContent += `.ds-h3-refmod-overlay{position:fixed;inset:0;z-index:10002;display:flex;align-items:center;justify-content:center;padding:24px;background:rgba(5,9,13,.76);backdrop-filter:blur(3px);box-sizing:border-box}.ds-h3-refmod-panel{width:min(920px,96vw);max-height:min(860px,92vh);display:flex;flex-direction:column;overflow:hidden;background:#101820;color:#dbe7f0;border:1px solid #416079;border-radius:10px;box-shadow:0 18px 60px rgba(0,0,0,.72);font:12px system-ui,sans-serif}.ds-h3-refmod-header{display:flex;justify-content:space-between;gap:24px;padding:18px 20px;background:#0b1218;border-bottom:1px solid #2d4558}.ds-h3-refmod-header h2{margin:0 0 5px;font-size:18px;color:#f0f7fb}.ds-h3-refmod-header p{margin:0;max-width:650px;color:#91a9ba;line-height:1.45}.ds-h3-refmod-close{width:32px;height:32px;padding:0;border:1px solid #405b6e;border-radius:5px;background:#16232d;color:#b9ccd9;font-size:22px;cursor:pointer}.ds-h3-refmod-content{display:flex;flex:1 1 auto;min-height:0;flex-direction:column;gap:10px;padding:16px 20px;overflow:auto;scrollbar-gutter:stable}.ds-h3-refmod-help{display:flex;flex-direction:column;gap:3px;padding:10px 12px;background:#0d2027;border-left:3px solid #56a7c7;color:#93acbb}.ds-h3-refmod-help strong{color:#ccebf5}.ds-h3-refmod-card{flex-shrink:0;border:1px solid #314b5d;border-radius:7px;background:#111c24;overflow:hidden}.ds-h3-refmod-cardhead{display:flex;align-items:center;gap:10px;padding:9px 12px;background:#0c151c;border-bottom:1px solid #2a404f}.ds-h3-refmod-cardhead h3{margin:0;font-size:13px}.ds-h3-refmod-cardhead code{color:#7ee19d}.ds-h3-refmod-cardhead .ds-h3-refmod-insert{margin-left:0;min-height:0;padding:4px 8px}.ds-h3-refmod-cardhead .ds-h3-refmod-remove{margin-left:auto}.ds-h3-refmod-grid{display:flex;flex-direction:column}.ds-h3-refmod-field{display:grid;grid-template-columns:140px minmax(180px,1fr) minmax(220px,1.25fr);gap:14px;align-items:center;min-width:0;padding:10px 12px;border-top:1px solid rgba(49,75,93,.7)}.ds-h3-refmod-field:first-child{border-top:0}.ds-h3-refmod-field strong{font-size:11px;color:#dce9ef}.ds-h3-refmod-field>span:not(.ds-h3-refmod-toggle){min-height:0;color:#829ba9;font-size:10px;line-height:1.4}.ds-h3-refmod-field select,.ds-h3-refmod-field input[type="number"],.ds-h3-refmod-field textarea{box-sizing:border-box;width:100%;min-width:0;padding:7px 8px;background:#091117;color:#e4edf2;border:1px solid #38556a;border-radius:4px}.ds-h3-refmod-field textarea{resize:vertical;min-height:72px}.ds-h3-refmod-field:has(textarea){min-height:92px}.ds-h3-refmod-toggle{display:flex;align-items:center;gap:7px;min-height:32px}.ds-h3-refmod-button{justify-content:space-between}.ds-h3-refmod-badge{margin-left:auto;padding:2px 6px;border-radius:999px;background:#173b29;color:#83e7a7;font-size:10px;font-weight:700;text-transform:none;letter-spacing:0}.ds-h3-refmod-panel button{padding:6px 10px;background:#172833;color:#dceaf1;border:1px solid #3d6075;border-radius:4px;cursor:pointer}.ds-h3-refmod-panel button:hover:not(:disabled){background:#203a49;border-color:#61a1c2}.ds-h3-refmod-panel button:disabled{opacity:.4;cursor:not-allowed}.ds-h3-refmod-add{align-self:flex-start}.ds-h3-refmod-insert{min-height:32px}.ds-h3-refmod-footer{display:flex;align-items:center;justify-content:space-between;padding:11px 20px;background:#0b1218;border-top:1px solid #2d4558;color:#91a9ba}@media(max-width:720px){.ds-h3-refmod-overlay{padding:8px}.ds-h3-refmod-field{grid-template-columns:1fr;gap:5px;align-items:start}.ds-h3-refmod-field>span:not(.ds-h3-refmod-toggle){margin-bottom:3px}}`;
  style.textContent += `
    .ds-h3-docs{font-weight:700;min-width:26px;padding:4px 8px!important}.ds-h3-ruler{display:none}.ds-h3-clip.refmod{border:2px solid #7ee19d;box-shadow:0 0 8px rgba(126,225,157,.4)}.ds-h3-refmod-badge{position:absolute;left:5px;bottom:22px;z-index:5;padding:1px 5px;border-radius:3px;background:#7ee19d;color:#0d1217;font-size:10px;font-weight:800;pointer-events:none}.ds-h3-refmod-badge-inline{position:absolute;right:8px;top:50%;transform:translateY(-50%);padding:1px 6px;border-radius:999px;background:#7ee19d;color:#0d1217;font-size:10px;font-weight:800;pointer-events:none}.ds-h3-refmod-strength{position:absolute;left:5px;top:22px;z-index:5;padding:1px 4px;border-radius:3px;background:rgba(0,0,0,.6);color:#7ee19d;font-size:9px;pointer-events:none}.ds-h3-clip.video{width:var(--clip-width)!important;min-width:180px!important}.ds-h3-clip-identity{position:absolute;left:5px;top:4px;z-index:5;padding:1px 4px;border-radius:3px;background:rgba(0,0,0,.65);color:#fff;font-size:10px;font-weight:700;pointer-events:none}.ds-h3-video-scale{position:absolute;left:12px;right:12px;top:27px;height:44px;pointer-events:none;opacity:.8;background:repeating-linear-gradient(90deg,rgba(216,174,245,.82) 0,rgba(216,174,245,.82) 1px,transparent 1px,transparent 12px),linear-gradient(transparent 48%,rgba(216,174,245,.7) 49%,rgba(216,174,245,.7) 52%,transparent 53%)}.ds-h3-prompt-panel{min-height:120px;overflow:visible}.ds-h3-prompt-field{position:relative;flex:none;min-height:90px}.ds-h3-prompt-panel .ds-h3-prompt-field>.ds-h3-prompt{height:100%;min-height:0;padding-bottom:16px;resize:none}.ds-h3-prompt-field-resizer{position:absolute;bottom:0;left:0;width:100%;height:12px;cursor:ns-resize;display:flex;justify-content:center;align-items:flex-end;padding-bottom:4px;box-sizing:border-box;z-index:2;touch-action:none}.ds-h3-prompt-field-resizer::after{content:"";width:40px;height:4px;background:rgba(255,255,255,.16);border-radius:2px}.ds-h3-prompt-field-resizer:hover::after,.ds-h3-prompt-field-resizer.active::after{background:rgba(141,215,255,.8)}
    .ds-h3-video-stream-controls{position:absolute;right:5px;top:4px;z-index:7;display:flex;gap:3px}.ds-h3-clip.selected .ds-h3-video-stream-controls{right:24px}.ds-h3-video-stream-controls button{min-width:24px;padding:3px 6px!important;font-size:11px;line-height:14px;background:rgba(10,17,23,.85)!important}.ds-h3-video-stream-controls button.active{background:rgba(125,82,188,.9)!important;border-color:#d4b3ff;color:#fff}.ds-h3-lock-icon{position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);z-index:8;font-size:39px;color:#f3c67a;text-shadow:0 0 4px rgba(0,0,0,.9);pointer-events:none}.ds-h3-clip.audio-echo{cursor:default}.ds-h3-edit-btn{position:absolute;right:5px;bottom:5px;z-index:7;font-size:14px;padding:3px 6px!important;border-radius:3px!important;background:rgba(20,35,45,.8)!important;border-color:rgba(100,150,180,.5)!important}.ds-h3-empty-slot{display:flex;align-items:center;justify-content:center;font-size:22px;font-weight:700;color:#7eeba7;border:1.5px dashed #7eeba7;border-radius:6px;cursor:pointer;box-sizing:border-box;background:rgba(126,235,167,.06);transition:all .15s ease;pointer-events:auto}.ds-h3-empty-slot:hover{background:rgba(126,235,167,.18);border-color:#bff3d0;color:#d4ffe1;box-shadow:0 0 14px rgba(126,235,167,.45);transform:scale(1.02)}.ds-h3-empty-slot-dead{font-size:11px;font-weight:600;color:#6b7a85;border-color:#4a5762;background:rgba(90,100,110,.06);cursor:not-allowed}.ds-h3-empty-slot-dead:hover{background:rgba(90,100,110,.1);border-color:#6b7a85;color:#8b99a3;box-shadow:none;transform:none}.ds-h3-clip.locked{opacity:.55;filter:grayscale(.4);cursor:not-allowed}.ds-h3-timeline-lane.disabled .ds-h3-empty-slot{opacity:.15;cursor:not-allowed;pointer-events:none}.ds-h3-timeline-lane.audio .ds-h3-empty-slot{color:#5b8dd9;border-color:#5b8dd9;background:rgba(91,141,217,.06)}.ds-h3-timeline-lane.audio .ds-h3-empty-slot:hover{background:rgba(91,141,217,.18);border-color:#8bb4f0;color:#b3d4fc;box-shadow:0 0 14px rgba(91,141,217,.45)}.ds-h3-prompt-panel.disabled{opacity:.5;filter:grayscale(.55)}.ds-h3-prompt-panel.disabled textarea,.ds-h3-prompt-panel.disabled input,.ds-h3-prompt-panel.disabled button{pointer-events:none}.ds-h3-ext-note{font-weight:600;color:#7ec8f0}.ds-h3-prompt-mode-btn{white-space:nowrap}.ds-h3-modebar .ds-h3-prompt-mode-btn.active{background:rgba(126,235,167,.14)!important;color:#d7ffe3!important;border-color:rgba(126,235,167,.9)!important;box-shadow:0 0 8px rgba(126,235,167,.45);font-weight:700}.ds-h3-global-prompt{min-height:140px}
  `;
  style.textContent += `.ds-h3-res-field{display:flex;flex-direction:column;gap:3px;min-width:150px;font-size:10px;font-weight:600;letter-spacing:.4px;color:#8fb3d6;text-transform:uppercase}.ds-h3-res-control{display:flex;position:relative}.ds-h3-res-select{position:absolute;inset:0;width:100%;opacity:0;pointer-events:none}.ds-h3-res-btn{position:relative;width:100%;display:flex;align-items:center;gap:8px;box-sizing:border-box;min-height:30px;padding:0 9px;background:#16283a;border:1px solid #2f5478;border-radius:5px;color:#d6ebff;font:12px system-ui,sans-serif;cursor:pointer;text-align:left;transition:background .16s ease,border-color .16s ease,box-shadow .16s ease}.ds-h3-res-btn:hover:not(:disabled){background:#1d3550;border-color:#3f79b4;box-shadow:0 0 9px rgba(74,144,217,.28)}.ds-h3-res-btn:focus-visible{outline:none;border-color:#4f97d6;box-shadow:0 0 0 2px rgba(74,144,217,.35)}.ds-h3-res-btn:disabled{opacity:.4;cursor:not-allowed}.ds-h3-res-label{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.ds-h3-res-caret{flex:none;color:#6fa8e0;font-size:9px;transition:transform .18s ease}.ds-h3-res-btn[aria-expanded="true"] .ds-h3-res-caret{transform:rotate(180deg)}.ds-h3-res-swatch{flex:none;display:flex;align-items:center;justify-content:center;width:20px;height:20px}.ds-h3-res-swatch-box{background:#3f79b4;border:1px solid #9fd0ff;border-radius:1px;box-shadow:inset 0 0 4px rgba(0,0,0,.4);transition:background .16s ease,border-color .16s ease,box-shadow .16s ease}.ds-h3-res-btn:hover:not(:disabled) .ds-h3-res-swatch-box,.ds-h3-res-btn[aria-expanded="true"] .ds-h3-res-swatch-box{background:#5b9be0;border-color:#c4e4ff}.ds-h3-res-menu{position:absolute;top:calc(100% + 4px);left:0;z-index:2500;min-width:100%;max-height:290px;overflow-y:auto;padding:4px;background:#101c28;border:1px solid #35618f;border-radius:6px;box-shadow:0 10px 30px rgba(0,0,0,.65);display:none}.ds-h3-res-menu.open{display:block}.ds-h3-res-menu.grid.open{display:grid;gap:2px}.ds-h3-res-menu.grid .ds-h3-res-item-label{white-space:normal;overflow-wrap:anywhere}.ds-h3-res-menu[data-place="up"]{top:auto;bottom:calc(100% + 4px)}.ds-h3-res-item{display:flex;align-items:center;gap:8px;width:100%;box-sizing:border-box;padding:6px 9px;background:transparent;border:0;border-radius:4px;color:#cfe3f7;font:12px system-ui,sans-serif;cursor:pointer;text-align:left;transition:background .12s ease,color .12s ease,box-shadow .12s ease}.ds-h3-res-item:hover{background:rgba(74,144,217,.24);color:#fff;box-shadow:inset 0 0 0 1px rgba(96,168,232,.35)}.ds-h3-res-item.active{background:rgba(74,144,217,.34);color:#fff;font-weight:600;box-shadow:inset 0 0 0 1px rgba(120,190,255,.55)}.ds-h3-res-item.active:hover{background:rgba(74,144,217,.44)}.ds-h3-res-item-label{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.ds-h3-res-num{width:100%;box-sizing:border-box;height:30px;padding:0 8px;background:#16283a;border:1px solid #2f5478;border-radius:5px;color:#d6ebff;font:12px system-ui,sans-serif;transition:background .16s ease,border-color .16s ease,box-shadow .16s ease}.ds-h3-res-num:hover:not(:disabled){background:#1d3550;border-color:#3f79b4}.ds-h3-res-num:focus{outline:none;border-color:#4f97d6;box-shadow:0 0 0 2px rgba(74,144,217,.3)}.ds-h3-res-num:disabled{opacity:.4;cursor:not-allowed}.ds-h3-res-menu.cols.open{display:flex;align-items:flex-start;gap:7px}.ds-h3-res-col{display:flex;flex-direction:column;gap:2px;min-width:84px}.ds-h3-res-col-title{font-size:9px;font-weight:700;letter-spacing:.5px;text-transform:uppercase;color:#6fa8e0;padding:1px 9px 3px;border-bottom:1px solid #2f5478;margin-bottom:2px}.ds-h3-res-menu.cols .ds-h3-res-item{white-space:nowrap}`;
  style.textContent += `.ds-h3-clip.refmod .ds-h3-grip,.ds-h3-clip.refmod .ds-h3-crop-marker,.ds-h3-clip.refmod .ds-h3-audio-crop-marker,.ds-h3-clip.refmod .ds-h3-crop-readout{display:none!important}.ds-h3-clip.refmod .ds-h3-waveform{pointer-events:none}`;
  style.textContent += `.ds-h3-continuity-row select,.ds-h3-continuity-row input:not([type="checkbox"]){box-sizing:border-box;max-width:100%;padding:4px 6px;background:#111a21;color:#dbe7f0;border:1px solid #40515e;border-radius:4px;font:inherit}.ds-h3-continuity-overlay{position:fixed;inset:0;z-index:10002;display:flex;align-items:center;justify-content:center;padding:20px;box-sizing:border-box;background:rgba(5,9,13,.76);backdrop-filter:blur(3px)}.ds-h3-continuity-panel{width:min(540px,96vw);max-height:90vh;display:flex;flex-direction:column;background:#101820;color:#dbe7f0;border:1px solid #775032;border-radius:10px;box-shadow:0 18px 60px rgba(0,0,0,.72);font:12px system-ui,sans-serif}.ds-h3-continuity-header{display:flex;align-items:center;justify-content:space-between;padding:12px 16px;border-bottom:1px solid #624027;font-size:16px;font-weight:700}.ds-h3-continuity-header button,.ds-h3-continuity-content button{border-radius:999px;background:#251a12;color:#e7c4a2;border:1px solid #775032;padding:5px 10px;cursor:pointer}.ds-h3-continuity-content{display:flex;flex-direction:column;align-items:flex-start;gap:12px;overflow:auto;padding:16px}.ds-h3-continuity-content label{display:flex;align-items:center;gap:6px}.ds-h3-continuity-content input:not([type="checkbox"]),.ds-h3-continuity-content select{box-sizing:border-box;max-width:100%;padding:5px 7px;background:#111a21;color:#dbe7f0;border:1px solid #40515e;border-radius:4px;font:inherit}.ds-h3-continuity-content .ds-h3-continuity-info{color:#baaa9c;white-space:pre-wrap}`;
  document.head.appendChild(style);
}

function parseState(value) { try { const s = JSON.parse(value || "{}"); return { ...DEFAULT_STATE, ...s, items: Array.isArray(s.items) ? s.items : [], prompt_blocks: Array.isArray(s.prompt_blocks) ? s.prompt_blocks : [] }; } catch { return structuredClone(DEFAULT_STATE); } }
function textValue(value) { return typeof value === "string" ? value.trim() : ""; }
function builderHasContent(builder) {
  if (!builder || typeof builder !== "object") return false;
  if (textValue(builder.simple_prompt) || textValue(builder.imd) || textValue(builder.soundscape) || (textValue(builder.music) && textValue(builder.music) !== "N/A")) return true;
  const ref = builder.ref;
  return !!(ref && typeof ref === "object" && (
    ["subject_definitions", "summary", "retention_analysis", "detailed_description", "soundscape"].some(key => textValue(ref[key])) ||
    (textValue(ref.music) && textValue(ref.music) !== "N/A") ||
    (Array.isArray(ref.subject_defs) && ref.subject_defs.length) || (Array.isArray(ref.retention) && ref.retention.length)
  ));
}
function legacyPrompt(state, widgetPrompt) {
  for (const candidate of [state?.resolved_prompt, state?.full_prompt]) if (textValue(candidate)) return textValue(candidate);
  const global = textValue(widgetPrompt) || textValue(state?.prompt);
  const blocks = Array.isArray(state?.prompt_blocks) ? [...state.prompt_blocks].sort((a, b) => (Number(a?.start) || 0) - (Number(b?.start) || 0) || (Number(a?.order) || 0) - (Number(b?.order) || 0)) : [];
  return [global, ...blocks.filter(block => block?.enabled !== false).map(block => textValue(block?.text)).filter(Boolean)].filter(Boolean).join("\n");
}
function viewUrl(path) { return api.apiURL(`/view?filename=${encodeURIComponent(path)}&type=input`); }
function count(state, type) { return state.items.filter(i => i.enabled !== false && i.type === type).length; }
function idFor(type, n) { return `${type}-${Date.now()}-${n}`; }
function mediaTypeFor(file) {
  const mimeType = String(file.type || "").toLowerCase();
  if (mimeType.startsWith("image/")) return "image";
  if (mimeType.startsWith("video/")) return "video";
  if (mimeType.startsWith("audio/")) return "audio";
  const extension = String(file.name || "").split(".").pop().toLowerCase();
  if (IMAGE_EXTENSIONS.has(extension)) return "image";
  if (VIDEO_EXTENSIONS.has(extension)) return "video";
  return AUDIO_EXTENSIONS.has(extension) ? "audio" : null;
}
function wavDurationFromBuffer(buffer) {
  const data = new DataView(buffer);
  if (data.byteLength < 12 || data.getUint32(0, false) !== 0x52494646 || data.getUint32(8, false) !== 0x57415645) return null;
  let byteRate = null;
  let dataSize = null;
  for (let offset = 12; offset + 8 <= data.byteLength;) {
    const chunk = data.getUint32(offset, false);
    const size = data.getUint32(offset + 4, true);
    const contentOffset = offset + 8;
    if (contentOffset + size > data.byteLength) return null;
    if (chunk === 0x666d7420 && size >= 16) byteRate = data.getUint32(contentOffset + 8, true);
    if (chunk === 0x64617461) dataSize = size;
    offset = contentOffset + size + (size & 1);
  }
  return byteRate && dataSize !== null ? dataSize / byteRate : null;
}
function mediaLabel(item) {
  const name = String(item.value || "media").split("/").pop();
  const prompt = String(item.prompt || "").trim().replace(/\s+/g, " ");
  const promptPreview = prompt ? ` · “${prompt.slice(0, 42)}${prompt.length > 42 ? "…" : ""}”` : "";
  if (item.type === "image") return `${name}${promptPreview}`;
  const duration = Number(item.duration);
  const durationText = Number.isFinite(duration) ? ` · ${duration.toFixed(2)}s` : "";
  const trim = (item.type === "video" || item.type === "audio") && (Number(item.trim_start) > 0 || item.trim_end != null)
    ? ` · crop L ${Number(item.trim_start || 0).toFixed(2)}s / R ${item.trim_end == null ? "end" : `${Number(item.trim_end).toFixed(2)}s`}` : "";
  return `${name}${durationText}${trim}${promptPreview}`;
}

const mediaReferenceName = type => type === "image" ? "Picture" : type === "video" ? "Video" : type === "audio" ? "Audio" : "Media";

async function uploadFile(file, status) {
  const form = new FormData();
  form.append("image", file, file.name);
  form.append("type", "input");
  form.append("overwrite", "false");
  status.textContent = `Uploading ${file.name}…`;
  const response = await api.fetchApi("/upload/image", { method: "POST", body: form });
  if (!response.ok) throw new Error(`upload failed (${response.status})`);
  const result = await response.json();
  return result.subfolder ? `${result.subfolder}/${result.name}` : result.name;
}

function insertAtCursor(textarea, text) {
  const start = textarea.selectionStart || 0;
  const end = textarea.selectionEnd || 0;
  textarea.value = textarea.value.slice(0, start) + text + textarea.value.slice(end);
  textarea.selectionStart = textarea.selectionEnd = start + text.length;
  textarea.focus();
  textarea.dispatchEvent(new Event("input", { bubbles: true }));
  textarea.dispatchEvent(new Event("change", { bubbles: true }));
}

function createBuilderField(label, value, opts = {}, fieldHeights = {}) {
  const wrapper = document.createElement("div");
  wrapper.className = "ds-h3-prompt-field";
  wrapper.style.display = "flex"; wrapper.style.flexDirection = "column"; wrapper.style.gap = "2px"; wrapper.style.position = "relative";
  const key = opts.fieldKey || "";
  if (opts.dataAttr) wrapper.dataset.ref2vaTarget = opts.dataAttr;
  if (label) { const lbl = document.createElement("div"); lbl.className = "ds-h3-small"; lbl.textContent = label; wrapper.appendChild(lbl); }
  const area = document.createElement(opts.tag || "textarea");
  area.className = opts.class || "ds-h3-prompt";
  area.rows = opts.rows || 3;
  area.placeholder = opts.placeholder || "";
  area.value = value || "";
  area.dataset.h3FieldKey = key || label;
  if (opts.onChange) area.onchange = e => opts.onChange(e.target.value);
  wrapper.appendChild(area);
  const resizer = document.createElement("div");
  resizer.className = "ds-h3-prompt-field-resizer";
  let pointerId = null, startY = 0, startH = 0, scaleY = 1;
  resizer.addEventListener("pointerdown", ev => {
    if (ev.button !== 0) return;
    ev.preventDefault(); ev.stopPropagation();
    pointerId = ev.pointerId; startY = ev.clientY; startH = area.offsetHeight;
    // Pointer coordinates include graph zoom; CSS heights do not. Measure the
    // actual transform instead of assuming a particular canvas zoom.
    scaleY = area.getBoundingClientRect().height / startH || 1;
    resizer.setPointerCapture(pointerId);
  });
  resizer.addEventListener("pointermove", ev => {
    if (ev.pointerId !== pointerId) return;
    const height = Math.max(60, startH + (ev.clientY - startY) / scaleY);
    area.style.height = `${height}px`; if (key) fieldHeights[key] = height;
  });
  const finishResize = ev => {
    if (pointerId === null || ev.pointerId !== pointerId) return;
    const captured = pointerId; pointerId = null;
    if (resizer.hasPointerCapture(captured)) resizer.releasePointerCapture(captured);
    resizer.dispatchEvent(new CustomEvent("dasiwa-h3-field-resized", { bubbles: true }));
  };
  for (const event of ["pointerup", "pointercancel", "lostpointercapture"]) resizer.addEventListener(event, finishResize);
  wrapper.appendChild(resizer);
  if (key) {
    const saved = Number(fieldHeights[key]);
    if (Number.isFinite(saved) && saved >= 60) area.style.height = `${saved}px`;
  }
  return wrapper;
}

const DIRECTOR_WIDGETS = ["mode", "prompt", "duration", "timeline_data", "builder_state"];

function install(node) {
  if (node.__dasiwaH3Installed) return;
  // Another pack's node, or a placeholder for a missing one, must not get this editor.
  if (!DIRECTOR_WIDGETS.every(name => node.widgets?.some(w => w.name === name))) return;
  node.__dasiwaH3Installed = true;
  let nodeRemoved = false;
  installStyles();
  if (!window.__dasiwaH3MenuCloseInstalled) { window.__dasiwaH3MenuCloseInstalled = true; window.addEventListener("pointerdown", event => { const open = document.querySelector(".ds-h3-res-menu.open"); if (open && !open.parentElement.contains(event.target)) open.classList.remove("open"); }, true); }
  const dataWidget = node.widgets?.find(w => w.name === "timeline_data");
  dataWidget.hidden = true; dataWidget.options = { ...(dataWidget.options || {}), hidden: true };
  dataWidget.draw = () => {}; dataWidget.computeSize = () => [0, -4];
  let state = parseState(dataWidget.value);
  // Resized prompt text-box heights, kept per node so a re-render (media add,
  // mode/resolution change, workflow reload) restores the user's layout.
  const fieldHeights = {};
  for (const [key, value] of Object.entries(state.field_heights || {})) {
    const height = Number(value);
    if (Number.isFinite(height) && height >= 60) fieldHeights[key] = height;
  }
  const mode = () => node.widgets?.find(w => w.name === "mode")?.value || "FL2VA";
  let builderState = state.builder_state && typeof state.builder_state === "object" ? { ...DEFAULT_BUILDER_STATE(mode()), ...state.builder_state, ref: { ...DEFAULT_BUILDER_STATE(mode()).ref, ...(state.builder_state.ref || {}) } } : DEFAULT_BUILDER_STATE(mode());
  builderState.mode = mode();
  const isNaSentinel = v => typeof v === "string" && v.trim() === "N/A";
  if (isNaSentinel(builderState.music)) builderState.music = "";
  if (builderState.ref && isNaSentinel(builderState.ref.music)) builderState.ref.music = "";
  const builderWidget = node.widgets?.find(w => w.name === "builder_state");
  if (builderWidget) { builderWidget.hidden = true; builderWidget.draw = () => {}; builderWidget.computeSize = () => [0, -4]; }
  const modeWidget = node.widgets?.find(w => w.name === "mode");
  if (modeWidget) { modeWidget.hidden = true; modeWidget.draw = () => {}; modeWidget.computeSize = () => [0, -4]; }
  const widthWidget = node.widgets?.find(w => w.name === "width");
  const heightWidget = node.widgets?.find(w => w.name === "height");
  for (const widget of [widthWidget, heightWidget]) { if (widget) { widget.hidden = true; widget.draw = () => {}; widget.computeSize = () => [0, -4]; } }
  const promptWidget = node.widgets?.find(w => w.name === "prompt"); if (promptWidget) { promptWidget.hidden = true; promptWidget.draw = () => {}; promptWidget.computeSize = () => [0, -4]; }
  function migrateLegacyExternalPromptInput() {
    const legacyIndex = node.inputs?.findIndex(input => input.name === "external_prompt") ?? -1;
    if (legacyIndex < 0) return;
    const overwriteIndex = node.inputs?.findIndex(input => input.name === "external_prompt_overwrite") ?? -1;
    const legacy = node.inputs[legacyIndex];
    if (overwriteIndex >= 0) {
      const overwrite = node.inputs[overwriteIndex];
      if (legacy.link != null && overwrite.link == null) {
        node.removeInput(overwriteIndex);
        legacy.name = "external_prompt_overwrite";
        return;
      }
      node.removeInput(legacyIndex);
      return;
    }
    legacy.name = "external_prompt_overwrite";
  }
  migrateLegacyExternalPromptInput();
  const externalPromptWidget = () => node.widgets?.find(w => w.name === "external_prompt_overwrite");
  const externalPromptInput = () => node.inputs?.find(i => i.name === "external_prompt_overwrite");
  const externalCanvasInput = name => node.inputs?.find(i => i.name === name);
  const hasExternalCanvas = () => externalCanvasInput("external_width_overwrite")?.link != null && externalCanvasInput("external_height_overwrite")?.link != null;
  const hasExternalPrompt = () => {
    if (externalPromptInput()?.link != null) return true;
    const w = externalPromptWidget();
    return Boolean(w && String(w.value || "").trim().length > 0);
  };
  let lastExternalPromptLinked = hasExternalPrompt();
  let lastExternalCanvasLinked = hasExternalCanvas();
  const status = document.createElement("div"); status.className = "ds-h3-status ds-h3-info-field"; status.textContent = ""; status.style.display = "none";
  const timeline = document.createElement("div"); timeline.className = "ds-h3 ds-h3-root"; timeline.tabIndex = 0;
  // Vue stretches the widget host. Keep intrinsic content in a separate block
  // so allocated empty space can never become the next preferred height.
  const timelineHost = document.createElement("div");
  timelineHost.style.cssText = "width:100%;min-width:0;box-sizing:border-box;flex:0 0 auto;";
  timelineHost.append(timeline);
  timeline.addEventListener("dasiwa-h3-field-resized", () => {
    emit();
    syncNodeBounds("fit");
  });
  timeline.addEventListener("wheel", event => {
    const openMenu = event.target instanceof Element ? event.target.closest(".ds-h3-res-menu.open") : null;
    if (openMenu && openMenu.scrollHeight > openMenu.clientHeight) return;
    const canvas = app.canvas?.canvas;
    if (!canvas) return;
    event.preventDefault();
    canvas.dispatchEvent(new WheelEvent("wheel", {
      bubbles: true, cancelable: true, clientX: event.clientX, clientY: event.clientY,
      deltaX: event.deltaX, deltaY: event.deltaY, deltaZ: event.deltaZ,
      deltaMode: event.deltaMode, ctrlKey: event.ctrlKey, shiftKey: event.shiftKey,
      altKey: event.altKey, metaKey: event.metaKey,
    }));
  }, { passive: false });
  const setStatus = (message, isError = false) => { status.textContent = message; status.style.display = message ? "" : "none"; status.setAttribute("role", isError ? "alert" : "status"); status.classList.toggle("error", isError); requestAnimationFrame(() => syncNodeBounds("fit")); };
  function migratePromptToSingleField() {
    if (builderState.prompt_mode === "structured" || typeof builderState.simple_prompt !== "string") {
      const preserved = legacyPrompt(state, promptWidget?.value);
      if (!preserved && mode() === "REF2VA" && builderHasContent(builderState)) {
        const ref = builderState.ref || {};
        if (!ref.subject_definitions && Array.isArray(ref.subject_defs)) ref.subject_definitions = ref.subject_defs.map(row => row?.text).filter(Boolean).join("\n");
        if (!ref.summary && ref.summary_text) ref.summary = `[${(ref.summary_types || ["reference generation"]).join(" + ")}] ${ref.summary_text}`;
        if (!ref.retention_analysis && Array.isArray(ref.retention)) ref.retention_analysis = ref.retention.map(row => `${row.label || ""}${row.context ? ` (${row.context})` : ""}: ${row.marker || ""} - ${row.note || ""}`).join("\n");
        if (!ref.detailed_description) ref.detailed_description = [ref.style_line, ref.detail].filter(Boolean).join("\n");
      }
      builderState.simple_prompt = preserved || (builderHasContent(builderState) ? builderPromptForWidget({ ...builderState, simple_prompt: undefined }, mode()) : "");
    }
    builderState.prompt_mode = "simple";
  }
  migratePromptToSingleField();
  const emit = () => { if (loadingGraph) return; continuityState(); builderState.mode = mode(); const duration = Number(node.widgets?.find(w => w.name === "duration")?.value); if (Number.isFinite(duration)) builderState.duration = duration; const resolved = builderPromptForWidget(builderState, mode()); if (promptWidget && promptWidget.value !== resolved) { promptWidget.value = resolved; promptWidget.callback?.(resolved); } state.field_heights = { ...fieldHeights }; state.builder_state = builderState; state.resolved_prompt = resolved; dataWidget.value = JSON.stringify(state); dataWidget.callback?.(dataWidget.value); if (builderWidget) { builderWidget.value = JSON.stringify(builderState); builderWidget.callback?.(builderWidget.value); } node.graph?.setDirtyCanvas(true, true); };
  const refModLibrary = { loaded: false, loading: false, entries: [], error: "" };
  let refModPromptField = null;
  let refModActiveBadge = null;
  const updateRefModActiveBadge = () => { const active = (state.refmods || []).filter(row => row.enabled !== false && row.name && Number(row.strength) !== 0).length; if (refModActiveBadge) refModActiveBadge.textContent = `${active} active`; };
  let activeRefModOverlayCleanup = null;
  let activeRefModLibraryRefresh = null;
  let activeRefModExportCleanup = null;
  let closeClipAssembly = null;
  function openRefModExport() {
    if (nodeRemoved) return;
    activeRefModExportCleanup?.();
    emit();
    activeRefModExportCleanup = openDaSiWaRefModExport({
      api, app, node, snapshot: structuredClone(state), viewUrl,
      isRemoved: () => nodeRemoved,
      onStatus: setStatus,
      onSaved: async result => {
        const response = await api.fetchApi("/api/dasiwa/refmods");
        if (!response.ok) throw new Error(`Saved ${result.name}, but library refresh failed.`);
        const entries = await response.json();
        if (!entries.some(entry => entry.name === result.name)) {
          throw new Error(`Saved ${result.name} was not found in the RefMod library.`);
        }
        refModLibrary.entries = entries;
        refModLibrary.loaded = true;
        refModLibrary.error = "";
        if (!nodeRemoved) {
          setStatus([result.message, ...(result.warnings || [])].join("\n"));
          render();
        }
      },
    });
  }
  const onRefModReloadKey = event => {
    if (event.key.toLowerCase() !== "r" || event.ctrlKey || event.metaKey || event.altKey || /^(INPUT|TEXTAREA|SELECT)$/.test(event.target?.tagName || "")) return;
    refModLibrary.loaded = false; refModLibrary.error = "";
    activeRefModLibraryRefresh?.();
  };
  document.addEventListener("keydown", onRefModReloadKey);
  function openRefModOverlay(trigger) {
    if (document.querySelector(".ds-h3-refmod-overlay")) return;
    const overlay = document.createElement("div"); overlay.className = "ds-h3-refmod-overlay"; overlay.setAttribute("role", "dialog"); overlay.setAttribute("aria-modal", "true"); overlay.setAttribute("aria-labelledby", "ds-h3-refmod-title");
    const panel = document.createElement("section"); panel.className = "ds-h3-refmod-panel";
    const header = document.createElement("header"); header.className = "ds-h3-refmod-header";
    const heading = document.createElement("div");
    const title = document.createElement("h2"); title.id = "ds-h3-refmod-title"; title.textContent = "Saved RefMod references";
    const intro = document.createElement("p"); intro.textContent = "Attach reusable H3 reference latents to stable prompt tags. Selections and descriptions are saved with this workflow.";
    heading.append(title, intro);
    const close = document.createElement("button"); close.type = "button"; close.className = "ds-h3-refmod-close"; close.textContent = "×"; close.title = "Close RefMod settings"; close.setAttribute("aria-label", "Close RefMod settings");
    header.append(heading, close);
    const content = document.createElement("div"); content.className = "ds-h3-refmod-content";
    const footer = document.createElement("footer"); footer.className = "ds-h3-refmod-footer";
    const count = document.createElement("span");
    const done = document.createElement("button"); done.type = "button"; done.textContent = "Done";
    footer.append(count, done); panel.append(header, content, footer); overlay.append(panel); document.body.append(overlay);
    const closeOverlay = () => { document.removeEventListener("keydown", onKey); overlay.remove(); activeRefModLibraryRefresh = null; activeRefModOverlayCleanup = null; trigger?.focus(); };
    const onKey = event => {
      if (event.key === "Escape") { closeOverlay(); return; }
      if (event.key === "Tab") {
        const focusable = [...panel.querySelectorAll('button:not(:disabled),select:not(:disabled),input:not(:disabled),textarea:not(:disabled),[tabindex]:not([tabindex="-1"])')];
        if (!focusable.length) { event.preventDefault(); return; }
        const first = focusable[0]; const last = focusable[focusable.length - 1];
        if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last.focus(); }
        else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first.focus(); }
      }
    };
    activeRefModOverlayCleanup = closeOverlay;
    close.onclick = closeOverlay; done.onclick = closeOverlay; overlay.onpointerdown = event => { if (event.target === overlay) closeOverlay(); }; document.addEventListener("keydown", onKey);
    const help = (headline, text) => { const box = document.createElement("div"); box.className = "ds-h3-refmod-help"; const strong = document.createElement("strong"); strong.textContent = headline; const copy = document.createElement("span"); copy.textContent = text; box.append(strong, copy); return box; };
    const redraw = () => {
      content.replaceChildren();
      const rows = state.refmods || (state.refmods = []);
      count.textContent = `${rows.filter(row => row.enabled !== false && row.name).length} of 8 references enabled`; updateRefModActiveBadge();
      if (refModLibrary.loading) { content.append(help("Loading reference library", "Reading RefMod metadata from models/refmods and its subfolders…")); return; }
      if (refModLibrary.error) { content.append(help("Reference library unavailable", refModLibrary.error)); return; }
      content.append(help("How this works", "1. Choose a saved reference. 2. Enable it and set its influence. 3. Click INSERT IN PROMPT to insert its full expanded reference text—e.g. <Video 1>: digital animation, ...—at your cursor."));
      const add = document.createElement("button"); add.type = "button"; add.className = "ds-h3-refmod-add"; add.textContent = "+ Add reference"; add.disabled = rows.length >= 8;
      add.onclick = () => { const used = new Set(rows.map(row => row.slot)); const slot = Array.from({ length: 8 }, (_, index) => index + 1).find(value => !used.has(value)); if (slot) { rows.push({ slot, name: "", description: "", strength: 1, enabled: false }); emit(); redraw(); } };
      content.append(add);
      if (!rows.length) content.append(help("No references selected", "Add a reference to bind a file from models/refmods to a prompt tag."));
      for (const row of [...rows].sort((a, b) => a.slot - b.slot)) {
        const card = document.createElement("section"); card.className = "ds-h3-refmod-card";
        const cardHead = document.createElement("div"); cardHead.className = "ds-h3-refmod-cardhead";
        const cardTitle = document.createElement("h3"); cardTitle.textContent = `Reference ${row.slot}`;
        const alias = document.createElement("code"); alias.textContent = `<RefMod ${row.slot}>`;
        const insert = document.createElement("button"); insert.type = "button"; insert.className = "ds-h3-refmod-insert"; insert.textContent = "INSERT IN PROMPT"; insert.disabled = !row.name || row.enabled === false || Number(row.strength) === 0; insert.onpointerdown = event => event.preventDefault(); insert.onclick = () => { const promptField = refModPromptField?.isConnected ? refModPromptField : timeline.querySelector(".ds-h3-prompt-panel textarea:not(:disabled)"); insertExpandedRefMod(promptField, row.slot); };
        const remove = document.createElement("button"); remove.type = "button"; remove.className = "ds-h3-refmod-remove"; remove.textContent = "Remove"; remove.onclick = () => { state.refmods = rows.filter(item => item !== row); emit(); redraw(); render(); };
        cardHead.append(cardTitle, alias, insert, remove); card.append(cardHead);
        const grid = document.createElement("div"); grid.className = "ds-h3-refmod-grid";
        const field = (headline, description, control) => { const label = document.createElement("label"); label.className = "ds-h3-refmod-field"; const name = document.createElement("strong"); name.textContent = headline; const hint = document.createElement("span"); hint.textContent = description; label.append(name, control, hint); return label; };
        const select = document.createElement("select"); select.append(new Option("Select a saved RefMod…", "")); for (const entry of refModLibrary.entries) select.append(new Option(entry.name, entry.name)); select.value = row.name || "";
        select.onchange = () => { row.name = select.value; const entry = refModLibrary.entries.find(item => item.name === row.name); if (entry) { row.description = entry.description || ""; row.media_type = entry.kind; } else delete row.media_type; delete row.forge_role; delete row.forge_who; if (entry?.concept === "motion" && (entry.kinds?.length ? entry.kinds : [entry.kind]).includes("video")) row.forge_role = "motion"; row.enabled = Boolean(row.name); emit(); redraw(); render(); };
        const strength = document.createElement("input"); strength.type = "number"; strength.min = "0"; strength.max = "1"; strength.step = "0.05"; strength.value = row.strength ?? 1; strength.onchange = () => { const parsed = Number(strength.value); row.strength = Number.isFinite(parsed) ? Math.max(0, Math.min(1, parsed)) : 1; strength.value = row.strength; emit(); updateRefModActiveBadge(); render(); };
        const enabledWrap = document.createElement("span"); enabledWrap.className = "ds-h3-refmod-toggle"; const enabled = document.createElement("input"); enabled.type = "checkbox"; enabled.checked = row.enabled !== false; enabled.onchange = () => { row.enabled = enabled.checked; emit(); redraw(); render(); }; const enabledText = document.createElement("span"); enabledText.textContent = enabled.checked ? "Enabled" : "Disabled"; enabledWrap.append(enabled, enabledText);
        const description = document.createElement("textarea"); description.value = row.description || ""; description.placeholder = "Describe the person, character, motion, voice, or concept represented by this reference."; description.rows = 3; description.oninput = () => { row.description = description.value; emit(); };
        // What Prompt Forge is told this reference is for (issue #112). The
        // native <Picture N> / <Video N> tag and the conditioning stay the same.
        const entry = refModLibrary.entries.find(item => item.name === row.name);
        const kinds = entry?.kinds?.length ? entry.kinds : [entry?.kind || row.media_type];
        const roleFields = [];
        if (row.name && kinds.some(kind => kind === "image" || kind === "video")) {
          const role = document.createElement("select");
          role.title = "Auto: a video lends motion, a picture shows a subject. Identity: only who or what it shows, never motion, pacing or cuts. Motion: only structure (videos). Custom: only what the prompt description says.";
          role.append(new Option("Auto", ""), new Option("Identity / Subject", "subject"));
          if (kinds.includes("video")) role.append(new Option("Motion", "motion"));
          role.append(new Option("Custom (needs a description)", "custom"));
          role.value = row.forge_role || ""; if (role.selectedIndex < 0) role.value = "";
          role.onchange = () => { if (role.value) row.forge_role = role.value; else delete row.forge_role; if (role.value !== "subject") delete row.forge_who; emit(); redraw(); render(); };
          roleFields.push(field("Role in Prompt Forge", "What Forge writes this reference is for. Does not change how the file is sent to the video model.", role));
          if (row.forge_role === "subject") {
            const who = document.createElement("select");
            who.title = "References with the same Subject number are one person, also pictures labelled in Forge.";
            who.append(new Option("Not set", "")); for (let n = 1; n <= 32; n += 1) who.append(new Option(`Subject ${n}`, String(n)));
            who.value = row.forge_who || ""; if (who.selectedIndex < 0) who.value = "";
            who.onchange = () => { if (who.value) row.forge_who = who.value; else delete row.forge_who; emit(); render(); };
            roleFields.push(field("Subject", "Which subject it shows. Same number as another reference: one and the same person.", who));
          }
        }
        grid.append(
          field("Reference library", "Select a standalone .safetensors RefMod from models/refmods. Subfolders appear as paths.", select),
          field("Reference strength", "Controls how strongly this saved latent influences generation. 1 is full strength; 0 disables it.", strength),
          field("Use reference", "Include this reference in the next generation without removing its saved settings.", enabledWrap),
          ...roleFields,
          field("Prompt description", "Workflow-owned context for what the reference represents. This overrides the file description.", description),
        );
        card.append(grid); content.append(card);
      }
    };
    const refreshLibrary = () => {
      if (refModLibrary.loading) return;
      refModLibrary.loading = true; refModLibrary.error = ""; redraw();
      void api.fetchApi("/api/dasiwa/refmods").then(response => { if (!response.ok) throw new Error("Could not read models/refmods."); return response.json(); }).then(entries => { refModLibrary.entries = entries; refModLibrary.loaded = true; }).catch(error => { refModLibrary.error = error.message; }).finally(() => { refModLibrary.loading = false; if (overlay.isConnected) redraw(); render(); });
    };
    activeRefModLibraryRefresh = refreshLibrary;
    redraw(); close.focus();
    if (!refModLibrary.loaded) refreshLibrary();
  }
  const promptStyle = () => "simple";
  function builderPromptForWidget(builder, m) {
    if (typeof builder?.simple_prompt === "string") return builder.simple_prompt;
    const r = builder?.ref || {};
    if (m === "REF2VA") return `subject_definitions:\n${r.subject_definitions || ""}\n\nsummary:\n${r.summary || ""}\n\nretention_analysis:\n${r.retention_analysis || ""}\n\ndetailed_description:\n${r.detailed_description || ""}\n\noverall_soundscape:\n${r.soundscape || ""}\n\nnon_diegetic_music:\n${r.music || "N/A"}`;
    const music = builder?.music || "N/A";
    let head = "";
    if (m === "I2VA") head = "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.";
    else if (m === "FL2VA") head = "How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot 2) aligns with the end mark of the target video.";
    else if (m === "L2VA") head = "How the reference pictures align with the target video — <Picture 1> (from [Shot 1]) aligns with the end mark of the target video.";
    const body = `integrated_multimodal_description: ${builder?.imd || ""}\n\noverall_soundscape: ${builder?.soundscape || ""}\n\nnon_diegetic_music: ${music}`;
    return head ? `${head}\n\n${body}` : body;
  }
  function previewTextFor(m, external) {
    if (external && !isContinuing()) {
      const text = String(externalPromptWidget()?.value || "").trim();
      return text || "(External prompt detected — the prompt is supplied by the upstream node at execution time.)";
    }
    return isContinuing() ? String(state.continuity?.continuation_prompt || "") : String(builderState.simple_prompt || "");
  }
  const allowNativeTextEditing = element => { ["pointerdown","mousedown","keydown","keypress","keyup","copy","cut","paste"].forEach(type => element.addEventListener(type, event => { if ((event.ctrlKey || event.metaKey) && event.key === "Enter") return; event.stopPropagation(); })); };
  let closePromptNumberPopover = null;
  function openPromptNumberPopover(anchor, label, onInsert) {
    closePromptNumberPopover?.();
    const box = document.createElement("div"); box.className = "ds-h3-number-popover";
    const caption = document.createElement("label"); caption.textContent = label;
    const input = document.createElement("input"); input.type = "number"; input.min = "1"; input.step = "1"; input.value = "1";
    const insert = document.createElement("button"); insert.type = "button"; insert.textContent = "Insert";
    box.append(caption, input, insert);
    const close = () => {
      document.removeEventListener("pointerdown", outside, true);
      window.removeEventListener("keydown", escape, true);
      box.remove();
      if (closePromptNumberPopover === close) closePromptNumberPopover = null;
    };
    const outside = event => { if (!box.contains(event.target) && event.target !== anchor) close(); };
    const escape = event => { if (event.key === "Escape") { event.stopPropagation(); close(); anchor.focus(); } };
    const submit = () => {
      const n = Number(input.value);
      if (!Number.isSafeInteger(n) || n < 1) { input.setCustomValidity("Enter a positive whole number."); input.reportValidity(); return; }
      close(); onInsert(n);
    };
    box.addEventListener("pointerdown", event => event.stopPropagation());
    box.addEventListener("click", event => event.stopPropagation());
    input.addEventListener("input", () => input.setCustomValidity(""));
    input.addEventListener("keydown", event => { event.stopPropagation(); if (event.key === "Enter") { event.preventDefault(); submit(); } });
    insert.onclick = submit;
    document.body.append(box);
    const rect = anchor.getBoundingClientRect();
    box.style.left = `${Math.max(8, Math.min(rect.left, window.innerWidth - box.offsetWidth - 8))}px`;
    box.style.top = `${rect.bottom + box.offsetHeight + 8 <= window.innerHeight ? rect.bottom + 5 : Math.max(8, rect.top - box.offsetHeight - 5)}px`;
    document.addEventListener("pointerdown", outside, true);
    window.addEventListener("keydown", escape, true);
    closePromptNumberPopover = close;
    input.focus(); input.select();
  }

  function addCharCounter(panel) {
    const helpers = panel.querySelector(".ds-h3-actions");
    if (!helpers) return null;
    const counter = document.createElement("span");
    counter.className = "ds-h3-char-counter";
    counter.style.cssText = "margin-left:auto;color:#8fa3b2;font-size:10px;font-variant-numeric:tabular-nums;white-space:nowrap;padding-top:4px";
    helpers.appendChild(counter);
    const updateCount = () => {
      try {
        const text = previewTextFor(mode(), externalPromptWidget()?.value);
        counter.textContent = `${text.length} chars`;
      } catch (e) {
        let total = 0;
        panel.querySelectorAll("textarea").forEach(ta => { total += (ta.value || "").length; });
        counter.textContent = `${total} chars`;
      }
    };
    panel.addEventListener("input", updateCount);
    updateCount();
    return counter;
  }

  function continuityState() {
    state.continuity = normalizeContinuity(state.continuity, node.widgets?.find(w => w.name === "duration"));
    if (state.continuity.capture && !state.continuity.session) state.continuity.session = newContinuitySession();
    return state.continuity;
  }
  const isContinuing = () => !!continuitySourceId(continuityState());
  function ensureContinuitySession() { const c = continuityState(); if (!c.session) c.session = newContinuitySession(); return c; }
  const activePrompt = () => isContinuing() ? continuityState().continuation_prompt : String(builderState.simple_prompt || "");
  function setActivePrompt(value) {
    if (isContinuing()) continuityState().continuation_prompt = value;
    else builderState.simple_prompt = value;
    emit();
  }
  function setEditedPrompt(value) {
    // Manual edits belong to the visible prompt, not the selected source.
    // Keep both execution contexts current so switching cannot restore an old Forge draft.
    continuityState().continuation_prompt = value;
    builderState.simple_prompt = value;
    emit();
  }
  let continuityClips = [], continuityLatest = "", continuityLoading = false, continuityError = "", continuityUploading = false;
  let closeContinuityAdvanced = null, refreshContinuityAdvanced = null;
  let continuitySummary = {}, savedSessions = [], sessionsLoaded = false, sessionsLoading = false, sessionError = "", pendingResume = "";
  let sourceRevision = 0;
  let checkKey = "", checkResult = null, checkTimer = null, checkAbort = null;
  const formatBytes = value => Number(value || 0) >= 1024**3 ? `${(value / 1024**3).toFixed(2)} GiB` : `${(Number(value || 0) / 1024**2).toFixed(1)} MiB`;
  function checkBody() {
    const c = continuityState();
    if (!continuitySourceId(c)) return null;
    return { session: c.session, source_kind: c.source_kind, source_id: continuitySourceId(c),
      mode: mode(), width: Number(node.widgets?.find(w => w.name === "width")?.value), height: Number(node.widgets?.find(w => w.name === "height")?.value),
      frame_rate: Number(node.widgets?.find(w => w.name === "frame_rate")?.value ?? 24),
      duration: Number(node.widgets?.find(w => w.name === "duration")?.value), overlap_frames: c.overlap_frames,
      external_canvas: hasExternalCanvas() };
  }
  const currentCheck = () => checkKey === JSON.stringify(checkBody()) ? checkResult : null;
  function matchContinuitySource(selected) {
    if (!selected || hasExternalCanvas()) return;
    state.resolution = { ...resolutionState(), resolution: "custom", custom_mode: "fixed", custom_width: selected.width, custom_height: selected.height };
    if (modeWidget) { modeWidget.value = selected.mode; modeWidget.callback?.(selected.mode); }
    const fps = node.widgets?.find(w => w.name === "frame_rate"); if (fps) { fps.value = 24; fps.callback?.(24); }
    applyResolution(); emit(); render();
  }
  function paintSourceCheck(target = timeline.querySelector(".ds-h3-source-check")) {
    if (!target) return;
    target.replaceChildren();
    const data = currentCheck(), label = document.createElement("span");
    label.textContent = data ? data.ok ? "Source check passed." : (data.issues || ["Source check unavailable."]).join(" ") : "Checking source…";
    label.style.color = data?.ok === false ? "#ffab89" : "#b8cbb3"; target.append(label);
    const selected = data?.source;
    if (data?.ok === false && selected?.mode_family && !hasExternalCanvas()) {
      const match = document.createElement("button"); match.textContent = "Match source settings"; match.onclick = () => matchContinuitySource(selected); target.append(match);
    }
    if (data?.notes?.length) { const note = document.createElement("span"); note.textContent = " " + data.notes.join(" "); target.append(note); }
    const budget = timeline.querySelector(".ds-h3-import-budget");
    if (budget) budget.textContent = data?.estimated_scratch_bytes ? `Import temporary disk estimate: ${formatBytes(data.estimated_scratch_bytes)} · free ${formatBytes(data.scratch_free_bytes)}. Excludes models and cumulative export.` : "";
  }
  function scheduleSourceCheck(force = false) {
    const body = checkBody(), key = JSON.stringify(body);
    if (!force && key === checkKey) return;
    window.clearTimeout(checkTimer); checkAbort?.abort(); checkAbort = null;
    checkKey = key; checkResult = null;
    if (!body || nodeRemoved) return;
    paintSourceCheck();
    checkTimer = window.setTimeout(async () => {
      const controller = new AbortController(); checkAbort = controller;
      try {
        const response = await api.fetchApi("/df_h3_continuity/preflight", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal: controller.signal });
        const data = await response.json();
        if (controller.signal.aborted || nodeRemoved || checkKey !== key || JSON.stringify(checkBody()) !== key) return;
        checkResult = data;
      } catch (error) {
        if (controller.signal.aborted || nodeRemoved || checkKey !== key) return;
        checkResult = { ok: false, issues: [`Source check unavailable: ${error.message || error}`] };
      }
      if (!nodeRemoved && checkKey === key) { paintSourceCheck(); paintContinuityTiming(); refreshContinuityAdvanced?.(); syncNodeBounds("grow"); }
    }, 160);
  }
  async function refreshSessions() {
    if (sessionsLoading || nodeRemoved) return;
    sessionsLoading = true;
    try {
      const response = await api.fetchApi("/df_h3_continuity/sessions");
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Could not load saved sessions.");
      savedSessions = data.sessions || []; sessionsLoaded = true; sessionError = "";
    } catch (error) { sessionError = error.message || String(error); }
    finally { sessionsLoading = false; if (!nodeRemoved) { render(); refreshContinuityAdvanced?.(); } }
  }
  function switchContinuitySession(id, resume = false) {
    if (!/^[A-Za-z0-9_-]{1,80}$/.test(id) || id === "_imports") { setStatus("Session ID: letters, numbers, _ and - only; _imports is reserved.", true); return; }
    sourceRevision++;
    const c = continuityState(); c.session = id; c.source_kind = "checkpoint"; c.source_id = ""; c.source_video_id = ""; c.source_video = null;
    c.continuation_prompt = ""; c.idea = ""; continuityClips = []; continuityLatest = ""; continuitySummary = {}; pendingResume = resume ? id : "";
    emit(); render(); void refreshContinuity();
  }
  function paintContinuityTiming(target = timeline.querySelector(".ds-h3-duration-info")) {
    if (!target || !isContinuing()) return;
    const c = continuityState(), selected = selectedContinuitySource(), checked = currentCheck();
    try {
      const timing = continuityTiming(node.widgets?.find(w => w.name === "duration")?.value, c.overlap_frames, selected?.frames);
      const exact = checked?.source ? checked.source_frames_exact : Number.isFinite(selected?.frames), rawSeconds = Number(selected?.seconds);
      const estimatedFrames = Math.max(5, Math.floor(rawSeconds * 24 + .5));
      const base = exact ? selected.frames / 24 : (estimatedFrames + ((5 - estimatedFrames) % 17 + 17) % 17) / 24;
      const mark = exact ? "" : "≈";
      target.textContent = `${selected ? `Source ${mark}${base.toFixed(2)}s + ` : ""}Added ${timing.added_seconds.toFixed(2)}s${selected ? ` = Total ${mark}${(base + timing.added_seconds).toFixed(2)}s` : " · source length unavailable"} · Duration requests ${timing.duration_seconds.toFixed(2)}s; H3 rounds to 17-frame steps.`;
      if (!exact && selected) target.textContent += " Video total is estimated until encoding.";
    } catch (error) { target.textContent = error.message; }
  }
  function selectedContinuitySource() {
    const c = continuityState(), checked = currentCheck();
    if (checked?.source) return checked.source;
    if (c.source_kind !== "video") return continuityClips.find(clip => clip.clip_id === c.source_id);
    // After an import has run, prefer its exact encoded length over the probe estimate.
    return continuityClips.find(clip => clip.provenance?.source_video_id === c.source_video_id && clip.provenance?.kind === "imported_video" && clip.width === Number(widthWidget?.value) && clip.height === Number(heightWidget?.value) && (clip.mode === "REF2VA") === (mode() === "REF2VA")) || c.source_video;
  }
  function continuityContext() {
    if (!isContinuing()) return null;
    const c = continuityState();
    return { session: c.session, source_kind: c.source_kind, clip_id: continuitySourceId(c), overlap_frames: c.overlap_frames, current_prompt: c.continuation_prompt, use_references: c.use_references };
  }
  const forgeContextKey = () => JSON.stringify([mode(), Number(node.widgets?.find(w => w.name === "duration")?.value), continuityContext(), activePrompt(),
    Number(widthWidget?.value), Number(heightWidget?.value), Number(node.widgets?.find(w => w.name === "frame_rate")?.value), ["external_width_overwrite", "external_height_overwrite"].map(name => externalCanvasInput(name)?.link ?? null),
    state.items.map(({ id, type, value, enabled, slot, audioSlot, start, duration, trim_start, trim_end, media_mode, prompt, order, forge_role, forge_instructions, forge_keep, forge_drop, forge_subject_group, forge_label, forge_kinds, forge_who, forge_who_axis, forge_boxes }) => ({ id, type, value, enabled, slot, audioSlot, start, duration, trim_start, trim_end, media_mode, prompt, order, forge_role, forge_instructions, forge_keep, forge_drop, forge_subject_group, forge_label, forge_kinds, forge_who, forge_who_axis, forge_boxes })), state.refmods || [], node.properties?.dasiwaH3ForgeSubjectGroups || {}, builderState.ref]);
  async function refreshContinuity() {
    const session = state.continuity?.session;
    if (!session || continuityLoading || nodeRemoved) return;
    continuityLoading = true;
    try {
      const selected = continuityState().source_kind === "checkpoint" ? continuityState().source_id : "";
      const response = await api.fetchApi(`/df_h3_continuity/session/${encodeURIComponent(session)}?selected=${encodeURIComponent(selected)}`);
      if (!response.ok) throw new Error(`Continuity session unavailable (${response.status}).`);
      const data = await response.json();
      if (nodeRemoved || state.continuity?.session !== session) return;
      continuityClips = Array.isArray(data.clips) ? data.clips : [];
      continuityLatest = data.latest_id || ""; continuityError = ""; continuitySummary = data;
      if (pendingResume === session) {
        pendingResume = "";
        if (!continuitySourceId(continuityState()) && mode() !== "Image Inpaint") {
          continuityState().source_id = continuityLatest; emit();
          setStatus(continuityLatest ? "Saved session resumed. Source is pinned; check its canvas and model family." : "Session loaded. Choose an imported source or generate a new take.");
        }
      }
    } catch (error) { if (state.continuity?.session === session) continuityError = error.message || String(error); }
    finally { continuityLoading = false; if (!nodeRemoved) { render(); refreshContinuityAdvanced?.(); scheduleSourceCheck(true); if (state.continuity?.session !== session) void refreshContinuity(); } }
  }
  function clearContinuitySource() {
    sourceRevision++;
    pendingResume = "";
    const c = continuityState(); c.source_id = ""; c.source_video_id = ""; c.source_video = null;
    emit(); render();
  }
  function selectContinuitySource(id) {
    if (id && mode() === "Image Inpaint") { setStatus("Choose a video model mode before selecting a continuity source.", true); return; }
    pendingResume = "";
    sourceRevision++;
    const c = ensureContinuitySession(); c.source_kind = "checkpoint"; c.source_id = id;
    emit(); render();
  }
  function continuityGraphReady() {
    const graph = node.graph;
    if (!Array.isArray(graph?._nodes)) return true;
    const types = new Set(), seen = new Set();
    const visit = graph => { if (!graph || seen.has(graph)) return; seen.add(graph); for (const item of graph._nodes || []) { types.add(item.type || item.comfyClass); visit(item.subgraph); } };
    visit(graph.rootGraph || graph);
    const segmentNodes = types.has("DaSiWaH3ContinuitySegmentPrepare") && types.has("DaSiWaH3ContinuitySegmentDecode");
    return (continuityState().output_mode === "segment" ? segmentNodes : segmentNodes || types.has("DaSiWaH3ContinuityAppend")) && types.has("DaSiWaH3ContinuityPublish");
  }
  function continuityGraphError() { setStatus(continuityState().output_mode === "segment" ? "Capture unavailable: wire Segment Prepare → optional Upscale → Segment Decode → Export → Publish." : "Capture unavailable: wire Append & Stage and Publish Export as shown in the continuity workflow.", true); }
  function selectRealMode(value) {
    if (value === "Image Inpaint" && isContinuing()) {
      clearContinuitySource(); setStatus("Continuity source cleared: Image Inpaint produces one image.");
    }
    if (modeWidget) { modeWidget.value = value; modeWidget.callback?.(value); }
    emit(); render();
  }
  function onContinuitySaved(event) {
    if (event.detail?.session !== state.continuity?.session) return;
    void refreshContinuity(); sessionsLoaded = false;
    setStatus("Export complete. Use latest output to extend it; the current source stays pinned for rerolls.");
  }
  api.addEventListener?.("df_h3_continuity_saved", onContinuitySaved);
  async function chooseContinuityVideo(file) {
    if (!file || continuityUploading) return;
    if (!continuityGraphReady()) { continuityGraphError(); return; }
    pendingResume = "";
    const c = ensureContinuitySession(), session = c.session, revision = ++sourceRevision;
    continuityUploading = true; render();
    try {
      const filename = await uploadFile(file, status);
      setStatus("Checking source video… H3 encoding starts when you queue.");
      const response = await api.fetchApi("/df_h3_continuity/video", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ filename }) });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Could not prepare this video.");
      if (nodeRemoved || revision !== sourceRevision || continuityState() !== c || continuityState().session !== session || mode() === "Image Inpaint") throw new Error("Source selection, session or model changed during upload. Choose the video again.");
      c.source_kind = "video"; c.source_video_id = data.clip_id; c.source_video = data;
      emit(); render(); void refreshContinuity();
      setStatus(`${data.filename} selected. Continuity Active; Duration sets the new section.`);
    } catch (error) { setStatus(error.message || String(error), true); }
    finally { continuityUploading = false; render(); }
  }
  function openContinuityAdvanced() {
    if (closeContinuityAdvanced) return;
    const overlay = document.createElement("div"); overlay.className = "ds-h3-continuity-overlay";
    const panel = document.createElement("div"); panel.className = "ds-h3-continuity-panel";
    panel.setAttribute("role", "dialog"); panel.setAttribute("aria-modal", "true"); panel.setAttribute("aria-label", "Continuity advanced settings");
    const header = document.createElement("div"); header.className = "ds-h3-continuity-header";
    header.append(document.createTextNode("Continuity · Advanced"));
    const closeButton = document.createElement("button"); closeButton.type = "button"; closeButton.textContent = "×"; closeButton.setAttribute("aria-label", "Close advanced settings");
    header.append(closeButton);
    const content = document.createElement("div"); content.className = "ds-h3-continuity-content";
    panel.append(header, content); overlay.append(panel);
    const close = () => { document.removeEventListener("keydown", onKey); overlay.remove(); closeContinuityAdvanced = null; refreshContinuityAdvanced = null; };
    const onKey = event => { if (event.key === "Escape") { event.stopPropagation(); close(); } };
    closeButton.onclick = close;
    overlay.addEventListener("pointerdown", event => { if (event.target === overlay) close(); });
    document.addEventListener("keydown", onKey);
    closeContinuityAdvanced = close;
    const button = (text, action) => { const el = document.createElement("button"); el.type = "button"; el.textContent = text; el.onclick = action; content.append(el); return el; };
    const renderAdvanced = () => {
      if (!overlay.isConnected) return;
      content.replaceChildren();
      const c = continuityState(), selected = selectedContinuitySource();
      button("Refresh sources", () => { ensureContinuitySession(); emit(); void refreshContinuity(); void refreshSessions(); });
      const saved = document.createElement("select"); saved.setAttribute("aria-label", "Saved continuity sessions"); saved.append(new Option(sessionsLoading ? "Loading sessions…" : "Resume saved session…", ""));
      savedSessions.forEach(item => saved.append(new Option(`${item.session.slice(0, 24)} · ${item.output_count} outputs · ${formatBytes(item.latent_bytes)}`, item.session)));
      saved.onchange = () => { if (saved.value) { switchContinuitySession(saved.value, true); renderAdvanced(); } }; content.append(saved);
      button("New session", () => { switchContinuitySession(newContinuitySession()); renderAdvanced(); });
      if (sessionError) content.append(document.createTextNode(sessionError));
      const summary = document.createElement("div"); summary.className = "ds-h3-continuity-info";
      summary.textContent = `${continuitySummary.ready_count || 0} available checkpoints · ${formatBytes(continuitySummary.latent_bytes)} in available latent files${continuitySummary.staged_count ? ` · ${continuitySummary.staged_count} not exported` : ""}${continuitySummary.unavailable_count ? ` · ${continuitySummary.unavailable_count} unavailable` : ""}.`;
      content.append(summary);
      const checked = currentCheck();
      if (checked?.estimated_scratch_bytes) { const budget = document.createElement("div"); budget.className = "ds-h3-continuity-info"; budget.textContent = `Import temporary disk estimate: ${formatBytes(checked.estimated_scratch_bytes)} · free ${formatBytes(checked.scratch_free_bytes)}. Excludes models and cumulative export.`; content.append(budget); }
      const output = document.createElement("select"); output.setAttribute("aria-label", "Continuity output mode");
      output.append(new Option("Full timeline", "full"), new Option("New segment only", "segment")); output.value = c.output_mode;
      const outputNote = document.createElement("div"); outputNote.className = "ds-h3-continuity-info";
      const paintOutput = () => { outputNote.textContent = c.output_mode === "segment" ? "Exports only the new section, without repeating the source. Uses the same Segment Prepare/Decode workflow as Full timeline." : "Exports the source and the new section together as one video."; };
      output.onchange = () => {
        c.output_mode = output.value; emit(); paintOutput();
      };
      const outputLabel = document.createElement("label"); outputLabel.append(document.createTextNode("Output "), output); content.append(outputLabel, outputNote); paintOutput();
      const overlap = document.createElement("select"); overlap.setAttribute("aria-label", "Preferred context frames");
      for (const value of [5, 22, 39, 56, 73]) overlap.append(new Option(`${value} frames`, String(value)));
      overlap.value = String(c.overlap_frames); overlap.onchange = () => { c.overlap_frames = Number(overlap.value); emit(); render(); };
      const contextLabel = document.createElement("label"); contextLabel.append(document.createTextNode("Preferred context (shrinks to fit) "), overlap); content.append(contextLabel);
      const refs = document.createElement("input"); refs.type = "checkbox"; refs.checked = c.use_references; refs.setAttribute("aria-label", "Use REF2VA references and RefMods"); refs.onchange = () => { c.use_references = refs.checked; emit(); render(); };
      const refLabel = document.createElement("label"); refLabel.title = "Apply the currently enabled timeline reference media and RefMods during the extension. References are taken from the Director, not restored from the checkpoint. REF2VA only; start/end images in other modes are not reused."; refLabel.append(refs, document.createTextNode("Use REF2VA references and RefMods")); content.append(refLabel);
      const session = document.createElement("input"); session.type = "text"; session.value = c.session; session.placeholder = "Session ID"; session.setAttribute("aria-label", "Session ID"); allowNativeTextEditing(session);
      session.onchange = () => { switchContinuitySession(session.value); renderAdvanced(); }; const sessionLabel = document.createElement("label"); sessionLabel.append(document.createTextNode("Session "), session); content.append(sessionLabel);
      if (selected && c.source_kind === "checkpoint") { const match = button("Match source settings", () => matchContinuitySource(selected)); match.disabled = hasExternalCanvas(); match.title = hasExternalCanvas() ? "Change the connected width/height inputs upstream." : "Restore checkpoint canvas, model mode and 24 fps"; }
    };
    refreshContinuityAdvanced = renderAdvanced;
    document.body.append(overlay);
    renderAdvanced();
    closeButton.focus();
    if (!sessionsLoaded && !sessionsLoading) void refreshSessions();
  }
  function buildContinuityControls(parent) {
    const c = continuityState(), active = isContinuing(), selected = selectedContinuitySource();
    const row = document.createElement("div"); row.className = "ds-h3-continuity-row ds-h3-actions";
    // Heading, buttons and state share one line; the state sits at its right end.
    const heading = document.createElement("strong"); heading.className = "ds-h3-continuity-title"; heading.textContent = "∞ Continuity:"; row.append(heading);
    const badge = document.createElement("span"); badge.className = "ds-h3-continuity-state";
    badge.textContent = [active ? `Continuity Active · ${mode()}` : !c.capture ? "No source selected" : "", c.capture ? "New takes activated" : ""].filter(Boolean).join(" · ");
    const button = (text, action, target = row) => { const el = document.createElement("button"); el.type = "button"; el.textContent = text; el.onclick = action; target.append(el); return el; };
    const info = text => { const el = document.createElement("div"); el.className = "ds-h3-continuity-info"; el.textContent = text; row.append(el); return el; };
    const file = document.createElement("input"); file.type = "file"; file.accept = "video/*,.mkv,.avi,.mov,.webm,.mp4,.m4v,.mts,.m2ts"; file.hidden = true;
    file.setAttribute("aria-label", "Start video file"); file.onchange = () => void chooseContinuityVideo(file.files?.[0]); row.append(file);
    const capture = button("∞ Save new takes", () => {
      const next = !continuityState().capture;
      if (next && !continuityGraphReady()) { continuityGraphError(); return; }
      ensureContinuitySession().capture = next; emit(); render(); void refreshContinuity();
    });
    capture.classList.toggle("active", c.capture);
    capture.setAttribute("aria-pressed", String(c.capture));
    capture.title = "Keep new takes as checkpoints (uses disk space). Continuations are always saved. Selecting a source activates continuation independently.";
    button(continuityUploading ? "Checking video…" : "Choose start video…", () => file.click()).disabled = continuityUploading || mode() === "Image Inpaint";
    const source = document.createElement("select"); source.className = "ds-h3-source"; source.title = "Selecting a source activates continuity"; source.setAttribute("aria-label", "Continuity source");
    source.append(new Option("No source · new take", ""));
    if (c.source_video_id) source.append(new Option(`Video · ${c.source_video?.filename || c.source_video_id.slice(0, 8)}`, `video:${c.source_video_id}`));
    if (c.source_id && !continuityClips.some(clip => clip.clip_id === c.source_id)) source.append(new Option(`${c.source_id.slice(0, 12)} (not in list)`, `checkpoint:${c.source_id}`));
    continuityClips.forEach(clip => source.append(new Option(`${clip.provenance?.kind === "imported_video" ? "Imported source" : "Output"} · ${Number(clip.seconds || 0).toFixed(2)}s · ${clip.width}×${clip.height} · ${clip.clip_id.slice(0, 8)}`, `checkpoint:${clip.clip_id}`)));
    source.value = continuitySourceId(c) ? `${c.source_kind}:${continuitySourceId(c)}` : "";
    source.disabled = mode() === "Image Inpaint";
    source.onchange = () => { const [kind, id] = source.value.split(":"); if (!id) clearContinuitySource(); else if (kind === "video") { sourceRevision++; pendingResume = ""; c.source_kind = kind; c.source_video_id = id; emit(); render(); } else selectContinuitySource(id); }; row.append(source);
    button("Use latest output", () => selectContinuitySource(continuityLatest)).disabled = !continuityLatest || mode() === "Image Inpaint";
    button("Join clips…", () => {
      closeClipAssembly?.();
      closeClipAssembly = openClipAssembly({ api, timeline: state,
        onChange: assembly => { state.clip_assembly = assembly; emit(); },
        viewUrl: (path, type = "input") => api.apiURL(`/view?filename=${encodeURIComponent(path)}&type=${type}`),
        upload: file => uploadFile(file, status), allowNativeEditing: allowNativeTextEditing,
        graphPrompt: () => app.graphToPrompt(), directorId: node.id,
        isRemoved: () => nodeRemoved,
      });
    });
    if (active && isReferenceMode()) {
      const refs = button(c.use_references ? "References on" : "References off", () => { c.use_references = !c.use_references; emit(); render(); refreshContinuityAdvanced?.(); });
      refs.classList.toggle("active", c.use_references); refs.setAttribute("aria-pressed", String(!!c.use_references));
      refs.title = "Send the timeline references and RefMods to the model for this continuation. Off: only the end of the source clip and the prompt are used.";
    }
    button("Advanced", openContinuityAdvanced);
    if (active) button("Clear source", clearContinuitySource);
    row.append(badge);
    if (active) {
      const timing = info(""); timing.classList.add("ds-h3-duration-info"); paintContinuityTiming(timing);
      const sourceCheck = info(""); sourceCheck.classList.add("ds-h3-source-check"); paintSourceCheck(sourceCheck);
      info("Describe what happens next in Prompt, or use Prompt Forge. Continuity instructions are added automatically. Source stays pinned for rerolls.");
    }
    if (active && isReferenceMode() && !c.use_references && (activeItems().length || (state.refmods || []).some(r => r.name && r.enabled !== false && Number(r.strength ?? 1) > 0)))
      info("⚠ Your references are ignored in this continuation. Click References off to turn them on.");
    if (continuityError) info(continuityError);
    if (!active && c.capture && mode() !== "Image Inpaint" && Number(node.widgets?.find(w => w.name === "frame_rate")?.value) !== 24) info("Checkpoint capture requires 24 fps.");
    if (!continuityGraphReady()) info("Capture needs the supplied workflow's Append & Stage → export → Publish path.");
    parent.append(row);
  }

  function buildSimpleForm(panel) {
    panel.replaceChildren();
    const helpers = document.createElement("div"); helpers.className = "ds-h3-actions ds-h3-prompt-toolbar ds-h3-modebar";
    const label = document.createElement("span"); label.className = "ds-h3-small"; label.textContent = isContinuing() ? `Prompt · Continuity Active · ${mode()}` : `${mode()} simple prompt`; helpers.append(label);
    const simplePrompt = createBuilderField("Prompt", activePrompt(), { rows: 10, placeholder: isContinuing() ? "What happens next? Leave empty to continue naturally, or use Prompt Forge." : "Write the complete MiniMax H3 prompt...", onChange: setEditedPrompt, fieldKey: "simple_prompt" }, fieldHeights);
    const area = simplePrompt.querySelector("textarea");
    // Persist typing before Ctrl+Enter or any asynchronous refresh can queue/rerender.
    area.oninput = () => setEditedPrompt(area.value);
    allowNativeTextEditing(area);
    const structureBtn = document.createElement("button"); structureBtn.textContent = "Insert Prompt Structure";
    structureBtn.title = isContinuing() && mode() === "REF2VA" ? "Structure the continuation prompt, retaining next action and existing subject definitions. No LLM required." : "Insert the former structured-mode template at the cursor";
    structureBtn.onclick = () => {
      if (isContinuing() && mode() === "REF2VA") node.__dasiwaH3Continuity.insertTemplate();
      else insertAtCursor(area, builderPromptForWidget(DEFAULT_BUILDER_STATE(mode()), mode()));
    };
    helpers.append(structureBtn);
    const shotBtn = document.createElement("button"); shotBtn.textContent = "Insert [Shot N]";
    shotBtn.onclick = () => openPromptNumberPopover(shotBtn, "Shot number", n => insertAtCursor(area, `[Shot ${n}] `));
    helpers.append(shotBtn);
    if (mode() === "REF2VA") {
      const refmodBtn = document.createElement("button"); refmodBtn.textContent = "Insert RefMod #";
      refmodBtn.onclick = () => openPromptNumberPopover(refmodBtn, "RefMod number", n => insertExpandedRefMod(area, n));
      helpers.append(refmodBtn);
      const prefillBtn = document.createElement("button"); prefillBtn.textContent = "Prefill Labels & Summary";
      prefillBtn.title = "Fill empty H3 reference sections using enabled media, audio tracks and RefMods; keep your authored text";
      prefillBtn.onclick = () => generateRefLabelsAndSummary(area);
      helpers.append(prefillBtn);
    }
    if (window.DaSiWaH3Forge && mode() !== "Image Inpaint") {
      const forgeButton = document.createElement("button"); forgeButton.className = "ds-h3-forge-btn";
      forgeButton.textContent = "Prompt Forge"; forgeButton.title = "Write a prompt with a local LLM";
      forgeButton.onclick = () => window.DaSiWaH3Forge.open(node); helpers.append(forgeButton);
    }
    panel.append(helpers, simplePrompt);
    addCharCounter(panel);
  }

  function refPrefill(items, refmods, entries) {
    const sorted = items.filter(item => item.enabled !== false).slice().sort((a, b) =>
      ({ image: 0, video: 1, audio: 2 }[a.type] ?? 3) - ({ image: 0, video: 1, audio: 2 }[b.type] ?? 3) || (Number(a.slot) || 0) - (Number(b.slot) || 0));
    const counts = { image: 0, video: 0, audio: 0 };
    const definitions = [], retention = [], roles = [];
    let hasVisual = false, hasAudio = false;
    const note = value => String(value || "").trim().replace(/\s+/g, " ");
    const add = (kind, role, description, source, intent = "") => {
      const label = `<${{ image: "Picture", video: "Video", audio: "Audio" }[kind]} ${++counts[kind]}>`;
      const detail = note(description);
      definitions.push(`${label} ${role}${source ? ` (${source})` : ""}${detail ? ` User description: ${detail}` : ""}.`);
      if (kind === "audio") {
        hasAudio = true;
        retention.push(`${label}: reference - use the audio as a reference, without assuming that the signal is copied.`);
        roles.push(`${label} for audio guidance`);
      } else {
        hasVisual = true;
        retention.push(`${label} (${intent === "subject" ? "visual identity" : kind === "video" && intent !== "custom" ? "visual structure" : "visual guidance"}): weak_reference - use the reference without assuming that its content is copied or preserved as an exact frame.`);
        roles.push(`${label} for ${intent === "subject" ? "the subject's identity only" : kind === "video" && intent !== "custom" ? "visual motion and timing guidance" : "visual guidance"}`);
      }
      return label;
    };
    for (const item of sorted) {
      if (item.type === "image") add("image", "is an image reference for the target video", item.prompt, `image slot ${Number(item.slot ?? 0) + 1}`);
      else if (item.type === "video") {
        const visual = item.media_mode !== "audio";
        if (visual) add("video", "is a video reference for the target video", item.prompt, `video slot ${Number(item.slot ?? 0) + 1}`);
        if (item.media_mode === "audio" || item.media_mode === "video_audio") {
          add("audio", item.media_mode === "video_audio" ? "is the synchronized audio from the referenced video" : "is the audio track selected from a video", item.media_mode === "audio" ? item.prompt : "", `audio slot ${Number(item.audioSlot ?? item.slot ?? 0) + 1}`);
        }
      } else if (item.type === "audio") add("audio", "is an audio reference for the target video", item.prompt, `audio slot ${Number(item.slot ?? 0) + 1}`);
    }
    // Native H3 numbers RefMods after all directly loaded timeline media, by kind.
    for (const row of refmods.filter(r => r.name && r.enabled !== false && Number(r.strength ?? 1) > 0).sort((a, b) => a.slot - b.slot)) {
      const entry = entries.find(e => e.name === row.name);
      const kinds = Array.isArray(entry?.kinds) && entry.kinds.length ? entry.kinds : [entry?.kind || row.media_type];
      for (const kind of kinds) {
        if (!["image", "video", "audio"].includes(kind)) continue;
        const intent = refModRole(row, kind);
        const chosen = intent.key ? intent.role : "";
        const what = chosen === "subject" ? `is a saved ${kind} reference that shows only the identity${intent.who ? ` of Subject ${intent.who[0]}` : " of a subject"}` : `is a saved ${kind} reference`;
        add(kind, what, row.description || entry?.description, `RefMod ${row.slot}`, chosen);
      }
    }
    if (!definitions.length) return null;
    const types = [...(hasVisual ? ["reference generation"] : []), ...(hasAudio ? ["audio reference"] : [])];
    return {
      subject_definitions: definitions.join("\n"),
      summary: `[${types.join(" + ")}] The target video uses ${roles.join(", ")}.`,
      retention_analysis: retention.join("\n"),
    };
  }
  function applyRefPrefill(text, fields) {
    const keys = ["subject_definitions", "summary", "retention_analysis", "detailed_description", "overall_soundscape", "non_diegetic_music"];
    const header = /^\s*(subject_definitions|summary|retention_analysis|detailed_description|overall_soundscape|non_diegetic_music):/gm;
    let result = text.trim();
    if (!header.test(result)) {
      // Keep existing free text in the actual description, not as a stray preamble.
      return keys.map(key => `${key}:\n${fields[key] || (key === "detailed_description" ? result : key === "non_diegetic_music" ? "N/A" : "")}`).join("\n\n");
    }
    for (const key of keys) {
      const pattern = new RegExp(`(^\\s*${key}:)[ \\t]*([^]*?)(?=^\\s*(?:${keys.join("|")}):|$(?![^]))`, "m");
      const match = result.match(pattern);
      if (match) {
        if (!match[2].trim() && fields[key]) result = result.replace(pattern, `${match[1]}\n${fields[key]}\n\n`);
      } else {
        result += `\n\n${key}:\n${fields[key] || (key === "non_diegetic_music" ? "N/A" : "")}`;
      }
    }
    return result;
  }
  async function generateRefLabelsAndSummary(area) {
    const rows = (state.refmods || []).filter(r => r.name && r.enabled !== false && Number(r.strength ?? 1) > 0);
    if (rows.length && !refModLibrary.loaded) {
      try {
        const response = await api.fetchApi("/api/dasiwa/refmods");
        if (!response.ok) throw new Error("Could not read models/refmods.");
        refModLibrary.entries = await response.json();
        refModLibrary.loaded = true;
      } catch (error) { setStatus(`Prefill stopped: ${error.message}`, true); return; }
    }
    if (rows.some(row => {
      const entry = refModLibrary.entries.find(e => e.name === row.name);
      return !entry || !(Array.isArray(entry.kinds) && entry.kinds.length) && !["image", "video", "audio"].includes(entry.kind);
    })) { setStatus("Prefill stopped: a selected RefMod has missing or unknown media kinds.", true); return; }
    if (!area.isConnected) return;
    if (isContinuing() && !continuityState().use_references) {
      setStatus("Continuity timeline references are disabled. Enable Keep REF2VA timeline references in Continuity Advanced before prefilling media labels.", true); return;
    }
    const fields = refPrefill(activeItems(), rows, refModLibrary.entries);
    if (!fields) { setStatus("Add enabled timeline or saved references before prefilling.", true); return; }
    area.value = applyRefPrefill(area.value, fields);
    area.dispatchEvent(new Event("input", { bubbles: true }));
    area.dispatchEvent(new Event("change", { bubbles: true }));
    setStatus("Reference labels and relationships filled. Check roles and describe the actual shots and sounds.");
  }

  function refModTagMap() {
    const counts = { image: 0, video: 0, audio: 0 };
    for (const item of activeItems()) {
      if (item.type === "image") counts.image++;
      else if (item.type === "video" && item.media_mode !== "audio") counts.video++;
      else if (item.type === "audio" || (item.type === "video" && item.media_mode === "audio")) counts.audio++;
    }
    const tags = {}, expansions = {}, descriptions = [];
    const rows = (state.refmods || []).filter(r => r.name && r.enabled !== false && Number(r.strength ?? 1) > 0).sort((a, b) => a.slot - b.slot);
    for (const row of rows) {
      const entry = refModLibrary.entries?.find(e => e.name === row.name);
      if (!entry) continue;
      const labels = (Array.isArray(entry.kinds) && entry.kinds.length ? entry.kinds : [entry.kind]).map(kind => {
        counts[kind]++;
        return `<${{ image: "Picture", video: "Video", audio: "Audio" }[kind]} ${counts[kind]}>`;
      });
      const tag = labels.join(" ");
      const description = (row.description || "").trim();
      tags[row.slot] = tag;
      expansions[row.slot] = description ? `${tag}: ${description}` : tag;
      if (description) descriptions.push(expansions[row.slot]);
    }
    return { tags, expansions, descriptions };
  }

  function insertExpandedRefMod(textarea, slot) {
    const expansion = refModTagMap().expansions[Number(slot)];
    if (!textarea || !expansion) { setStatus("Choose and enable that saved reference before inserting it.", true); return; }
    insertAtCursor(textarea, expansion + " ");
  }

  let previewOverlay = null;
  let previewCloseFn = null;
  let previewItemRef = null;
  let previewAbort = null;
  async function readAudioPeaks(value, signal) {
    const response = await fetch(viewUrl(value), { signal });
    if (!response.ok) throw new Error(`Audio request failed (${response.status})`);
    const bytes = await response.arrayBuffer();
    if (signal?.aborted) return null;
    // Decode without opening an audio output device; retain only the envelope.
    const context = new (window.OfflineAudioContext || window.webkitOfflineAudioContext)(1, 1, 44100);
    const buffer = await context.decodeAudioData(bytes);
    if (signal?.aborted) return null;
    const channels = Array.from({ length: buffer.numberOfChannels }, (_, i) => buffer.getChannelData(i));
    const peakCount = Math.min(1024, buffer.length);
    const peaks = new Array(peakCount).fill(0);
    for (let index = 0; index < peakCount; index++) {
      const start = Math.floor(index * buffer.length / peakCount);
      const end = Math.floor((index + 1) * buffer.length / peakCount);
      for (const channel of channels) {
        for (let sample = start; sample < end; sample++) peaks[index] = Math.max(peaks[index], Math.abs(channel[sample]));
      }
    }
    return peaks;
  }
  function waitForPreviewMedia(media, eventName, signal) {
    return new Promise((resolve, reject) => {
      const cleanup = () => {
        media.removeEventListener(eventName, done); media.removeEventListener("error", fail); signal.removeEventListener("abort", abort);
      };
      const done = () => { cleanup(); resolve(); };
      const fail = () => { cleanup(); reject(new Error("Media could not be loaded or seeked.")); };
      const abort = () => { cleanup(); reject(new DOMException("Preview closed", "AbortError")); };
      if (signal.aborted) { abort(); return; }
      media.addEventListener(eventName, done, { once: true });
      media.addEventListener("error", fail, { once: true });
      signal.addEventListener("abort", abort, { once: true });
    });
  }
  function addMediaPreviewTimeline(track, row, media, item, duration, rangeTs, rangeTe, signal, seekPreview) {
    const isAudio = item.type === "audio";
    track.style.height = isAudio ? "88px" : "36px";
    const canvas = isAudio ? document.createElement("canvas") : null;
    if (canvas) {
      canvas.className = "ds-h3-preview-waveform";
      canvas.setAttribute("role", "img"); canvas.setAttribute("aria-label", "Full audio amplitude waveform; highlighted area is the selected crop.");
      canvas.style.cssText = "position:absolute;inset:0;width:100%;height:100%;pointer-events:none";
    }
    const playhead = document.createElement("div"); playhead.className = "ds-h3-preview-playhead";
    playhead.style.cssText = "position:absolute;top:0;bottom:0;width:2px;background:#f1f6fa;box-shadow:0 0 4px #0d1217;pointer-events:none;z-index:4";
    const grip = document.createElement("div"); grip.className = "ds-h3-preview-playhead-grip"; grip.textContent = "▼";
    grip.style.cssText = "position:absolute;top:0;left:1px;transform:translateX(-50%);width:16px;height:16px;background:#f1f6fa;color:#111a21;border-radius:2px;text-align:center;font:12px/16px sans-serif;cursor:ew-resize;pointer-events:auto;touch-action:none";
    grip.tabIndex = 0; grip.setAttribute("role", "slider"); grip.setAttribute("aria-label", isAudio ? "Audio playback position" : "Video playback position");
    grip.setAttribute("aria-valuemin", "0"); grip.setAttribute("aria-valuemax", String(duration));
    grip.title = "Drag to choose the playback position without changing the crop. Then use the media player's Play button. Arrow keys: 1s; Shift+Arrow: 0.1s.";
    playhead.append(grip);
    const seek = time => { void seekPreview(time).catch(error => { if (error.name !== "AbortError") console.warn("[MiniMax H3 Director] Preview seek failed", error); }); };
    const seekPointer = event => {
      const bounds = track.getBoundingClientRect();
      seek(Math.max(0, Math.min(duration, (event.clientX - bounds.left) / bounds.width * duration)));
    };
    grip.addEventListener("pointerdown", event => {
      if (event.button !== 0) return;
      event.preventDefault(); event.stopPropagation(); grip.focus(); grip.setPointerCapture(event.pointerId); seekPointer(event);
    });
    grip.addEventListener("pointermove", event => { if (grip.hasPointerCapture(event.pointerId)) { event.preventDefault(); seekPointer(event); } });
    grip.addEventListener("pointerup", event => { if (grip.hasPointerCapture(event.pointerId)) { seekPointer(event); grip.releasePointerCapture(event.pointerId); } });
    grip.addEventListener("keydown", event => {
      const step = event.shiftKey ? 0.1 : 1;
      const time = event.key === "ArrowLeft" ? media.currentTime - step : event.key === "ArrowRight" ? media.currentTime + step : event.key === "Home" ? 0 : event.key === "End" ? duration : null;
      if (time === null) return;
      event.preventDefault(); event.stopPropagation(); seek(time);
    });
    const position = document.createElement("div"); position.className = "ds-h3-preview-position";
    position.style.cssText = "color:#dbe7f0;font:11px ui-monospace,monospace;font-variant-numeric:tabular-nums";
    position.title = "Current playback position in the full source file, in seconds.";
    const ruler = document.createElement("div"); ruler.style.cssText = "display:flex;justify-content:space-between;color:#9fb3c2;font:10px ui-monospace,monospace";
    for (let i = 0; i <= 4; i++) { const tick = document.createElement("span"); tick.textContent = `${(duration * i / 4).toFixed(2)}s`; ruler.append(tick); }
    if (canvas) track.prepend(canvas);
    track.append(playhead); row.append(ruler, position);
    let peaks = Array.isArray(item.waveform_peaks) && item.waveform_peaks.length && item.waveform_peaks.every(Number.isFinite) ? item.waveform_peaks : null;
    let frame = null;
    let waveformStatus = isAudio && !peaks ? " · Loading waveform…" : "";
    const updatePosition = () => {
      const time = Math.max(0, Math.min(duration, media.currentTime || 0));
      playhead.style.left = `${time / duration * 100}%`;
      grip.setAttribute("aria-valuenow", time.toFixed(2)); grip.setAttribute("aria-valuetext", `${time.toFixed(2)} seconds`);
      position.textContent = `${time.toFixed(2)}s / ${duration.toFixed(2)}s · Crop ${(Number(rangeTs.value) * duration / 100).toFixed(2)}s – ${(Number(rangeTe.value) * duration / 100).toFixed(2)}s${waveformStatus}`;
    };
    const draw = () => {
      if (signal.aborted) return;
      if (!canvas) { updatePosition(); return; }
      const width = Math.max(1, Math.round(track.getBoundingClientRect().width * (window.devicePixelRatio || 1)));
      const height = Math.round(88 * (window.devicePixelRatio || 1));
      canvas.width = width; canvas.height = height;
      const ctx = canvas.getContext("2d");
      if (peaks) {
        const start = Number(rangeTs.value) / 100, end = Number(rangeTe.value) / 100;
        for (let i = 0; i < peaks.length; i++) {
          const amplitude = Math.max(1, Math.min(1, peaks[i]) * (height / 2 - 4));
          ctx.fillStyle = i / peaks.length >= start && i / peaks.length < end ? "#7ed29d" : "#506574";
          ctx.fillRect(i * width / peaks.length, height / 2 - amplitude, Math.max(1, width / peaks.length), amplitude * 2);
        }
        canvas.dataset.ready = "true";
      }
      updatePosition();
    };
    const animate = () => {
      frame = null;
      if (signal.aborted) return;
      updatePosition();
      if (!media.paused && !media.ended) frame = requestAnimationFrame(animate);
    };
    const startAnimation = () => { if (frame === null) animate(); };
    const stopAnimation = () => { if (frame !== null) cancelAnimationFrame(frame); frame = null; updatePosition(); };
    media.addEventListener("playing", startAnimation, { signal });
    media.addEventListener("pause", () => { if (media.paused) stopAnimation(); }, { signal });
    media.addEventListener("ended", stopAnimation, { signal });
    media.addEventListener("timeupdate", updatePosition, { signal });
    media.addEventListener("seeked", updatePosition, { signal });
    const observer = new ResizeObserver(draw); observer.observe(track);
    signal.addEventListener("abort", () => { observer.disconnect(); if (frame !== null) cancelAnimationFrame(frame); peaks = null; }, { once: true });
    draw();
    if (isAudio && !peaks) void readAudioPeaks(item.value, signal).then(decoded => {
      if (signal.aborted) return;
      peaks = decoded; waveformStatus = ""; draw();
    }).catch(error => {
      if (signal.aborted) return;
      waveformStatus = " · Waveform unavailable; playback and crop still work.";
      updatePosition(); console.warn("[MiniMax H3 Director] Preview waveform decode failed", error);
    });
    return draw;
  }
  function closePreview(discard = false) {
    if (!discard && previewOverlay && previewItemRef) {
      applyPreviewChanges(previewOverlay, previewItemRef);
    }
    previewAbort?.abort(); previewAbort = null;
    previewOverlay?.remove();
    previewOverlay = null;
    previewItemRef = null;
    if (previewCloseFn) window.removeEventListener("keydown", previewCloseFn);
    previewCloseFn = null;
  }
  function applyPreviewChanges(overlay, item) {
    const tsInput = overlay.querySelector(".ds-h3-ts-input");
    const teInput = overlay.querySelector(".ds-h3-te-input");
    const sourceDuration = Number(item.source_duration) || Number(item.duration) || 0;
    if ((item.type === "video" || item.type === "audio") && sourceDuration > 0) {
      const ts = parseFloat(tsInput?.value) ?? 0;
      const te = parseFloat(teInput?.value) ?? sourceDuration;
      mutate(s => {
        const x = s.items.find(i => i.id === item.id);
        if (x) {
          x.trim_start = Math.min(sourceDuration, Math.max(0, ts));
          x.trim_end = Math.min(sourceDuration, Math.max(x.trim_start + 2, te));
          x.duration = x.trim_end - x.trim_start;
        }
      });
    }
  }
  function openPreview(item) {
    if (isLockedSlot(item)) { setStatus("This slot isn't used in L2VA and can't be edited.", true); return; }
    closePreview();
    previewItemRef = item;
    previewAbort = new AbortController();
    const sourceDuration = Number(item.source_duration) || Number(item.duration) || 0;
    const trimStart = Number(item.trim_start || 0);
    const trimEnd = Number(item.trim_end ?? sourceDuration);
    previewOverlay = document.createElement("div"); previewOverlay.className = "ds-h3-preview-overlay";
    previewOverlay.onclick = event => { if (event.target === previewOverlay) closePreview(); };
    const panel = document.createElement("div"); panel.className = "ds-h3-preview-panel";
    const header = document.createElement("div"); header.className = "ds-h3-preview-header";
    const title = document.createElement("span"); title.textContent = `${item.type}: ${String(item.value || "").split("/").pop()}`;
    const close = document.createElement("button"); close.textContent = "×"; close.title = "Close and save (Escape or click outside)"; close.onclick = () => closePreview(false); header.append(title, close);
    const body = document.createElement("div"); body.className = "ds-h3-preview-body";
    const media = document.createElement(item.type === "image" ? "img" : item.type === "audio" ? "audio" : "video"); media.className = "ds-h3-preview-media"; media.src = viewUrl(item.value); if (item.type !== "image") media.controls = true; body.append(media);
    if (item.type !== "image") media.preload = "auto";
    const signal = previewAbort.signal;
    let seekRevision = 0;
    let previewMediaUrl = null;
    const seekPreview = async time => {
      const revision = ++seekRevision;
      const check = () => { if (signal.aborted || revision !== seekRevision) throw new DOMException("Seek cancelled", "AbortError"); };
      const target = Math.max(0, Math.min(sourceDuration, time));
      const seek = async () => {
        if (media.error) throw new Error("Media could not be loaded.");
        if (media.readyState === 0) await waitForPreviewMedia(media, "loadedmetadata", signal);
        if (media.readyState < 3) await waitForPreviewMedia(media, "canplay", signal);
        check();
        if (Math.abs(media.currentTime - target) > 0.001 || media.seeking) {
          const seeked = waitForPreviewMedia(media, "seeked", signal);
          media.currentTime = target;
          await seeked;
        }
        check();
      };
      await seek();
      // Some HTTP sources play but cannot seek (missing byte-range support).
      // A local Blob makes the already-selected media genuinely seekable.
      if (!previewMediaUrl && Math.abs(media.currentTime - target) > 0.05) {
        const response = await fetch(viewUrl(item.value), { signal });
        if (!response.ok) throw new Error(`Media request failed (${response.status})`);
        const blob = await response.blob(); check();
        previewMediaUrl = URL.createObjectURL(blob);
        media.src = previewMediaUrl; media.load();
        await seek();
      }
      if (Math.abs(media.currentTime - target) > 0.05) throw new Error("This media could not seek to the selected position.");
    };
    if (item.type !== "image") signal.addEventListener("abort", () => {
      media.pause(); media.removeAttribute("src"); media.load();
      if (previewMediaUrl) URL.revokeObjectURL(previewMediaUrl);
    }, { once: true });
    const controls = document.createElement("div"); controls.className = "ds-h3-preview-controls";
    if ((item.type === "video" || item.type === "audio") && sourceDuration > 0) {
      const row1 = document.createElement("div"); row1.className = "ds-h3-preview-row";
      const lblTs = document.createElement("span"); lblTs.textContent = "Start:"; row1.appendChild(lblTs);
      const tsInput = document.createElement("input"); tsInput.type = "number"; tsInput.step = "0.25"; tsInput.min = "0"; tsInput.max = String(sourceDuration.toFixed(2)); tsInput.value = String(trimStart.toFixed(2)); tsInput.className = "ds-h3-ts-input"; row1.appendChild(tsInput);
      const lblTe = document.createElement("span"); lblTe.textContent = "End:"; row1.appendChild(lblTe);
      const teInput = document.createElement("input"); teInput.type = "number"; teInput.step = "0.25"; teInput.min = "0"; teInput.max = String(sourceDuration.toFixed(2)); teInput.value = String(trimEnd.toFixed(2)); teInput.className = "ds-h3-te-input"; row1.appendChild(teInput);
      const lblDur = document.createElement("span"); lblDur.textContent = `/ ${sourceDuration.toFixed(2)}s`; row1.appendChild(lblDur);
      const playCropBtn = document.createElement("button"); playCropBtn.textContent = "▶ Play crop"; playCropBtn.title = "Play only the current crop range"; playCropBtn.className = "ds-h3-play-crop-btn"; row1.appendChild(playCropBtn);
      controls.appendChild(row1);
      const rowSlider = document.createElement("div"); rowSlider.className = "ds-h3-preview-row"; rowSlider.style.flexDirection = "column"; rowSlider.style.alignItems = "stretch";
      const minRef = Math.min(2, sourceDuration);
      const updateFromInputs = () => {
        let ts = parseFloat(tsInput.value) ?? 0;
        let te = parseFloat(teInput.value) ?? sourceDuration;
        ts = Math.min(Math.max(0, ts), sourceDuration - minRef);
        te = Math.max(ts + minRef, Math.min(sourceDuration, te));
        tsInput.value = ts.toFixed(2);
        teInput.value = te.toFixed(2);
        const sPct = (ts / sourceDuration) * 100;
        const ePct = (te / sourceDuration) * 100;
        rangeTs.value = sPct; rangeTe.value = ePct;
        syncMarkers();
      };
      const trackBg = document.createElement("div"); trackBg.title = "Drag the highlighted crop to move it; drag either end marker to resize it."; trackBg.style.cssText = "position:relative;height:18px;background:#111a21;border-radius:3px;margin-top:4px;margin-bottom:4px;cursor:grab;";
      const filledBar = document.createElement("div"); filledBar.style.cssText = "position:absolute;top:0;left:0;right:0;bottom:0;border-radius:3px;background:rgba(126,210,157,.25);pointer-events:none;";
      const markerS = document.createElement("div"); markerS.style.cssText = "position:absolute;top:-2px;width:8px;height:22px;background:#f3c67a;border-radius:2px;z-index:3;cursor:pointer;transform:translateX(-50%);";
      const markerE = document.createElement("div"); markerE.style.cssText = "position:absolute;top:-2px;width:8px;height:22px;background:#8dd7ff;border-radius:2px;z-index:3;cursor:pointer;transform:translateX(-50%);";
      const rangeTs = document.createElement("input"); rangeTs.type = "range"; rangeTs.min = "0"; rangeTs.max = "100"; rangeTs.step = "0.1"; rangeTs.value = ((trimStart / sourceDuration) * 100).toFixed(1); rangeTs.style.cssText = "position:absolute;top:0;left:0;width:100%;height:100%;opacity:0;pointer-events:none;z-index:0;";
      const rangeTe = document.createElement("input"); rangeTe.type = "range"; rangeTe.min = "0"; rangeTe.max = "100"; rangeTe.step = "0.1"; rangeTe.value = ((trimEnd / sourceDuration) * 100).toFixed(1); rangeTe.style.cssText = "position:absolute;top:0;left:0;width:100%;height:100%;opacity:0;pointer-events:none;z-index:0;";
      const MARKER_GRAB_RADIUS_PX = 12;
      const pointerPct = pointerX => {
        const rect = trackBg.getBoundingClientRect();
        return ((pointerX - rect.left) / rect.width) * 100;
      };
      let redrawPreviewTimeline = () => {};
      const syncMarkers = () => {
        const sPct = parseFloat(rangeTs.value);
        const ePct = parseFloat(rangeTe.value);
        markerS.style.left = sPct + "%";
        markerE.style.left = ePct + "%";
        filledBar.style.left = sPct + "%";
        filledBar.style.right = (100 - ePct) + "%";
        redrawPreviewTimeline();
      };
      const clampSliders = () => {
        let s = parseFloat(rangeTs.value);
        let e = parseFloat(rangeTe.value);
        const gap = (minRef / sourceDuration) * 100;
        if (e - s < gap) {
          if (dragging === "left") e = s + gap;
          else s = e - gap;
        }
        rangeTs.value = Math.max(0, Math.min(s, 100 - gap));
        rangeTe.value = Math.max(gap, Math.min(e, 100));
        syncMarkers();
        const tsSec = (parseFloat(rangeTs.value) / 100) * sourceDuration;
        const teSec = (parseFloat(rangeTe.value) / 100) * sourceDuration;
        tsInput.value = tsSec.toFixed(2);
        teInput.value = teSec.toFixed(2);
      };
      let dragging = null;
      let cropDragOffset = 0;
      const onStart = pointerX => {
        const pct = pointerPct(pointerX);
        const sPct = parseFloat(rangeTs.value);
        const ePct = parseFloat(rangeTe.value);
        const markerGrabRadius = (MARKER_GRAB_RADIUS_PX / trackBg.getBoundingClientRect().width) * 100;
        if (Math.abs(pct - sPct) <= markerGrabRadius && Math.abs(pct - sPct) <= Math.abs(pct - ePct)) {
          dragging = "left";
        } else if (Math.abs(pct - ePct) <= markerGrabRadius) {
          dragging = "right";
        } else if (pct > sPct && pct < ePct) {
          dragging = "range";
          cropDragOffset = pct - sPct;
        } else {
          dragging = null;
        }
      };
      const onMove = pointerX => {
        if (!dragging) return;
        const pct = pointerPct(pointerX);
        if (dragging === "left") {
          rangeTs.value = Math.max(0, Math.min(100, pct));
        } else if (dragging === "right") {
          rangeTe.value = Math.max(0, Math.min(100, pct));
        } else {
          const width = parseFloat(rangeTe.value) - parseFloat(rangeTs.value);
          const start = Math.max(0, Math.min(100 - width, pct - cropDragOffset));
          rangeTs.value = start;
          rangeTe.value = start + width;
        }
        clampSliders();
      };
      const onEnd = () => { dragging = null; trackBg.style.cursor = "grab"; };
      const onPointerStart = pointerX => { onStart(pointerX); if (dragging) trackBg.style.cursor = "grabbing"; };
      trackBg.addEventListener("mousedown", event => { onPointerStart(event.clientX); });
      window.addEventListener("mousemove", event => { onMove(event.clientX); }, { signal: previewAbort.signal });
      window.addEventListener("mouseup", () => { onEnd(); }, { signal: previewAbort.signal });
      trackBg.addEventListener("touchstart", event => { onPointerStart(event.touches[0].clientX); }, { passive: false });
      trackBg.addEventListener("touchmove", event => { event.preventDefault(); onMove(event.touches[0].clientX); }, { passive: false });
      trackBg.addEventListener("touchend", () => { onEnd(); });
      tsInput.onchange = updateFromInputs;
      teInput.onchange = updateFromInputs;
      let cropPlayback = false;
      const stopCropPlayback = () => { cropPlayback = false; playCropBtn.textContent = "▶ Play crop"; };
      let cropRequest = 0;
      playCropBtn.onclick = async () => {
        const start = Number(tsInput.value);
        const end = Number(teInput.value);
        if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) return;
        const request = ++cropRequest;
        stopCropPlayback(); media.pause();
        playCropBtn.textContent = "Seeking crop…";
        try {
          await seekPreview(start);
          if (request !== cropRequest) return;
          cropPlayback = true;
          playCropBtn.textContent = "Playing crop…";
          await media.play();
        } catch (error) {
          if (request !== cropRequest) return;
          if (error.name !== "AbortError") console.warn("[MiniMax H3 Director] Crop playback failed", error);
          stopCropPlayback();
        }
      };
      media.addEventListener("timeupdate", () => {
        if (cropPlayback && media.currentTime >= Number(teInput.value)) {
          media.pause();
          media.currentTime = Number(teInput.value);
          stopCropPlayback();
        }
      });
      media.addEventListener("pause", () => {
        if (cropPlayback && media.paused) stopCropPlayback();
      });
      media.addEventListener("ended", stopCropPlayback);
      updateFromInputs();
      trackBg.append(filledBar, markerS, markerE, rangeTs, rangeTe);
      rowSlider.appendChild(trackBg);
      markerS.style.height = markerE.style.height = item.type === "audio" ? "92px" : "40px";
      redrawPreviewTimeline = addMediaPreviewTimeline(trackBg, rowSlider, media, item, sourceDuration, rangeTs, rangeTe, signal, time => {
        ++cropRequest; stopCropPlayback(); return seekPreview(time);
      });
      controls.appendChild(rowSlider);
    }
    const row2 = document.createElement("div"); row2.className = "ds-h3-preview-row";
    const saveBtn = document.createElement("button"); saveBtn.textContent = "Save"; saveBtn.className = "ds-h3-save-btn"; saveBtn.onclick = () => { applyPreviewChanges(previewOverlay, item); closePreview(false); }; row2.appendChild(saveBtn);
    const cancelBtn = document.createElement("button"); cancelBtn.textContent = "Cancel"; cancelBtn.onclick = () => { closePreview(true); }; cancelBtn.style.background = "#2c2c2c"; row2.appendChild(cancelBtn);
    controls.appendChild(row2);
    const meta = document.createElement("div"); meta.className = "ds-h3-preview-meta"; meta.textContent = sourceDuration && (item.type === "video" || item.type === "audio") ? `Source: ${sourceDuration.toFixed(2)}s` : "Full media preview";
    panel.append(header, body, controls, meta); previewOverlay.append(panel); document.body.append(previewOverlay);
    previewCloseFn = event => { if (event.key === "Escape") closePreview(); };
    window.addEventListener("keydown", previewCloseFn);
  }
  const syncAttachedPrompts = () => { const attached = state.items.filter(item => String(item.prompt || "").trim()).map((item, index) => ({ id: `attached-${item.id}`, text: String(item.prompt).trim(), enabled: item.enabled !== false, start: Number(item.start) || 0, duration: Number(item.duration) || 1, order: index })); if (attached.length || state.items.every(item => !item.prompt)) state.prompt_blocks = attached; };
  const mutate = fn => { fn(state); syncAttachedPrompts(); state.items.forEach((x, i) => { x.order = i; }); state.prompt_blocks.forEach((x, i) => { x.order = i; }); applyResolution?.(); emit(); render(); };
  const activeItems = () => state.items.filter(x => x.enabled !== false);
  const isReferenceMode = () => mode() === "REF2VA";
  const allowsType = type => isReferenceMode() || (mode() === "Image Inpaint" ? type === "image" : ((mode() === "I2VA" || mode() === "FL2VA" || mode() === "L2VA") && type === "image"));
  const frameSlots = () => mode() === "T2VA" ? [] : mode() === "I2VA" ? [0] : mode() === "FL2VA" ? [0, 1] : mode() === "L2VA" ? [0, 1] : mode() === "Image Inpaint" ? [0] : [];
  const imageCapacity = () => frameSlots().length;
  const isLockedSlot = (item) => mode() === "L2VA" && laneForItem(item) === "image" && item.slot === 0;
  const displayedItems = () => isReferenceMode() ? activeItems() : activeItems().filter(x => x.type === "image" && frameSlots().includes(x.slot)).sort((a, b) => a.slot - b.slot);
  // Display saved references after uploaded media in each lane. These are visual
  // entries only: never claim or mutate the uploaded items' serialized slots.
  const refmodTimelineItems = () => {
    const base = displayedItems();
    const next = { image: MAX.image, video: MAX.video, audio: MAX.audio };
    for (const item of base) {
      const lane = laneForItem(item);
      next[lane] = Math.max(next[lane], (Number(item.slot) || 0) + 1);
      if (hasAudioEcho(item)) next.audio = Math.max(next.audio, (Number(item.audioSlot) || 0) + 1);
    }
    return (state.refmods || []).filter(row => row.enabled !== false && row.name && Number(row.strength ?? 1) > 0)
      .sort((a, b) => a.slot - b.slot).flatMap(row => {
        const entry = refModLibrary.entries.find(candidate => candidate.name === row.name);
        const kinds = entry?.kinds?.length ? entry.kinds : [entry?.kind || row.media_type];
        return kinds.filter(kind => ["image", "video", "audio"].includes(kind)).map((type, index) => {
          const slot = next[type]++;
          return { id: `refmod_${row.slot}_${index}`, type, value: row.name, slot, start: slot,
            duration: type === "image" ? 1 : 2, _isRefMod: true, refmodSlot: row.slot,
            strength: Number(row.strength ?? 1) };
        });
      });
  };
  const ensureLayout = () => { let cursor = 0; state.items.forEach(item => { if (!Number.isFinite(item.start)) item.start = cursor; if (!Number.isFinite(item.duration)) item.duration = item.type === "image" ? 1 : 2; cursor = Math.max(cursor, item.start + item.duration + 0.25); }); };
  let insertAt = 0;
  let selectedId = null;
  let selectedLane = "image";
  let lastTimelineLength = null;
  // Content-fit height is measured from the DOM. It grows the node when
  // content needs more room, and an explicit fit-to-content pass can shrink it.
  // LiteGraph's own node resize is handled separately and never gets overwritten.
  let trackedContentHeight = 850;
  const hiddenLanes = new Set();
  const laneForItem = item => { if (item._audioEcho) return "audio"; if (item.type === "audio") return "audio"; if (item.type === "video") return item.media_mode === "audio" ? "audio" : "video"; return "image"; };
  const hasAudioEcho = item => item.type === "video" && item.media_mode === "video_audio";
  // L2VA displays 2 slots (frameSlots() below) so the same pair of references
  // can be reused when swapping over from FL2VA, but slot 0 is a display-only
  // holdover never read by generation -- new insertions always target slot 1.
  const availableSlots = lane => lane === "audio" ? [...Array(isReferenceMode() ? MAX.audio : 0).keys()] : lane === "video" ? [...Array(isReferenceMode() ? MAX.video : 0).keys()] : isReferenceMode() ? [...Array(MAX.image).keys()] : mode() === "L2VA" ? [1] : frameSlots();
  // A video's own .slot always means its primary lane position (Video lane
  // for V/V+A, Audio lane for A-only). V+A additionally reserves a *second*,
  // independent slot in the Audio lane specifically, tracked via .audioSlot
  // -- this is the one place that needs to know about that second field.
  const occupiedSlotsForLane = (items, lane) => {
    const occupied = new Set(items.filter(x => laneForItem(x) === lane).map(x => x.slot).filter(Number.isInteger));
    if (lane === "audio") items.filter(hasAudioEcho).forEach(x => { if (Number.isInteger(x.audioSlot)) occupied.add(x.audioSlot); });
    return occupied;
  };
  // Handles switching a video between V / A / V+A. A-only moves the item's
  // primary slot into the Audio lane outright; V+A keeps the primary slot in
  // Video and additionally claims a second, independent slot in Audio. Where
  // an item's Audio-lane presence continues across the switch (A -> V+A or
  // V+A -> A), it keeps the same slot number rather than jumping elsewhere.
  // Returns false (leaving target untouched) if the destination lane has no
  // free slot, so the caller can surface that instead of corrupting state.
  const retargetVideoSlots = (items, target, newMode) => {
    const oldMode = ["video", "audio", "video_audio"].includes(target.media_mode) ? target.media_mode : "video";
    if (oldMode === newMode) return true;
    const others = items.filter(x => x.id !== target.id);
    const findFreeSlot = lane => { const occupied = occupiedSlotsForLane(others, lane); return availableSlots(lane).find(index => !occupied.has(index)); };
    const wasInVideoLane = oldMode === "video" || oldMode === "video_audio";
    const willBeInVideoLane = newMode === "video" || newMode === "video_audio";
    if (wasInVideoLane && newMode === "audio") {
      const reused = Number.isInteger(target.audioSlot) ? target.audioSlot : findFreeSlot("audio");
      if (reused == null) return false;
      target.slot = reused; target.start = reused; delete target.audioSlot;
    } else if (oldMode === "audio" && willBeInVideoLane) {
      const newSlot = findFreeSlot("video");
      if (newSlot == null) return false;
      if (newMode === "video_audio") target.audioSlot = target.slot;
      target.slot = newSlot; target.start = newSlot;
    } else if (wasInVideoLane && willBeInVideoLane) {
      if (newMode === "video_audio" && !Number.isInteger(target.audioSlot)) {
        const echoSlot = findFreeSlot("audio");
        if (echoSlot == null) return false;
        target.audioSlot = echoSlot;
      } else if (newMode === "video") {
        delete target.audioSlot;
      }
    }
    target.media_mode = newMode;
    return true;
  };
  const addItem = item => mutate(s => { const lane = laneForItem(item); const occupied = occupiedSlotsForLane(s.items, lane); const slot = availableSlots(lane).find(index => !occupied.has(index)); if (slot == null) throw new Error(`No free ${lane} slot is available.`); s.items.push({ id: idFor(item.type, s.items.length), enabled: true, order: s.items.length, slot, start: slot, duration: item.type === "image" ? 1 : 2, ...item }); });
  const remove = id => mutate(s => { s.items = s.items.filter(x => x.id !== id); if (selectedId === id) selectedId = null; });
  const resetBuilderState = () => { builderState = DEFAULT_BUILDER_STATE(mode()); builderState.mode = mode(); };
  const hasBuilderContent = () => [builderState.imd, builderState.soundscape, builderState.simple_prompt, ...Object.values(builderState.ref || {})].some(value => typeof value === "string" && value !== "N/A" && value.trim());
  const clearAll = () => {
    selectedId = null;
    resetBuilderState();
    if (promptWidget) { promptWidget.value = ""; promptWidget.callback?.(promptWidget.value); }
    // Clearing the Director also removes Forge drafts saved with this node.
    if (window.DaSiWaH3Forge?.clearHistory) window.DaSiWaH3Forge.clearHistory(node);
    else if (node.properties) delete node.properties.dasiwaH3ForgeHistory;
    // The Cast cards describe the characters in those pictures, so they go too.
    if (node.properties) delete node.properties.dasiwaH3ForgeCast;
    mutate(s => { s.items = []; s.prompt_blocks = []; if (s.continuity) s.continuity = { ...DEFAULT_CONTINUITY, session: s.continuity.session }; (s.refmods || []).forEach(row => { row.enabled = false; }); });
    updateRefModActiveBadge();
    setStatus("All media, prompts and Forge drafts cleared.");
  };

  // --- Reference-pack save/load ---
  const REFERENCE_PACK_MARKER = "dasiwa_minimax_h3_reference_pack";
  const VALID_MODES = ["T2VA", "I2VA", "FL2VA", "L2VA", "REF2VA", "Image Inpaint"];
  const PORTABLE_ITEM_KEYS = ["type", "value", "media_mode", "audioSlot", "trim_start", "trim_end", "duration", "source_duration", "source_width", "source_height", "forge_role", "forge_instructions", "forge_keep", "forge_drop", "forge_subject_group", "forge_label", "forge_kinds", "forge_who", "forge_who_axis", "forge_boxes"];
  const toPortableItem = item => { const out = {}; for (const key of PORTABLE_ITEM_KEYS) if (item[key] !== undefined) out[key] = item[key]; return out; };
  const countOf = (items, type) => items.filter(i => i.type === type).length;
  // Counts by which lane an item actually occupies (accounting for A-mode and
  // V+A videos redirecting to/also occupying Audio), not raw item.type. A V+A
  // video counts once toward video and once toward audio here, matching how
  // the Python side's validate_reference_limits double-counts it too.
  const countInLane = (items, lane) => items.filter(i => laneForItem(i) === lane).length + (lane === "audio" ? items.filter(hasAudioEcho).length : 0);
  // HEAD request against the same /view endpoint thumbnails/waveforms already
  // fetch from -- cheap way to tell "file's gone" apart from "just no preview
  // yet" before we commit to adding an item nobody can actually use.
  async function fileExistsOnServer(value) {
    try {
      const response = await fetch(viewUrl(value), { method: "HEAD" });
      return response.ok;
    } catch {
      return false;
    }
  }
  // Real insertion capacity per Model Mode, independent of the live mode() --
  // needed because a failsafe check has to evaluate the file's *target* mode
  // before we've actually switched into it. L2VA's slot 0 is a display-only
  // holdover (see availableSlots/isLockedSlot) so its real capacity is 1, not
  // the 2 slots frameSlots() reports for rendering purposes.
  const insertableSlotCount = (type, targetMode) => {
    if (targetMode === "REF2VA") return MAX[type];
    if (type !== "image") return 0;
    if (targetMode === "T2VA") return 0;
    if (targetMode === "L2VA" || targetMode === "I2VA" || targetMode === "Image Inpaint") return 1;
    if (targetMode === "FL2VA") return 2;
    return 0;
  };
  // Saves each item's rank (0-based position among same-type items, ordered
  // by its current slot) instead of the raw slot number itself, so Load can
  // preserve "which one was first" when remapping onto a different mode's
  // slot space rather than depending on raw slot numbers that may not even
  // exist in the target mode (e.g. REF2VA's slot 7 has no equivalent in FL2VA).
  const buildPortableItems = () => {
    const byType = { image: [], video: [], audio: [] };
    activeItems().filter(i => byType[i.type]).slice().sort((a, b) => (Number(a.slot) || 0) - (Number(b.slot) || 0)).forEach(i => byType[i.type].push(i));
    const out = [];
    for (const type of ["image", "video", "audio"]) byType[type].forEach((item, rank) => out.push({ ...toPortableItem(item), _rank: rank }));
    return out;
  };
  // Base-prompt packs must not inherit the continuation's use_references gate.
  // Only verified ordinary media links are portable; unknown RefMod members
  // remain unverified until Forge can inspect the destination's library.
  const packReferences = () => forgeReferences(activeItems().filter(item => !item._audioEcho && !isLockedSlot(item)), mode());
  const portableReference = (item, rank, kind) => ({ type: item.type, _rank: rank, value: item.value, trim_start: item.trim_start ?? 0, trim_end: item.trim_end ?? "", kind });
  const portableReferenceKey = ref => ref && ["image", "video", "audio"].includes(ref.type) && Number.isInteger(ref._rank) && ref._rank >= 0 && ["Picture", "Video", "Audio"].includes(ref.kind)
    ? JSON.stringify([ref.type, ref._rank, ref.value, ref.trim_start ?? 0, ref.trim_end ?? "", ref.kind]) : null;
  const rewritePackTags = (text, replacements = {}) => String(text || "").replace(/<\s*(Picture|Video|Audio)\s+(\d+)\s*>/g, (_, kind, n) => replacements[`<${kind} ${Number(n)}>`] || "");
  function buildPortablePrompt() {
    const refs = packReferences(), current = referenceSnapshot(refs), mapping = {};
    const ordered = activeItems().slice().sort((a, b) => (Number(a.slot) || 0) - (Number(b.slot) || 0));
    for (const ref of refs) {
      const rank = ordered.filter(item => item.type === ref.item.type).findIndex(item => item.id === ref.item.id);
      for (const [localTag, identity] of Object.entries(referenceSnapshot([ref]))) {
        const tag = Object.keys(current).find(key => current[key] === identity);
        if (tag && builderState.forge_reference_snapshot?.[tag] === identity) mapping[tag] = portableReference(ref.item, rank, localTag.match(/Picture|Video|Audio/)[0]);
      }
    }
    return { prompt_mode: "simple", simple_prompt: String(builderState.simple_prompt || ""), forge_reference_mapping: mapping };
  }
  function restorePackReferences(saved, rawIncoming, placed) {
    const refs = packReferences(), current = referenceSnapshot(refs), replacements = {}, snapshot = {};
    for (const [oldTag, descriptor] of Object.entries(saved?.forge_reference_mapping || {})) {
      const key = portableReferenceKey(descriptor);
      if (!key) continue;
      const candidates = rawIncoming.filter(raw => portableReferenceKey(portableReference(raw, raw._rank, descriptor.kind)) === key);
      if (candidates.length !== 1) continue; // Duplicate ranks/identities are not proof.
      const item = placed.get(candidates[0]);
      const ref = item && refs.find(ref => ref.item.id === item.id);
      if (!ref) continue;
      const identity = Object.entries(referenceSnapshot([ref])).find(([tag]) => tag.startsWith(`<${descriptor.kind} `))?.[1];
      const tag = identity && Object.keys(current).find(tag => current[tag] === identity);
      if (tag) { replacements[oldTag] = tag; snapshot[tag] = identity; }
    }
    const original = builderState.simple_prompt;
    // Legacy/manual packs carry no proof. Preserve their authored prompt,
    // but never label its media links as verified in Forge.
    if (saved?.forge_reference_mapping && Object.keys(saved.forge_reference_mapping).length) builderState.simple_prompt = rewritePackTags(original, replacements);
    builderState.forge_reference_snapshot = snapshot;
    return builderState.simple_prompt !== original;
  }
  const joinText = (a, b) => { a = String(a || "").trim(); b = String(b || "").trim(); return a && b ? `${a}\n\n${b}` : (a || b); };
  // Old reference packs saved six separate fields. Assemble them into the
  // single editable prompt on load rather than silently hiding their text.
  function portablePromptText(saved) {
    if (!saved || typeof saved !== "object") return "";
    if (typeof saved.simple_prompt === "string" && saved.prompt_mode === "simple") return saved.simple_prompt;
    const fields = saved.fields;
    if (!fields || typeof fields !== "object") return "";
    const isRef = Object.prototype.hasOwnProperty.call(fields, "subject_definitions");
    return builderPromptForWidget(isRef ? { ref: fields } : fields, isRef ? "REF2VA" : mode());
  }
  function appendPortablePrompt(saved) {
    builderState.prompt_mode = "simple";
    builderState.simple_prompt = joinText(builderState.simple_prompt, portablePromptText(saved));
  }
  function overwritePortablePrompt(saved) {
    builderState.prompt_mode = "simple";
    builderState.simple_prompt = portablePromptText(saved);
  }
  // Places incoming items rank-first (lowest rank = the slot the target mode
  // actually reads, e.g. Picture 1 / L2VA's working slot), skipping anything
  // beyond what fits -- the failsafe in performLoad should already have
  // blocked that case, this is a defensive backstop only.
  function placeIncomingItems(incoming, placed = new Map()) {
    const byType = { image: [], video: [], audio: [] };
    incoming.forEach(i => { if (byType[i.type]) byType[i.type].push(i); });
    for (const type of ["image", "video", "audio"]) byType[type].sort((a, b) => (Number(a._rank) || 0) - (Number(b._rank) || 0));
    const added = [];
    mutate(s => {
      for (const type of ["image", "video", "audio"]) {
        for (const raw of byType[type]) {
          const lane = laneForItem({ type, media_mode: raw.media_mode });
          const occupied = occupiedSlotsForLane(s.items, lane);
          const slot = availableSlots(lane).find(index => !occupied.has(index));
          if (slot == null) continue;
          const clean = toPortableItem(raw); delete clean.audioSlot;
          const newItem = { ...clean, id: idFor(type, s.items.length), type, enabled: true, order: s.items.length, slot, start: slot, duration: clean.duration ?? (type === "image" ? 1 : 2) };
          if (type === "video" && newItem.media_mode === "video_audio") {
            const echoOccupied = occupiedSlotsForLane(s.items, "audio");
            const echoSlot = availableSlots("audio").find(index => !echoOccupied.has(index));
            if (echoSlot != null) newItem.audioSlot = echoSlot;
            else newItem.media_mode = "video"; // no room for the audio echo -- fall back to video-only rather than a broken half-linked state
          }
          s.items.push(newItem); added.push(newItem); placed.set(raw, newItem);
        }
      }
    });
    return added;
  }
  async function saveReferencePack(dataType) {
    const pack = { [REFERENCE_PACK_MARKER]: true, schema_version: 1, saved_at: new Date().toISOString(), model_mode: mode() };
    if (dataType === "files" || dataType === "all") { pack.items = buildPortableItems(); pack.refmods = state.refmods || []; }
    if (dataType === "prompt" || dataType === "all") pack.prompt = buildPortablePrompt();
    const text = JSON.stringify(pack, null, 2);
    const suggestedName = `minimax-h3-${dataType}-pack-${new Date().toISOString().replace(/[:.]/g, "-")}.json`;
    try {
      if (window.showSaveFilePicker) {
        const handle = await window.showSaveFilePicker({ suggestedName, types: [{ description: "MiniMax H3 reference pack", accept: { "application/json": [".json"] } }] });
        const writable = await handle.createWritable();
        await writable.write(text); await writable.close();
        setStatus("Saved."); return;
      }
    } catch (error) {
      if (error?.name === "AbortError") return;
      console.warn("[MiniMax H3 Director] showSaveFilePicker failed, falling back to download", error);
    }
    const blob = new Blob([text], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a"); link.href = url; link.download = suggestedName; document.body.append(link); link.click(); link.remove();
    URL.revokeObjectURL(url);
    setStatus("Downloaded to your browser's default downloads folder.");
  }
  // loadMode: "append" (never overwrites, errors and stops on overflow) or
  // "overwrite" (replaces whichever data types were selected, same spirit as
  // Clear). dataType: "files" | "prompt" | "all".
  async function performLoad(pack, loadMode, dataType) {
    if (!pack || pack[REFERENCE_PACK_MARKER] !== true) { setStatus("That file isn't a MiniMax H3 reference pack.", true); return; }
    const targetMode = VALID_MODES.includes(pack.model_mode) ? pack.model_mode : mode();
    const wantsFiles = (dataType === "files" || dataType === "all") && Array.isArray(pack.items);
    const wantsPrompt = (dataType === "prompt" || dataType === "all") && pack.prompt;
    // Match _load_refmod_rows: up to eight unique slots (1..8), active
    // rows require a name, and strength must be finite and within 0..1.
    const incomingRefMods = wantsFiles && Array.isArray(pack.refmods) ? pack.refmods.map(row => row && typeof row === "object" ? { ...row } : row) : [];
    const nextRefMods = loadMode === "overwrite" ? incomingRefMods : [...(state.refmods || []), ...incomingRefMods];
    if (wantsFiles) {
      const slots = new Set();
      const invalid = (pack.refmods != null && !Array.isArray(pack.refmods)) || nextRefMods.length > 8 || nextRefMods.some(row => {
        if (!row || !Number.isInteger(Number(row.slot)) || Number(row.slot) < 1 || Number(row.slot) > 8 || slots.has(Number(row.slot))) return true;
        slots.add(Number(row.slot));
        if (row.enabled === false) return false;
        const rawStrength = row.strength === undefined ? 1 : row.strength;
        const strength = Number(rawStrength);
        return typeof row.name !== "string" || !row.name || !["number", "string"].includes(typeof rawStrength) || String(rawStrength).trim() === "" || !Number.isFinite(strength) || strength < 0 || strength > 1;
      });
      if (invalid) { setStatus("Pack RefMods require up to 8 unique slots (1–8), names for enabled rows, and strength between 0 and 1. Resolve conflicting slots before appending.", true); return; }
    }
    const rawIncomingItems = wantsFiles ? pack.items.filter(i => i && ["image", "video", "audio"].includes(i.type)) : [];
    const missingCounts = { image: 0, video: 0, audio: 0 };
    let incomingItems = rawIncomingItems;
    if (rawIncomingItems.length) {
      const checked = await Promise.all(rawIncomingItems.map(async item => ({ item, exists: await fileExistsOnServer(item.value) })));
      incomingItems = checked.filter(c => c.exists).map(c => c.item);
      for (const { item, exists } of checked) if (!exists) missingCounts[item.type] += 1;
    }

    if (wantsFiles) {
      const problems = [];
      for (const lane of ["image", "video", "audio"]) {
        const cap = insertableSlotCount(lane, targetMode);
        const currentCount = loadMode === "append" ? countInLane(activeItems(), lane) : 0;
        const projected = currentCount + countInLane(incomingItems, lane);
        if (projected > cap) problems.push({ label: mediaReferenceName(lane).toLowerCase(), exceedBy: projected - cap });
      }
      if (targetMode === "REF2VA") {
        const laneSum = items => ["image", "video", "audio"].reduce((sum, lane) => sum + countInLane(items, lane), 0);
        const currentTotal = loadMode === "append" ? laneSum(activeItems()) : 0;
        const projectedTotal = currentTotal + laneSum(incomingItems);
        if (projectedTotal > MAX.total) problems.push({ label: "combined total", exceedBy: projectedTotal - MAX.total });
      }
      if (problems.length) {
        window.alert(problems.map(p => `Json reference ${p.label} exceeds max number of files allowed for ${targetMode}. Remove ${p.exceedBy} and try again`).join("\n"));
        return;
      }
    }

    if (targetMode !== mode() && modeWidget) {
      modeWidget.value = targetMode; modeWidget.callback?.(targetMode);
      if ((selectedLane === "audio" || selectedLane === "video") && targetMode !== "REF2VA") selectedLane = "image";
    }

    if (wantsPrompt) { if (loadMode === "overwrite") overwritePortablePrompt(pack.prompt); else appendPortablePrompt(pack.prompt); }
    let added = [];
    const placed = new Map();
    if (wantsFiles) {
      mutate(s => {
        if (loadMode === "overwrite") s.items = s.items.filter(i => !["image", "video", "audio"].includes(i.type));
        s.refmods = nextRefMods;
      });
      added = placeIncomingItems(incomingItems, placed);
    }
    let linksChanged = false;
    if (wantsPrompt && wantsFiles && loadMode === "overwrite") {
      linksChanged = restorePackReferences(pack.prompt, rawIncomingItems, placed);
    } else if (wantsPrompt || (wantsFiles && loadMode === "overwrite")) {
      // Prompt-only loads cannot prove file identity. Appending text may give
      // the same tag two meanings, so do not bless either with an old snapshot.
      if (loadMode === "append" || (wantsFiles && !wantsPrompt)) {
        const original = builderState.simple_prompt;
        builderState.simple_prompt = rewritePackTags(original);
        linksChanged = builderState.simple_prompt !== original;
      }
      builderState.forge_reference_snapshot = {};
    }
    emit(); render();

    for (const item of added) {
      if (item.type === "video") { try { const thumb = await captureFirstFrame(viewUrl(item.value)); if (thumb) mutate(s => { const target = s.items.find(x => x.id === item.id); if (target) target.thumbnail = thumb; }); } catch { /* source file may not exist locally yet */ } }
      else if (item.type === "audio") { void extractWaveform(item.value, item.id); }
    }
    const missingParts = ["image", "video", "audio"].filter(type => missingCounts[type] > 0).map(type => { const label = mediaReferenceName(type).toLowerCase(); const count = missingCounts[type]; return `${count} ${label}${count === 1 ? "" : "s"} ${count === 1 ? "was" : "were"} missing and not loaded.`; });
    if (missingParts.length) window.alert(missingParts.join("\n"));
    setStatus(`${loadMode === "overwrite" ? "Overwrote" : "Appended"} ${dataType === "all" ? "reference files and prompt" : dataType === "files" ? "reference files" : "prompt"} from pack (${targetMode}).${linksChanged ? " Media links were remapped or removed to avoid wrong references; review the prompt." : wantsPrompt && !Object.keys(builderState.forge_reference_snapshot || {}).length ? " Prompt retained; media links are unverified until reviewed in Forge." : ""}`);
  }
  function loadReferencePack(loadMode, dataType) {
    const input = document.createElement("input"); input.type = "file"; input.accept = "application/json,.json";
    input.onchange = async () => {
      const file = input.files?.[0]; if (!file) return;
      let pack;
      try { pack = JSON.parse(await file.text()); } catch { setStatus("That file isn't valid JSON.", true); return; }
      performLoad(pack, loadMode, dataType);
    };
    input.click();
  }
  timeline.addEventListener("keydown", event => { if (event.target instanceof HTMLTextAreaElement || event.target instanceof HTMLInputElement) return; if ((event.key === "Delete" || event.key === "Backspace") && selectedId) { const sel = state.items.find(x => x.id === selectedId); if (sel && isLockedSlot(sel)) { setStatus(`${mediaReferenceName(sel.type)} ${sel.slot + 1} is locked in L2VA mode`, true); return; } event.preventDefault(); event.stopPropagation(); remove(selectedId); } });
  const move = (id, delta) => mutate(s => { const i = s.items.findIndex(x => x.id === id); const j = i + delta; if (i >= 0 && j >= 0 && j < s.items.length) [s.items[i], s.items[j]] = [s.items[j], s.items[i]]; });
  const replace = (id, value) => mutate(s => { const x = s.items.find(i => i.id === id); if (x) x.value = value; });
  const resolutionState = () => ({ aspect: "auto", resolution: "auto", input_scaling: "Auto", custom_aspect_w: 16, custom_aspect_h: 9, custom_mp: 1, custom_width: 1344, custom_height: 768, ...(state.resolution || {}) });
  const snap16 = value => Math.max(MINIMAX_MULTIPLE, Math.round(Number(value) / MINIMAX_MULTIPLE) * MINIMAX_MULTIPLE);
  const sourceDimensions = () => activeItems().filter(item => (item.type === "image" || item.type === "video") && Number(item.source_width) > 0 && Number(item.source_height) > 0).sort((a, b) => (Number(a.slot) || 0) - (Number(b.slot) || 0) || a.order - b.order)[0];
  const selectedAspect = settings => {
    if (settings.aspect === "auto") { const source = sourceDimensions(); return source ? Number(source.source_width) / Number(source.source_height) : 4 / 3; }
    if (settings.aspect === "custom") return Math.max(1, Number(settings.custom_aspect_w) || 16) / Math.max(1, Number(settings.custom_aspect_h) || 9);
    const [w, h] = String(settings.aspect).split(":").map(Number); return w > 0 && h > 0 ? w / h : null;
  };
  const setCanvasWidgets = (width, height) => { let changed = false; for (const [name, value] of [["width", width], ["height", height]]) { const widget = node.widgets?.find(w => w.name === name); if (widget && Number(widget.value) !== value) { widget.value = value; widget.callback?.(value); changed = true; } } if (changed) node.setDirtyCanvas?.(true, true); };
  const resolveCanvas = settings => {
    if (settings.resolution === "custom" && settings.custom_mode === "fixed") return [snap16(settings.custom_width), snap16(settings.custom_height)];
    const aspect = selectedAspect(settings); if (!aspect) return null;
    if (settings.resolution === "auto") { const shortSide = 768; return aspect >= 1 ? [snap16(shortSide * aspect), shortSide] : [shortSide, snap16(shortSide / aspect)]; }
    if (settings.resolution === "custom") { const pixels = Math.max(.01, Number(settings.custom_mp) || 1) * 1024 * 1024; const h = Math.sqrt(pixels / aspect); return [snap16(h * aspect), snap16(h)]; }
    const pixels = Number(RESOLUTION_PRESETS[settings.resolution]) * 1024 * 1024; const h = Math.sqrt(pixels / aspect); return [snap16(h * aspect), snap16(h)];
  };
  const applyResolution = () => { if (loadingGraph || hasExternalCanvas()) return; const canvas = resolveCanvas(resolutionState()); if (canvas) setCanvasWidgets(...canvas); };

  const fileInput = document.createElement("input"); fileInput.type = "file"; fileInput.multiple = true; fileInput.accept = "image/*,video/*,audio/*"; fileInput.hidden = true;
  fileInput.onchange = async () => { for (const file of fileInput.files || []) await acceptFile(file); fileInput.value = ""; };
  timeline.addEventListener("paste", async event => {
    if (event.target instanceof HTMLTextAreaElement || event.target instanceof HTMLInputElement) return;
    const files = [...(event.clipboardData?.files || [])];
    if (!files.length) files.push(...[...(event.clipboardData?.items || [])].filter(item => item.kind === "file").map(item => item.getAsFile()).filter(Boolean));
    if (!files.length) return;
    event.preventDefault(); event.stopPropagation();
    const selected = state.items.find(item => item.id === selectedId);
    if (selected) {
      const replacementFile = files.find(file => { const type = mediaTypeFor(file); return type && allowsType(type) && laneForItem(selected) === (type === "audio" ? "audio" : type === "video" ? "video" : "image"); });
      if (replacementFile) {
        if (isLockedSlot(selected)) { setStatus(`${mediaReferenceName(selected.type)} ${selected.slot + 1} is locked in L2VA mode`, true); return; }
        await replaceSelectedFile(replacementFile, selected);
        return;
      }
    }
    if (mode() === "FL2VA" && selectedLane === "audio") { setStatus("FL2VA supports image references only; select the Image lane.", true); return; }
    setStatus(`Pasting ${files.length} file${files.length === 1 ? "" : "s"} into the ${selectedLane === "audio" ? "Audio" : selectedLane === "video" ? "Video" : "Image"} lane.`);
    for (const file of files) await acceptFile(file, selectedLane);
  });
  async function probeWavDuration(value) {
    try { return wavDurationFromBuffer(await (await fetch(viewUrl(value))).arrayBuffer()); }
    catch (error) { console.warn("[MiniMax H3 Director] WAV metadata probe failed", error); return null; }
  }
  async function probeDuration(value, type) {
    if (type === "image") return null;
    const media = document.createElement(type === "video" ? "video" : "audio");
    media.preload = "metadata";
    media.src = viewUrl(value);
    const duration = await new Promise(resolve => {
      const done = result => { media.remove(); resolve(Number.isFinite(result) ? result : null); };
      media.onloadedmetadata = () => done(media.duration);
      media.onerror = () => done(null);
    });
    return duration ?? (type === "audio" ? await probeWavDuration(value) : null);
  }
  async function probeDimensions(value, type) {
    if (type !== "image" && type !== "video") return null;
    const media = document.createElement(type === "video" ? "video" : "img");
    media.preload = "metadata";
    media.src = viewUrl(value);
    return await new Promise(resolve => {
      const done = () => { const width = type === "video" ? media.videoWidth : media.naturalWidth; const height = type === "video" ? media.videoHeight : media.naturalHeight; media.remove(); resolve(width > 0 && height > 0 ? { source_width: width, source_height: height } : null); };
      if (type === "video") media.onloadedmetadata = done; else media.onload = done;
      media.onerror = () => { media.remove(); resolve(null); };
    });
  }
  async function captureFirstFrame(videoUrl) {
    return await new Promise(resolve => {
      const vid = document.createElement("video");
      vid.preload = "auto"; vid.muted = true; vid.crossOrigin = "";
      const fail = () => { vid.remove(); resolve(null); };
      const draw = () => {
        try {
          const c = document.createElement("canvas");
          c.width = vid.videoWidth || 160; c.height = vid.videoHeight || 96;
          const ctx = c.getContext("2d");
          ctx.drawImage(vid, 0, 0, c.width, c.height);
          vid.remove();
          resolve(c.toDataURL("image/jpeg", 0.7));
        } catch { fail(); }
      };
      vid.onloadeddata = () => { vid.currentTime = 0; };
      vid.onseeked = draw;
      vid.onerror = fail;
      vid.src = videoUrl;
    });
  }
  async function extractWaveform(value, id) {
    try {
      const peaks = await readAudioPeaks(value);
      mutate(s => { const item = s.items.find(x => x.id === id); if (item && item.value === value) item.waveform_peaks = peaks; });
    } catch (error) { console.warn("[MiniMax H3 Director] Audio waveform decode failed", error); }
  }
  async function replaceSelectedFile(file, selected) {
    const type = mediaTypeFor(file);
    const lane = type === "audio" ? "audio" : type === "video" ? "video" : "image";
    if (!type || !allowsType(type) || laneForItem(selected) !== lane) { setStatus(`Paste a compatible ${laneForItem(selected) === "audio" ? "audio" : laneForItem(selected) === "video" ? "video" : "image"} file to replace the selected media.`, true); return; }
    if (count(state, type) - (selected.type === type ? 1 : 0) >= MAX[type]) { setStatus(`Limit reached: ${MAX[type]} ${type}s.`, true); return; }
    try {
      const value = await uploadFile(file, status);
      const [sourceDuration, dimensions] = await Promise.all([probeDuration(value, type), probeDimensions(value, type)]);
      if (sourceDuration !== null && sourceDuration < 2) { setStatus(`${file.name}: MiniMax references must be at least 2 seconds.`, true); return; }
      const duration = sourceDuration === null ? null : Math.min(sourceDuration, 15);
      const thumbnail = type === "video" ? await captureFirstFrame(viewUrl(value)) : null;
      const { thumbnail: oldThumbnail, source_width, source_height, duration: oldDuration, source_duration, trim_start, trim_end, waveform_peaks, ...stable } = selected;
      const item = { ...stable, type, value, thumbnail, ...dimensions, ...(duration !== null ? { duration, source_duration: sourceDuration } : {}), ...((type === "video" || type === "audio") ? { trim_start: 0, trim_end: duration } : {}) };
      mutate(s => { const index = s.items.findIndex(existing => existing.id === selected.id); if (index >= 0) s.items[index] = item; });
      setStatus(`Replaced selected ${mediaReferenceName(type)}.`);
      if (type === "audio") void extractWaveform(value, selected.id);
    } catch (error) { console.error(error); setStatus(`Upload failed: ${error.message || error}`, true); }
  }
  async function acceptFile(file, targetLane = null) { const type = mediaTypeFor(file); const validLane = targetLane === "image" ? type === "image" : targetLane === "video" ? type === "video" : targetLane === "audio" ? (type === "audio" || type === "video") : true; const modeSupportsType = !!type && allowsType(type); const lane = (type === "video" && targetLane === "audio") ? "audio" : type === "audio" ? "audio" : type === "video" ? "video" : "image"; if (!type || !validLane || !modeSupportsType) { const requirement = mode() === "FL2VA" ? "FL2VA supports image references only; video and audio are unavailable." : targetLane ? `Drop ${targetLane === "audio" ? "audio or video" : targetLane === "video" ? "video" : "image"} files on this lane.` : "This media type is not available in the selected MiniMax mode."; setStatus(requirement, true); return; } if (occupiedSlotsForLane(activeItems(), lane).size >= MAX[lane] || activeItems().length >= MAX.total) { setStatus(`Limit reached: ${MAX[lane]} ${lane}s / ${MAX.total} files.`, true); return; } const laneAvail = availableSlots(lane); const laneOccupied = occupiedSlotsForLane(activeItems(), lane); const laneFree = laneAvail.some(slot => !laneOccupied.has(slot)); if (!laneFree) { setStatus(`No free ${lane} slot is available.`, true); return; } try { const value = await uploadFile(file, status); const [sourceDuration, dimensions] = await Promise.all([probeDuration(value, type), probeDimensions(value, type)]); if (sourceDuration !== null && sourceDuration < 2) { setStatus(`${file.name}: MiniMax references must be at least 2 seconds.`, true); return; } const duration = sourceDuration === null ? null : Math.min(sourceDuration, 15); let thumbnail = null; if (type === "video") { thumbnail = await captureFirstFrame(viewUrl(value)); } const item = { type, value, thumbnail, ...dimensions, ...(duration !== null ? { duration, source_duration: sourceDuration } : {}), ...((type === "video" || type === "audio") ? { trim_start: 0, trim_end: duration } : {}), ...(type === "video" && targetLane === "audio" ? { media_mode: "audio" } : {}) }; addItem(item); applyResolution(); const added = state.items[state.items.length - 1]; if (type === "audio") void extractWaveform(value, added.id); setStatus(sourceDuration > 15 ? `${file.name} added; cropped to the first 15 seconds.` : `${file.name} added.`); } catch (error) { setStatus(error.message || "Upload failed", true); } }
  const render = () => {
    if (nodeRemoved) return;
    const focused = document.activeElement;
    const edit = timeline.contains(focused) && ["TEXTAREA", "INPUT"].includes(focused?.tagName) && ["text", "textarea"].includes(focused.type)
      ? { key: focused.dataset.h3FieldKey || focused.getAttribute("aria-label"), value: focused.value, start: focused.selectionStart, end: focused.selectionEnd } : null;
    if (isReferenceMode() && (state.refmods || []).some(row => row.name && row.enabled !== false) &&
        !refModLibrary.loaded && !refModLibrary.loading && !refModLibrary.error) {
      refModLibrary.loading = true;
      void api.fetchApi("/api/dasiwa/refmods").then(response => {
        if (!response.ok) throw new Error("Could not read models/refmods.");
        return response.json();
      }).then(entries => { refModLibrary.entries = entries; refModLibrary.loaded = true; })
        .catch(error => { refModLibrary.error = error.message; })
        .finally(() => { refModLibrary.loading = false; render(); });
    }
    closePromptNumberPopover?.();
    timeline.replaceChildren();
    const selected = state.items.find(item => item.id === selectedId);
    const modeGroup = document.createElement("div"); modeGroup.className = "ds-h3-mode-group"; modeGroup.style.display = "flex"; modeGroup.style.flexDirection = "column"; modeGroup.style.alignItems = "flex-start"; modeGroup.style.gap = "4px"; modeGroup.style.padding = "6px"; modeGroup.style.background = "#0d1217"; modeGroup.style.border = "1px solid #344452"; modeGroup.style.borderRadius = "6px"; modeGroup.style.flexShrink = "0"; modeGroup.style.boxSizing = "border-box"; modeGroup.style.width = "100%";
    const topRow = document.createElement("div"); topRow.className = "ds-h3-modebar"; topRow.style.flexWrap = "wrap"; topRow.style.gap = "8px"; topRow.style.padding = "0"; topRow.style.border = "0"; topRow.style.background = "transparent"; topRow.style.width = "100%"; topRow.style.maxWidth = "100%"; topRow.style.boxSizing = "border-box";
    const controlGroup = () => { const group = document.createElement("span"); group.className = "ds-h3-actions"; group.style.cssText = "gap:4px;flex-wrap:wrap;white-space:nowrap;max-width:100%"; return group; };
    const modesSide = controlGroup(); const modeLabel = document.createElement("span"); modeLabel.textContent = "Model Mode:"; modeLabel.style.cssText = "color:#9fb3c2;font-weight:600"; modesSide.append(modeLabel); ["T2VA", "I2VA", "FL2VA", "L2VA", "REF2VA", "Image Inpaint"].forEach(value => { const button = document.createElement("button"); button.textContent = value; button.classList.toggle("active", mode() === value); button.title = value === "Image Inpaint" ? "One image reference; output exactly one frame through Get Image from Batch." : value; button.onclick = () => { selectRealMode(value); if ((selectedLane === "audio" || selectedLane === "video") && value !== "REF2VA") selectedLane = "image"; }; modesSide.append(button); });
    const ioSide = controlGroup(); ioSide.style.cssText += ";padding-left:8px;border-left:1px solid #344452";
    const actionsSide = controlGroup(); actionsSide.style.cssText += ";padding-left:8px;border-left:1px solid #344452"; const hasContent = state.items.length || state.prompt_blocks?.length || hasBuilderContent() || String(promptWidget?.value || "").trim() || (node.properties?.dasiwaH3ForgeHistory?.length > 0); if (selected) { if (!isLockedSlot(selected)) { const removeButton = document.createElement("button"); removeButton.className = "ds-h3-remove-btn"; removeButton.textContent = "Remove"; removeButton.title = `Remove selected ${selected.type}`; removeButton.onclick = () => remove(selected.id); actionsSide.append(removeButton); } else { setStatus(`${mediaReferenceName(selected.type)} ${selected.slot + 1} is locked in L2VA mode`, true); } } if (hasContent) { const clearButton = document.createElement("button"); clearButton.className = "ds-h3-clear-btn"; clearButton.textContent = "Clear"; clearButton.title = "Remove all media, prompts and Forge drafts"; clearButton.onclick = clearAll; actionsSide.append(clearButton); } else { const clearButton = document.createElement("button"); clearButton.className = "ds-h3-clear-btn ds-h3-clear-btn-empty"; clearButton.textContent = "Clear"; clearButton.title = "Nothing to clear yet"; clearButton.onclick = () => setStatus("Nothing to clear."); actionsSide.append(clearButton); }
    const spacer = document.createElement("span"); spacer.style.flex = "1";
    const docsButton = document.createElement("button"); docsButton.className = "ds-h3-docs"; docsButton.textContent = "?"; docsButton.title = "Open MiniMax H3 Director documentation on GitHub"; docsButton.onclick = () => window.open(REPOSITORY_URL, "_blank", "noopener,noreferrer");
    topRow.append(modesSide, spacer, ioSide, actionsSide, docsButton); modeGroup.append(topRow);
    const modeHint = { T2VA: "T2VA · no input frame", I2VA: "I2VA · one opening-frame slot", FL2VA: "FL2VA · opening and closing-frame slots", L2VA: "L2VA · one closing-frame slot", "Image Inpaint": "Image Inpaint · exactly one image · outputs one frame through Get Image from Batch · no video/audio" }; const hint = document.createElement("div"); hint.className = "ds-h3-mode-hint"; hint.style.fontSize = "11px"; hint.style.color = "#9fb3c2"; hint.style.margin = "0"; hint.textContent = modeHint[mode()] || `REF2VA · up to ${MAX.image} image, ${MAX.video} video, and ${MAX.audio} audio slots · ${MAX.total} combined files maximum`; modeGroup.append(hint);
    timeline.append(modeGroup);

    const resolutionPanel = document.createElement("div"); resolutionPanel.className = "ds-h3-resolution-panel"; resolutionPanel.style.cssText = "width:100%;box-sizing:border-box;display:flex;flex-wrap:wrap;align-items:end;gap:6px;padding:7px;margin-top:6px;background:#0d1217;border:1px solid #344452;border-radius:6px;flex-shrink:0";
    const settings = resolutionState(); const externalCanvas = hasExternalCanvas(); const currentCanvas = externalCanvas ? ["external", "external"] : (resolveCanvas(settings) || [Number(widthWidget?.value) || 1344, Number(heightWidget?.value) || 768]);
    const updateResolution = patch => mutate(s => { s.resolution = { ...resolutionState(), ...patch }; });
    const closeAllMenus = () => resolutionPanel.querySelectorAll(".ds-h3-res-menu.open").forEach(menu => menu.classList.remove("open"));
    const aspectSwatch = id => { if (!String(id).includes(":")) return null; const [w, h] = String(id).split(":").map(Number); if (!w || !h) return null; const boxSize = 15; const box = document.createElement("span"); box.className = "ds-h3-res-swatch-box"; box.style.width = `${Math.round(w >= h ? boxSize : boxSize * w / h)}px`; box.style.height = `${Math.round(w >= h ? boxSize * h / w : boxSize)}px`; const wrap = document.createElement("span"); wrap.className = "ds-h3-res-swatch"; wrap.title = `Aspect ${id}`; wrap.append(box); return wrap; };
    const inputScalingHint = id => ({ Off: "Skip input scaling — references are sent to MiniMax at their original size.", Auto: "Scale references down only when their short edge exceeds 2048 px; smaller inputs pass through untouched.", Target: "Resize references to the selected Aspect & Resolution box (stretch, aspect not preserved).", Fit: "Scale references to fit inside the target box while preserving their aspect ratio.", "Fill and crop": "Scale references to cover the target box, preserving aspect, then crop the overflow.", "Fit and pad": "Scale references to fit inside the target box, preserving aspect, then pad the empty edges.", "Long side with divisible crop": "Scale so the long side matches the target, then crop to an exact, divisible target size." }[id] || "");
    const addDropdown = (label, value, options, onChange, withAspectSwatches = false, withHints = false, groups = null, target = resolutionPanel, actionMenu = false, fixedLabel = null, extraClass = "") => { const field = document.createElement("div"); field.className = extraClass ? `ds-h3-res-field ${extraClass}` : "ds-h3-res-field"; field.textContent = label; const control = document.createElement("span"); control.className = "ds-h3-res-control"; const select = document.createElement("select"); select.className = "ds-h3-res-select"; select.setAttribute("aria-hidden", "true"); options.forEach(([id, text]) => { const option = document.createElement("option"); option.value = id; option.textContent = text; select.append(option); }); select.value = value; select.oninput = event => { const picked = event.target.value; onChange(picked); if (actionMenu) select.value = value; syncButton(); syncMenu(); }; const button = document.createElement("button"); button.type = "button"; button.className = "ds-h3-res-btn"; button.setAttribute("aria-haspopup", "listbox"); button.setAttribute("aria-expanded", "false"); const labelSpan = document.createElement("span"); labelSpan.className = "ds-h3-res-label"; const caret = document.createElement("span"); caret.className = "ds-h3-res-caret"; caret.textContent = "▾"; button.append(labelSpan, caret); const menu = document.createElement("div"); const hasGroups = Array.isArray(groups) && groups.length > 0; menu.className = hasGroups ? "ds-h3-res-menu cols" : (options.length >= 6 ? "ds-h3-res-menu grid" : "ds-h3-res-menu"); if (menu.classList.contains("grid")) { const cols = Math.max(3, Math.min(6, Math.round(Math.sqrt(options.length)))); menu.style.gridTemplateColumns = `repeat(${cols}, minmax(0, 1fr))`; menu.style.width = `${cols * 148}px`; menu.style.maxHeight = "420px"; } if (hasGroups) menu.style.maxHeight = "420px"; menu.setAttribute("role", "listbox"); const syncButton = () => { if (fixedLabel !== null) { labelSpan.textContent = fixedLabel; return; } const current = options.find(([id]) => id === select.value); labelSpan.textContent = current ? current[1] : select.value; const swatch = withAspectSwatches ? aspectSwatch(select.value) : null; const existing = button.querySelector(".ds-h3-res-swatch"); if (existing) existing.remove(); if (swatch) button.insertBefore(swatch, labelSpan); button.title = withHints ? inputScalingHint(select.value) : ""; }; const syncMenu = () => menu.querySelectorAll(".ds-h3-res-item").forEach(item => item.classList.toggle("active", !actionMenu && item.dataset.id === select.value)); const makeItem = ([id, text]) => { const item = document.createElement("button"); item.type = "button"; item.className = "ds-h3-res-item"; item.setAttribute("role", "option"); item.dataset.id = id; if (withAspectSwatches) { const swatch = aspectSwatch(id); if (swatch) item.append(swatch); } const itemLabel = document.createElement("span"); itemLabel.className = "ds-h3-res-item-label"; itemLabel.textContent = text; item.append(itemLabel); if (withHints) item.title = inputScalingHint(id); item.onclick = () => { onChange(id); select.value = actionMenu ? value : id; syncButton(); syncMenu(); closeAllMenus(); button.setAttribute("aria-expanded", "false"); }; return item; }; if (hasGroups) { groups.forEach(group => { const col = document.createElement("div"); col.className = "ds-h3-res-col"; if (group.title) { const title = document.createElement("span"); title.className = "ds-h3-res-col-title"; title.textContent = group.title; col.append(title); } (group.items || []).forEach(pair => col.append(makeItem(pair))); menu.append(col); }); } else { options.forEach(pair => menu.append(makeItem(pair))); } button.onclick = () => { const willOpen = !menu.classList.contains("open"); closeAllMenus(); menu.classList.toggle("open", willOpen); button.setAttribute("aria-expanded", String(willOpen)); if (willOpen) { const margin = 8; const rect = control.getBoundingClientRect(); const menuRect = menu.getBoundingClientRect(); const spaceBelow = window.innerHeight - rect.bottom - margin; const spaceAbove = rect.top - margin; menu.dataset.place = menuRect.height > spaceBelow && spaceAbove > spaceBelow ? "up" : "down"; let left = rect.left; if (left + menuRect.width > window.innerWidth - margin) left = Math.max(margin, window.innerWidth - margin - menuRect.width); menu.style.left = `${left - rect.left}px`; } }; syncButton(); syncMenu(); control.append(select, button, menu); field.append(control); target.append(field); };
    const dataTypeLabels = [["files", "Reference Files"], ["prompt", "Prompts"], ["all", "All"]];
    addDropdown("", "load-picker", [], id => { const [loadMode, dataType] = id.split(":"); loadReferencePack(loadMode, dataType); }, false, false, [
      { title: "Append", items: dataTypeLabels.map(([id, text]) => [`append:${id}`, text]) },
      { title: "Overwrite", items: dataTypeLabels.map(([id, text]) => [`overwrite:${id}`, text]) },
    ], ioSide, true, "Load", "ds-h3-io-dropdown load");
    addDropdown("", "save-picker", dataTypeLabels, id => { void saveReferencePack(id); }, false, false, null, ioSide, true, "Save", "ds-h3-io-dropdown save");
    const exportButton = document.createElement("button");
    exportButton.type = "button";
    exportButton.className = "ds-h3-refmod-export-action";
    exportButton.textContent = "Create RefMod";
    exportButton.title = "Choose references, preview their crops and save an H3 RefMod safetensors bundle without generating a video.";
    exportButton.onclick = openRefModExport;
    ioSide.append(exportButton);
    const disableWhenExternal = () => { if (externalCanvas) resolutionPanel.querySelectorAll("select,input,button").forEach(control => { control.disabled = true; }); };
    const ratioOf = id => { const [w, h] = String(id).split(":").map(Number); return w && h ? w / h : 0; };
    const aspectItems = { general: [], horizontal: [], square: [], vertical: [] };
    ASPECT_OPTIONS.forEach(pair => { const [id] = pair; if (id === "auto" || id === "custom" || !id.includes(":")) aspectItems.general.push(pair); else { const [w, h] = id.split(":").map(Number); aspectItems[w > h ? "horizontal" : w < h ? "vertical" : "square"].push(pair); } });
    aspectItems.horizontal.sort((a, b) => ratioOf(a[0]) - ratioOf(b[0]));
    aspectItems.vertical.sort((a, b) => ratioOf(a[0]) - ratioOf(b[0]));
    const resNames = Object.keys(RESOLUTION_PRESETS);
    const pVal = n => Number(String(n).replace(/K$/i, "000").replace(/p$/i, ""));
    const mpVal = n => Number((String(n).match(/^([\d.]+)\s*MP/) || [])[1] || 0);
    addDropdown("ASPECT", settings.aspect, ASPECT_OPTIONS, aspect => updateResolution({ aspect }), true, false, [
      { title: "General", items: aspectItems.general },
      { title: "Horizontal", items: aspectItems.horizontal },
      { title: "Square", items: aspectItems.square },
      { title: "Vertical", items: aspectItems.vertical },
    ]);
    addDropdown("RESOLUTION", settings.resolution, [["auto", "Native (ShortEdge 768px)"], ...resNames.map(name => [name, name]), ["custom", "CUSTOM"]], resolution => updateResolution({ resolution }), false, false, [
      { title: "General", items: [["auto", "Native (ShortEdge 768px)"], ["custom", "CUSTOM"]] },
      { title: "###p", items: resNames.filter(n => !/MP/.test(n)).sort((a, b) => pVal(a) - pVal(b)).map(n => [n, n]) },
      { title: "MP", items: resNames.filter(n => /MP/.test(n)).sort((a, b) => mpVal(a) - mpVal(b)).map(n => [n, n]) },
    ]);
    addDropdown("INPUT SCALING", settings.input_scaling, [["Off", "Off"], ["Auto", "Native (ShortEdge 2048px)"], ["Target", "Target · Selected Aspect & Resolution"], ["Fit", "Fit"], ["Fill and crop", "Fill and crop"], ["Fit and pad", "Fit and pad"], ["Long side with divisible crop", "Long side with divisible crop"]], input_scaling => updateResolution({ input_scaling }), false, true);
    if (mode() === "REF2VA") {
      const refModField = document.createElement("div"); refModField.className = "ds-h3-res-field"; refModField.textContent = "SAVED REFERENCES";
      const refModButton = document.createElement("button"); refModButton.type = "button"; refModButton.className = "ds-h3-res-btn ds-h3-refmod-button"; refModButton.title = "Open saved RefMod reference settings"; refModButton.onclick = () => openRefModOverlay(refModButton);
      const refModLabel = document.createElement("span"); refModLabel.textContent = "REFMOD";
      refModActiveBadge = document.createElement("span"); refModActiveBadge.className = "ds-h3-refmod-badge-inline"; refModButton.append(refModLabel, refModActiveBadge); updateRefModActiveBadge();
      refModField.append(refModButton); resolutionPanel.append(refModField);
    }
    if (settings.aspect === "custom") { for (const [name, key] of [["W", "custom_aspect_w"], ["H", "custom_aspect_h"]]) { const field = document.createElement("label"); field.style.cssText = "display:flex;flex-direction:column;gap:3px;font-size:10px;color:#9fb3c2;width:56px"; field.textContent = `RATIO ${name}`; const input = document.createElement("input"); input.type = "number"; input.min = "1"; input.step = "1"; input.className = "ds-h3-res-num"; input.value = settings[key]; input.onchange = event => updateResolution({ [key]: Math.max(1, Number(event.target.value) || 1) }); field.append(input); resolutionPanel.append(field); } }
    if (settings.resolution === "custom") { addDropdown("CUSTOM", settings.custom_mode || "mp", [["mp", "Megapixels"], ["fixed", "Fixed pixels"]], custom_mode => updateResolution({ custom_mode })); const customKey = (settings.custom_mode || "mp") === "mp" ? "custom_mp" : "custom_width"; if (customKey === "custom_mp") { const field = document.createElement("label"); field.style.cssText = "display:flex;flex-direction:column;gap:3px;font-size:10px;color:#9fb3c2;width:76px"; field.textContent = "MP"; const input = document.createElement("input"); input.type = "number"; input.min = ".01"; input.step = ".01"; input.className = "ds-h3-res-num"; input.value = settings.custom_mp; input.onchange = event => updateResolution({ custom_mp: Number(event.target.value) || settings.custom_mp }); field.append(input); resolutionPanel.append(field); } else { const dimensions = document.createElement("div"); dimensions.className = "ds-h3-fixed-dimensions"; dimensions.style.cssText = "display:flex;gap:6px;align-items:end"; const dimensionField = (label, value, onChange) => { const field = document.createElement("label"); field.style.cssText = "display:flex;flex-direction:column;gap:3px;font-size:10px;color:#9fb3c2;width:76px"; field.textContent = label; const input = document.createElement("input"); input.type = "number"; input.min = "16"; input.step = "16"; input.className = "ds-h3-res-num"; input.value = value; input.onchange = event => onChange(Number(event.target.value) || value); field.append(input); return field; }; const widthField = dimensionField("WIDTH", settings.custom_width, custom_width => updateResolution({ custom_width })); const heightField = dimensionField("HEIGHT", settings.custom_height, custom_height => updateResolution({ custom_height })); dimensions.append(widthField, heightField); resolutionPanel.append(dimensions); } }
    disableWhenExternal();
    const readout = document.createElement("span"); readout.style.cssText = "margin-left:auto;font-size:11px;color:#7ee19d;white-space:nowrap"; readout.textContent = externalCanvas ? "External width/height overwrite · Director sizing and input scaling disabled" : `${settings.aspect === "auto" ? "Auto 768px" : settings.aspect} · ${settings.resolution === "auto" ? "Auto 768px" : settings.resolution} · ${currentCanvas[0]} × ${currentCanvas[1]} · 32px H3 grid`; resolutionPanel.append(readout); timeline.append(resolutionPanel);

    const lengthWidget = node.widgets?.find(w => w.name === "duration"); const timelineSeconds = Math.max(1, Number(lengthWidget?.value) || 5); lastTimelineLength = timelineSeconds;

    ensureLayout();
    const track = document.createElement("div"); track.className = "ds-h3-track"; track.addEventListener("pointerdown", () => timeline.focus());
    const trackInner = document.createElement("div"); trackInner.className = "ds-h3-track-inner";
    trackInner.onclick = event => { if (event.target !== trackInner) return; const rect = trackInner.getBoundingClientRect(); insertAt = Math.max(0, Math.round(((event.clientX - rect.left) / scale) * 4) / 4); status.textContent = `Insert cursor: ${insertAt.toFixed(2)}s · choose + image, + video, + audio, or + text.`; trackInner.style.setProperty("--insert-x", `${insertAt * scale}px`); };
    const laneTypes = mode() === "T2VA" ? [] : !isReferenceMode() ? ["Image"] : ["Image", "Video", "audio"]; const laneHeight = 120; const trackEntries = (() => { const base = displayedItems(); const echoes = base.filter(hasAudioEcho).filter(item => Number.isInteger(item.audioSlot)).map(item => ({ ...item, _audioEcho: true, slot: item.audioSlot })); const refmods = isReferenceMode() ? refmodTimelineItems() : []; return [...base, ...echoes, ...refmods]; })(); const scale = 48; const audioSlotWidth = sourceDuration => Math.round(Math.max(180, Math.min(420, 96 * Math.log2(Math.max(2, sourceDuration) + 1)))); const slotWidthFor = item => item && (item.type === "audio" || item.type === "video") ? audioSlotWidth(Number(item.source_duration) || item.duration) : 112; const laneNameFor = item => laneForItem(item) === "audio" ? "audio" : laneForItem(item) === "video" ? "Video" : "Image"; const slotItem = (lane, slot) => trackEntries.find(item => laneNameFor(item) === lane && item.slot === slot); const slotLeft = (lane, slot) => { let left = 6; for (let index = 0; index < slot; index += 1) left += slotWidthFor(slotItem(lane, index)) + 8; return left; }; const acceptLaneDrop = async (event, targetLane) => { event.preventDefault(); event.stopPropagation(); trackInner.classList.remove("over"); const rect = trackInner.getBoundingClientRect(); insertAt = Math.max(0, Math.round(((event.clientX - rect.left) / scale) * 4) / 4); trackInner.style.setProperty("--insert-x", `${insertAt * scale}px`); for (const file of event.dataTransfer.files || []) await acceptFile(file, targetLane); }; const imageSlotCount = () => mode() === "T2VA" ? 0 : mode() === "I2VA" || mode() === "Image Inpaint" ? 1 : mode() === "L2VA" ? 2 : mode() === "FL2VA" ? 2 : MAX.image; const videoSlotCount = () => isReferenceMode() ? MAX.video : 0; const slotExtent = lane => Array.from({ length: Math.max(lane === "audio" ? MAX.audio : lane === "Video" ? videoSlotCount() : imageSlotCount(), 1 + Math.max(-1, ...trackEntries.filter(item => laneNameFor(item) === lane).map(item => item.slot))) }, (_, index) => slotWidthFor(slotItem(lane, index)) + 8).reduce((sum, width) => sum + width, 6); trackInner.style.width = `${Math.max(240, slotExtent("Image"), slotExtent("Video"), slotExtent("audio"))}px`; trackInner.style.height = `${laneTypes.length * laneHeight}px`; track.style.display = laneTypes.length ? "" : "none"; trackInner.style.background = `repeating-linear-gradient(0deg, transparent 0, transparent ${laneHeight - 1}px, #344452 ${laneHeight - 1}px, #344452 ${laneHeight}px), repeating-linear-gradient(90deg,#111a21 0,#111a21 49px,#1b2933 50px)`; const ruler = document.createElement("div"); ruler.className = "ds-h3-ruler"; for (let second = 0; second <= timelineSeconds; second++) { if (second % 2 !== 0) continue; const mark = document.createElement("div"); mark.style.position = "absolute"; mark.style.left = `${second * scale}px`; mark.style.bottom = "0"; mark.style.fontSize = "9px"; mark.style.color = "#8fa3b2"; mark.textContent = `${second}s`; ruler.appendChild(mark); } track.append(ruler);
    const lanes = new Map(); laneTypes.forEach((type, index) => { const lane = document.createElement("div"); const targetLane = type === "audio" ? "audio" : type === "Video" ? "video" : "image"; const m = mode(); const audioDisabledByMode = m === "T2VA" || m === "I2VA" || m === "FL2VA" || m === "L2VA" || m === "Image Inpaint"; const videoDisabledByMode = m !== "REF2VA"; const supported = !(targetLane === "audio" && audioDisabledByMode) && !(targetLane === "video" && videoDisabledByMode); const slotCount = targetLane === "audio" ? MAX.audio : targetLane === "video" ? videoSlotCount() : imageSlotCount(); lane.className = `ds-h3-timeline-lane ${targetLane}${selectedLane === targetLane ? " selected" : ""}${supported ? "" : " disabled"}`; lane.style.top = `${index * laneHeight}px`; lane.onclick = () => { if (!supported) { setStatus(m === "T2VA" ? "T2VA has no input lanes." : targetLane === "video" ? "This mode does not support video references." : audioDisabledByMode ? "This mode does not support audio references." : "", true); return; } selectedLane = targetLane; setStatus(`${type === "audio" ? "Audio" : type} lane selected. Paste files here with Ctrl+V.`); render(); }; lane.ondragover = event => { if ([...event.dataTransfer.items].some(item => item.kind === "file")) { event.preventDefault(); if (supported) trackInner.classList.add("over"); } }; lane.ondragleave = () => trackInner.classList.remove("over"); lane.ondrop = event => { if (!supported) { event.preventDefault(); event.stopPropagation(); setStatus(targetLane === "video" ? "This mode does not support video references." : audioDisabledByMode ? "This mode does not support audio references." : "", true); return; } selectedLane = targetLane; acceptLaneDrop(event, targetLane); }; const label = document.createElement("span"); label.className = "ds-h3-lane-label"; label.textContent = `${type}${selectedLane === targetLane ? " · selected" : ""}`; label.style.display = hiddenLanes.has(type) ? "none" : "block"; lane.append(label); for (let slotIndex = 0; slotIndex < slotCount; slotIndex += 1) { if (slotItem(type, slotIndex)) continue; const isL2VADeadSlot = m === "L2VA" && targetLane === "image" && slotIndex === 0; const slot = document.createElement("span"); slot.className = `ds-h3-empty-slot${isL2VADeadSlot ? " ds-h3-empty-slot-dead" : ""}`; slot.textContent = isL2VADeadSlot ? "Not Used" : "+"; slot.style.left = `${slotLeft(type, slotIndex)}px`; slot.style.width = `${slotWidthFor(null)}px`; if (isL2VADeadSlot) { const lockIcon = document.createElement("span"); lockIcon.className = "ds-h3-lock-icon"; lockIcon.textContent = "🔒"; slot.style.position = "relative"; slot.appendChild(lockIcon); } if (!m.includes("T2VA") && supported && !isL2VADeadSlot) { slot.onclick = event => { event.stopPropagation(); selectedLane = targetLane; const accepts = targetLane === "audio" ? "audio/*,video/*" : targetLane === "video" ? "video/*" : "image/*"; fileInput.accept = accepts; fileInput.click(); }; } else if (isL2VADeadSlot) { slot.onclick = event => { event.stopPropagation(); setStatus("This slot isn't used in L2VA — new images always go to the working slot.", true); }; } lane.append(slot); } lanes.set(type, lane); trackInner.append(lane); });
    trackEntries.forEach(item => { const clip = document.createElement("div"); clip.className = `ds-h3-clip ${item.type} ${selectedId === item.id ? "selected" : ""}${isLockedSlot(item) ? " locked" : ""}${item._audioEcho ? " audio-echo" : ""}${item._isRefMod ? " refmod" : ""}`; clip.textContent = mediaLabel(item); clip.title = item.type === "text" ? String(item.value || "") : String(item.value || ""); clip.style.display = "block"; if (item._isRefMod) { const badge = document.createElement("span"); badge.className = "ds-h3-refmod-badge"; badge.textContent = `REFMOD ${item.refmodSlot}`; clip.append(badge); const strengthLabel = document.createElement("span"); strengthLabel.className = "ds-h3-refmod-strength"; strengthLabel.textContent = `strength ${(Number(item.strength) * 100).toFixed(0)}%`; clip.append(strengthLabel); } const bgSrc = item._isRefMod ? null : item.type === "image" ? viewUrl(item.value) : item.thumbnail || null; if (bgSrc) { clip.style.backgroundImage = `linear-gradient(90deg, rgba(20,35,45,.78), rgba(20,35,45,.5)), url("${bgSrc}")`; clip.style.backgroundSize = "cover"; clip.style.backgroundPosition = "center"; } item.slot = Number.isInteger(item.slot) ? item.slot : trackEntries.filter(x => laneNameFor(x) === laneNameFor(item)).indexOf(item); item.start = item.slot; item.duration = Number.isFinite(item.duration) ? item.duration : 1; const visualStart = item.start; const sourceDuration = Number(item.source_duration) || item.duration; const clipWidth = slotWidthFor(item); clip.style.left = `${slotLeft(laneNameFor(item), item.slot)}px`; clip.style.top = "7px"; clip.style.width = `${clipWidth}px`; clip.style.setProperty("--clip-width", `${clipWidth}px`); clip.dataset.slot = String(item.slot); const identity = document.createElement("span"); identity.className = "ds-h3-clip-identity"; const displayLane = laneNameFor(item); const isL2VAUnusedSlot = mode() === "L2VA" && displayLane === "Image" && item.slot === 0; const displayTypeName = laneNameFor(item) === "audio" ? "Audio" : mediaReferenceName(item.type); const typePosition = trackEntries.filter(entry => laneNameFor(entry) === displayLane && !(mode() === "L2VA" && displayLane === "Image" && entry.slot === 0)).sort((a, b) => a.slot - b.slot).indexOf(item) + 1; const isChainLinked = hasAudioEcho(item) || item._audioEcho; identity.textContent = isL2VAUnusedSlot ? "Not Used" : `${isChainLinked ? "🔗 " : ""}${displayTypeName} ${typePosition}`; if (isChainLinked) identity.title = item._audioEcho ? "This is the embedded audio from a Video+Audio reference — change or remove it from that video's V/A/V+A controls" : "This video's audio is also linked in the Audio lane"; clip.append(identity); if (isLockedSlot(item)) { const lockIcon = document.createElement("span"); lockIcon.className = "ds-h3-lock-icon"; lockIcon.textContent = "🔒"; clip.append(lockIcon); } if (item.type === "video" && !item._audioEcho && !item._isRefMod) { const streamControls = document.createElement("span"); streamControls.className = "ds-h3-video-stream-controls"; const currentMediaMode = ["video", "audio", "video_audio"].includes(item.media_mode) ? item.media_mode : "video"; [["video", "V", "Video only"], ["audio", "A", "Audio only"], ["video_audio", "V+A", "Video + embedded audio"]].forEach(([value, label, title]) => { const button = document.createElement("button"); button.textContent = label; button.title = title; button.classList.toggle("active", value === currentMediaMode); button.onpointerdown = event => event.stopPropagation(); button.onclick = event => { event.stopPropagation(); let failed = false; mutate(s => { const target = s.items.find(x => x.id === item.id); if (!target) return; if (!retargetVideoSlots(s.items, target, value)) failed = true; }); if (failed) setStatus("No free slot is available for that mode — free up a slot first.", true); }; streamControls.append(button); }); clip.append(streamControls); const videoScale = document.createElement("span"); videoScale.className = "ds-h3-video-scale"; videoScale.title = "Full source-duration scale"; clip.append(videoScale); } if (selectedId === item.id && !item._audioEcho) { const close = document.createElement("button"); close.className = "ds-h3-clip-close"; close.textContent = "×"; close.title = item._isRefMod ? `Disable RefMod ${item.refmodSlot}` : `Remove selected ${item.type}`; close.onclick = event => { event.stopPropagation(); if (item._isRefMod) { mutate(s => { const row = (s.refmods || []).find(r => r.slot === item.refmodSlot); if (row) row.enabled = false; }); updateRefModActiveBadge(); render(); } else { remove(item.id); } }; clip.append(close); }
      const cropReadout = document.createElement("span"); cropReadout.className = "ds-h3-crop-readout"; if (item.type === "video" || item.type === "audio") { cropReadout.textContent = `crop ${Number(item.trim_start || 0).toFixed(2)}s–${item.trim_end == null ? "end" : Number(item.trim_end).toFixed(2) + "s"}`; clip.append(cropReadout); } if (item.type === "video") { for (const edge of ["start", "end"]) { const marker = document.createElement("span"); marker.className = `ds-h3-crop-marker ${edge}`; marker.style.left = `${(Number(edge === "start" ? item.trim_start || 0 : item.trim_end ?? sourceDuration) / sourceDuration) * 100}%`; clip.append(marker); } } if (item.type === "audio") { const peaks = Array.isArray(item.waveform_peaks) ? item.waveform_peaks : []; const waveform = document.createElement("canvas"); waveform.className = "ds-h3-waveform"; waveform.width = 720; waveform.height = 160; waveform.title = peaks.length ? "Full audio waveform; crop markers show the selected reference window" : "Decoding audio waveform…"; const context = waveform.getContext("2d"); if (context && peaks.length) { const center = waveform.height / 2; context.fillStyle = "rgba(126, 225, 157, .8)"; for (let x = 0; x < waveform.width; x += 1) { const peakIndex = Math.min(peaks.length - 1, Math.floor((x / waveform.width) * peaks.length)); const amplitude = (Math.log1p(9 * peaks[peakIndex]) / Math.log(10)) * (waveform.height - 16) * .45; context.fillRect(x, center - amplitude, 1, amplitude * 2); } } const cropStartMarker = document.createElement("span"); cropStartMarker.className = "ds-h3-audio-crop-marker start"; const cropEndMarker = document.createElement("span"); cropEndMarker.className = "ds-h3-audio-crop-marker end"; const updateAudioCropMarkers = () => { const startPercent = Math.max(0, Math.min(100, (Number(item.trim_start || 0) / sourceDuration) * 100)); const endPercent = Math.max(startPercent, Math.min(100, (Number(item.trim_end ?? sourceDuration) / sourceDuration) * 100)); cropStartMarker.style.left = `${startPercent}%`; cropEndMarker.style.left = `${endPercent}%`; }; updateAudioCropMarkers(); clip.append(waveform, cropStartMarker, cropEndMarker); }
      const resize = (edge, event) => { event.stopPropagation(); clip.setPointerCapture?.(event.pointerId); const origin = event.clientX; const start = item.start; const duration = item.duration; const sourceDuration = Number(item.source_duration) || duration; const minimumReferenceDuration = Math.min(2, sourceDuration); const cropStartAtDrag = Number(item.trim_start) || 0; const cropEndAtDrag = Number(item.trim_end) || sourceDuration; const onMove = moveEvent => { const delta = (item.type === "audio" || item.type === "video") ? ((moveEvent.clientX - origin) / clipWidth) * sourceDuration : (moveEvent.clientX - origin) / scale; if (edge === "left") { if (item.type === "video" || item.type === "audio") { item.trim_start = Math.min(cropEndAtDrag - minimumReferenceDuration, Math.max(0, Math.round((cropStartAtDrag + delta) * 4) / 4)); item.duration = Math.min(15, Math.max(minimumReferenceDuration, Math.round((cropEndAtDrag - item.trim_start) * 4) / 4)); item.trim_end = cropEndAtDrag; } else { const nextStart = Math.max(0, Math.round((start + delta) * 4) / 4); const end = start + duration; item.start = Math.min(nextStart, end - 0.25); item.duration = Math.max(0.25, Math.round((end - item.start) * 4) / 4); item.trim_start = item.start; } } else if (item.type === "video" || item.type === "audio") { item.trim_end = Math.min(sourceDuration, Math.max(cropStartAtDrag + minimumReferenceDuration, Math.round((cropEndAtDrag + delta) * 4) / 4)); item.duration = Math.min(15, Math.max(minimumReferenceDuration, Math.round((item.trim_end - cropStartAtDrag) * 4) / 4)); item.trim_end = cropStartAtDrag + item.duration; } else { item.duration = Math.max(0.25, Math.round((duration + delta) * 4) / 4); item.trim_end = item.start + item.duration; } if (item.type === "video" || item.type === "audio") { cropReadout.textContent = `crop ${Number(item.trim_start || 0).toFixed(2)}s–${Number(item.trim_end).toFixed(2)}s / ${sourceDuration.toFixed(2)}s`; setStatus(`${edge === "left" ? "Crop start" : "Crop end"}: ${cropReadout.textContent}`); } if (item.type === "video" || item.type === "audio") { const startPercent = Math.max(0, Math.min(100, (Number(item.trim_start || 0) / sourceDuration) * 100)); const endPercent = Math.max(startPercent, Math.min(100, (Number(item.trim_end ?? sourceDuration) / sourceDuration) * 100)); const [cropStartMarker, cropEndMarker] = clip.querySelectorAll(".ds-h3-crop-marker, .ds-h3-audio-crop-marker"); if (cropStartMarker) cropStartMarker.style.left = `${startPercent}%`; if (cropEndMarker) cropEndMarker.style.left = `${endPercent}%`; } clip.style.left = `${slotLeft(laneNameFor(item), item.slot)}px`; clip.style.width = `${clipWidth}px`; }; const onUp = () => { clip.removeEventListener("pointermove", onMove); clip.removeEventListener("pointerup", onUp); if (item._block) { item._block.start = item.start; item._block.duration = item.duration; } mutate(() => {}); }; clip.addEventListener("pointermove", onMove); clip.addEventListener("pointerup", onUp); };
      const leftGrip = document.createElement("span"); leftGrip.className = "ds-h3-grip left"; leftGrip.onpointerdown = event => { if (isLockedSlot(item)) return; resize("left", event); }; const rightGrip = document.createElement("span"); rightGrip.className = "ds-h3-grip right"; rightGrip.onpointerdown = event => { if (isLockedSlot(item)) return; resize("right", event); }; clip.append(leftGrip, rightGrip); if (item.type === "video" || item.type === "audio") { leftGrip.style.display = "none"; rightGrip.style.display = "none"; clip.querySelectorAll(".ds-h3-crop-marker, .ds-h3-audio-crop-marker").forEach(marker => { marker.onpointerdown = event => { if (isLockedSlot(item)) return; resize(marker.classList.contains("start") ? "left" : "right", event); }; }); }
      if (!isLockedSlot(item) && !item._isRefMod) { const editBtn = document.createElement("button"); editBtn.textContent = "☰"; editBtn.className = "ds-h3-edit-btn"; editBtn.title = "Open preview and details"; editBtn.onclick = event => { event.stopPropagation(); openPreview(item); }; clip.append(editBtn); }
      clip.onclick = event => { if (event.target !== clip || item._isRefMod) return; selectedId = item.id; render(); }; clip.onpointerdown = event => { selectedId = item.id; if (event.target !== clip) return; if (isLockedSlot(item) || item._audioEcho || item._isRefMod) return; event.stopPropagation(); clip.setPointerCapture?.(event.pointerId); const origin = event.clientX; const originalLeft = slotLeft(laneNameFor(item), item.slot); const lane = laneNameFor(item); const slotCount = lane === "audio" ? MAX.audio : lane === "Video" ? videoSlotCount() : imageSlotCount(); let dragged = false; const onMove = moveEvent => { dragged ||= Math.abs(moveEvent.clientX - origin) >= 4; if (dragged) clip.style.left = `${originalLeft + moveEvent.clientX - origin}px`; }; const onUp = moveEvent => { clip.removeEventListener("pointermove", onMove); clip.removeEventListener("pointerup", onUp); if (!dragged) return; const rect = trackInner.getBoundingClientRect(); const x = moveEvent.clientX - rect.left; const slotOptions = (mode() === "L2VA" && lane === "Image") ? [1] : Array.from({ length: slotCount }, (_, slot) => slot); const targetSlot = slotOptions.reduce((nearest, slot) => Math.abs((slotLeft(lane, slot) + slotWidthFor(slotItem(lane, slot)) / 2) - x) < Math.abs((slotLeft(lane, nearest) + slotWidthFor(slotItem(lane, nearest)) / 2) - x) ? slot : nearest, slotOptions[0]); mutate(s => { const moved = s.items.find(x => x.id === item.id); if (!moved) return; const occupant = s.items.find(x => x.id !== moved.id && laneForItem(x) === laneForItem(moved) && x.slot === targetSlot); if (occupant && isLockedSlot(occupant)) return; const previousSlot = moved.slot; moved.slot = targetSlot; moved.start = targetSlot; if (occupant) { occupant.slot = previousSlot; occupant.start = previousSlot; } }); }; clip.addEventListener("pointermove", onMove); clip.addEventListener("pointerup", onUp); }; lanes.get(laneNameFor(item)).append(clip); }); track.append(trackInner); timeline.append(track);
    // Unified prompt-builder form replacing legacy per-item/global prompts
    buildContinuityControls(timeline);
    const promptPanel = document.createElement("div"); promptPanel.className = "ds-h3-prompt-panel";
    buildSimpleForm(promptPanel);
    if (hasExternalPrompt() && !isContinuing()) {
      promptPanel.classList.add("disabled");
      promptPanel.querySelectorAll("textarea, input, button").forEach(el => { el.disabled = true; });
      const note = document.createElement("div"); note.className = "ds-h3-small ds-h3-ext-note";
      note.textContent = "External prompt detected — builder fields are disabled.";
      promptPanel.prepend(note);
    }
    promptPanel.addEventListener("focusin", event => { if (event.target.tagName === "TEXTAREA") refModPromptField = event.target; });
    timeline.append(promptPanel);
    // Prompt text is edited on the corresponding media row and synchronized to prompt_blocks.
    timeline.append(status);
    if (edit?.key) {
      const replacement = Array.from(timeline.querySelectorAll("textarea,input")).find(el => (el.dataset.h3FieldKey || el.getAttribute("aria-label")) === edit.key);
      if (replacement) { replacement.value = edit.value; replacement.focus({ preventScroll: true }); replacement.setSelectionRange(edit.start, edit.end); }
    }
    scheduleSourceCheck();
    syncNodeBounds?.("grow");
  };
  let domWidget;
  // Report the measured content through the widget's layout API. Classic's
  // DOM margin is part of its allocation, whereas Vue supplies its own insets.
  const minimumNodeSize = [440, 520];
  const minimumUiHeight = 490;
  const widgetMargin = 10;
  let syncingNodeBounds = false;
  let layoutFrame = 0;
  let pendingLayout = "grow";
  const uiHeight = () => Math.max(minimumUiHeight, trackedContentHeight);
  const widgetHeight = () => uiHeight() + widgetMargin * 2;

  // Coalesce content/width changes after layout, including mount and renderer
  // switches. Preserve manual sizes above the content minimum; never resize
  // synchronously from onResize.
  const syncNodeBounds = (strategy = "grow") => {
    if (nodeRemoved) return;
    if (!layoutFrame || strategy === "fit") pendingLayout = strategy;
    if (layoutFrame) return;
    layoutFrame = requestAnimationFrame(() => {
      layoutFrame = 0;
      if (nodeRemoved || !node.graph || node.flags?.collapsed || !timeline.isConnected || !timeline.offsetWidth) return;
      trackedContentHeight = Math.max(minimumUiHeight, Math.ceil(timeline.offsetHeight));
      timelineHost.style.height = `${uiHeight()}px`;
      for (const key of ["height", "min-height", "max-height"]) {
        timelineHost.style.setProperty(`--comfy-widget-${key}`, `${uiHeight()}px`);
      }

      const [currentWidth, currentHeight] = node.size;
      const width = Math.max(minimumNodeSize[0], currentWidth);
      const vueNode = timelineHost.closest(".lg-node");
      // Native slots and widgets have different heights in the two renderers.
      // Subtract the allocated widget space to measure only Vue's node chrome;
      // Classic's computeSize already accounts for its slots, widgets and gaps.
      const requiredHeight = vueNode
        ? vueNode.offsetHeight - timelineHost.parentElement.offsetHeight - LiteGraph.NODE_TITLE_HEIGHT + uiHeight()
        : node.computeSize()[1];
      const height = pendingLayout === "fit"
        ? Math.max(minimumNodeSize[1], requiredHeight)
        : Math.max(currentHeight, requiredHeight);
      if (width !== currentWidth || height !== currentHeight) {
        syncingNodeBounds = true;
        try { node.setSize?.([width, height]); }
        finally { syncingNodeBounds = false; }
      }
      node.graph?.setDirtyCanvas(true, true);
    });
  };

  if (node.addDOMWidget) {
    domWidget = node.addDOMWidget("minimax_h3_director_ui", "custom", timelineHost, {
      serialize: false,
      hideOnZoom: false,
      // Canvas-only UI: listing it in the right-side properties panel re-parents
      // it there and leaves widget.width at the panel width (#97).
      hideInPanel: true,
      margin: widgetMargin,
      getMinHeight: widgetHeight,
      getMaxHeight: widgetHeight,
      getHeight: widgetHeight,
    });
    domWidget.computeSize = () => [node.size[0], widgetHeight()];
  }
  const layoutObserver = new ResizeObserver(() => syncNodeBounds("grow"));
  layoutObserver.observe(timeline);

  const oldResize = node.onResize;
  node.onResize = function (...args) {
    oldResize?.apply(this, args);
    if (!syncingNodeBounds) syncNodeBounds("grow");
  };
  const restorePersistedState = () => {
    if (loadingGraph) return;
    state = parseState(dataWidget.value);
    // API producers may specify only input scaling; keep their explicit canvas.
    if (!state.resolution?.resolution) state.resolution = { ...state.resolution, resolution: "custom", custom_mode: "fixed", custom_width: Number(widthWidget?.value), custom_height: Number(heightWidget?.value) };
    for (const key of Object.keys(fieldHeights)) delete fieldHeights[key];
    for (const [key, value] of Object.entries(state.field_heights || {})) {
      const height = Number(value);
      if (Number.isFinite(height) && height >= 60) fieldHeights[key] = height;
    }
    selectedId = null;
    const m = mode();
    const baseDefaults = DEFAULT_BUILDER_STATE(m);
    const rawBuilder = builderWidget?.value || state.builder_state;
    if (rawBuilder) {
      try {
        const parsed = typeof rawBuilder === "string" ? JSON.parse(rawBuilder) : rawBuilder;
        if (parsed && typeof parsed === "object") {
          builderState = { ...baseDefaults, ...parsed, ref: { ...baseDefaults.ref, ...(parsed.ref || {}) } };
          builderState.mode = m;
        }
      } catch { /* fall back to defaults */ }
    } else {
      builderState = baseDefaults;
      builderState.mode = m;
    }
    migratePromptToSingleField();
    applyResolution();
    emit();
    syncNodeBounds();
    render();
    if (state.continuity?.session) void refreshContinuity();
    void Promise.all(state.items.filter(item => item.type === "video" && !item.thumbnail).map(async item => {
      const thumb = await captureFirstFrame(viewUrl(item.value));
      if (thumb) mutate(s => { const x = s.items.find(i => i.id === item.id); if (x) x.thumbnail = thumb; });
    })).then(render);
  };
  const oldSerialize = node.onSerialize;
  node.onSerialize = function (...args) {
    applyResolution();
    oldSerialize?.apply(this, args);
    // LiteGraph snapshots widget values before onSerialize runs. Keep the
    // serialized copy in sync if the restored canvas was stale at queue time.
    const saved = args[0];
    if (!saved || hasExternalCanvas()) return;
    for (const name of ["width", "height"]) {
      const widgets = node.widgets?.filter(w => w.serialize !== false) || [];
      const index = widgets.findIndex(w => w.name === name);
      if (index < 0) continue;
      if (Array.isArray(saved.widgets_values)) saved.widgets_values[index] = widgets[index].value;
      if (saved.widgets_values_named) saved.widgets_values_named[name] = widgets[index].value;
    }
  };
  const oldConfigure = node.onConfigure;
  node.onConfigure = function (...args) {
    oldConfigure?.apply(this, args);
    requestAnimationFrame(restorePersistedState);
  };
  const oldConnectionsChange = node.onConnectionsChange;
  node.onConnectionsChange = function (...args) {
    oldConnectionsChange?.apply(this, args);
    const linked = hasExternalPrompt();
    if (linked !== lastExternalPromptLinked) {
      lastExternalPromptLinked = linked;
      requestAnimationFrame(render);
    }
    const externalCanvasLinked = hasExternalCanvas();
    if (externalCanvasLinked !== lastExternalCanvasLinked) {
      lastExternalCanvasLinked = externalCanvasLinked;
      requestAnimationFrame(render);
    }
  };
  node.__dasiwaH3RestorePersistedState = restorePersistedState;
  node.__dasiwaH3State = () => state; node.__dasiwaH3Render = render;
  // H3 Forge (js/minimax_h3_forge.js) reads the timeline from here and writes
  // its result back through apply(), so the builder fields, the Simple box and
  // the hidden widgets all update the same way a typed edit does.
  // What this mode uses, as the timeline shows it: every enabled item in
  // REF2VA, only the frame slots' pictures in I2VA / FL2VA / L2VA, nothing in
  // T2VA. Media left on the timeline from another mode stays hidden, and so
  // stays out of Forge's request.
  const forgeItems = () => displayedItems().filter(item => !item._audioEcho && !isLockedSlot(item)).map(item => ({ ...item, lane: laneForItem(item) }));
  const forgeRefs = () => {
    const c = continuityContext();
    if (c && (mode() !== "REF2VA" || !c.use_references)) return [];
    const refs = forgeReferences(forgeItems(), mode(), node.properties?.dasiwaH3ForgeSubjectGroups);
    for (const row of (mode() === "REF2VA" ? state.refmods || [] : []).filter(r => r.name && r.enabled !== false && Number(r.strength ?? 1) > 0).sort((a, b) => a.slot - b.slot)) {
      const entry = refModLibrary.entries.find(e => e.name === row.name);
      if (!entry) continue; // Missing files are also skipped by the Director backend.
      const kinds = Array.isArray(entry.kinds) && entry.kinds.length ? entry.kinds : [entry.kind];
      kinds.forEach((kind, member) => {
        if (["image", "video", "audio"].includes(kind)) {
          // The chosen role is part of the identity: definitions written for another role are not inherited.
          const { key, ...intent } = refModRole(row, kind);
          refs.push({ id: `refmod-${row.slot}-${row.name}-${member}-${kind}${key}`, kind, ...intent, stream: kind === "video" ? "video" : undefined, instructions: refModDescription(row, entry, member), saved_reference: true });
        }
      });
    }
    return refs;
  };
  node.__dasiwaH3Continuity = {
    existingDefinitions: () => {
      const c = continuityState(), current = refPromptFields(activePrompt());
      const fromContinuation = isContinuing() && current;
      const baseFields = typeof builderState.simple_prompt === "string" ? refPromptFields(builderState.simple_prompt) || {} : builderState.ref || {};
      const fields = fromContinuation ? current : baseFields;
      const text = String(fields.subject_definitions || "");
      const refs = forgeRefs();
      return inheritedDefinitions(text, fromContinuation ? c.forge_reference_snapshot || {} : builderState.forge_reference_snapshot || {}, referenceSnapshot(refs));
    },
    insertTemplate: () => {
      if (!isContinuing() || mode() !== "REF2VA") return false;
      const c = continuityState(), snapshot = referenceSnapshot(forgeRefs());
      const text = activePrompt();
      const inherited = node.__dasiwaH3Continuity.existingDefinitions();
      const remapped = refPromptFields(text) ? inheritedDefinitions(text, c.forge_reference_snapshot || {}, snapshot).text : text;
      setActivePrompt(refTemplate(remapped, inherited.text));
      c.forge_reference_snapshot = snapshot;
      emit(); render();
      setStatus(`Continuity prompt structured; next action retained.${inherited.warning ? " " + inherited.warning : ""} Define any new subjects in subject_definitions; reference images supply media, not automatic feature descriptions.`);
      return true;
    },
  };
  node.__dasiwaH3Forge = {
    mode, promptStyle, setStatus, continuity: continuityContext, contextKey: forgeContextKey,
    currentPrompt: activePrompt,
    setUseReferences: enabled => { continuityState().use_references = !!enabled; emit(); render(); },
    references: forgeRefs,
    prepareReferences: async () => {
      if ((state.refmods || []).some(r => r.name && r.enabled !== false && Number(r.strength ?? 1) > 0) && !refModLibrary.loaded) {
        const response = await api.fetchApi("/api/dasiwa/refmods");
        if (!response.ok) throw new Error("Could not read saved reference metadata.");
        refModLibrary.entries = await response.json(); refModLibrary.loaded = true;
      }
    },
    updateReference: (id, patch) => {
      const item = state.items.find(i => i.id === id);
      if (!item) return false;
      for (const key of ["forge_role", "forge_instructions", "forge_keep", "forge_drop", "forge_subject_group", "forge_label"]) if (typeof patch[key] === "string") item[key] = patch[key];
      // The picture buttons' extras: empty means the single label says it all,
      // and is removed rather than stored, so the item reads as it always did.
      for (const key of ["forge_kinds", "forge_who", "forge_who_axis", "forge_boxes"]) if (typeof patch[key] === "string") { if (patch[key]) item[key] = patch[key]; else delete item[key]; }
      emit(); return true;
    },
    existingDefinitions: () => isContinuing() ? node.__dasiwaH3Continuity.existingDefinitions() : { text: "", warning: "" },
    outputCanvas: () => {
      if (node.inputs?.some(input => ["external_width_overwrite", "external_height_overwrite"].includes(input.name) && input.link != null)) return null;
      const width = Number(node.widgets?.find(w => w.name === "width")?.value);
      const height = Number(node.widgets?.find(w => w.name === "height")?.value);
      return [width, height].every(value => Number.isInteger(value) && value > 0 && value <= 8192) ? { width, height } : null;
    },
    duration: () => Number(node.widgets?.find(w => w.name === "duration")?.value) || null,
    items: () => activeItems().filter(item => !item._audioEcho && !isLockedSlot(item)).map(item => ({ ...item, lane: laneForItem(item) })),
    apply: (result) => {
      if (result.mode !== mode() || Boolean(result.continuity) !== isContinuing() || (result.contextKey && result.contextKey !== forgeContextKey())) {
        setStatus("Draft is stale: source, duration, model or prompt changed. Generate again.", true); return false;
      }
      if (isContinuing()) {
        continuityState().continuation_prompt = result.simple_prompt; continuityState().idea = "";
        continuityState().forge_reference_snapshot = result.reference_snapshot || referenceSnapshot(forgeRefs());
        emit(); render(); return true;
      }
      builderState.forge_reference_snapshot = result.reference_snapshot || referenceSnapshot(forgeRefs());
      if (result.mode === "REF2VA") builderState.ref = { ...(builderState.ref || {}), ...result.fields.ref };
      else Object.assign(builderState, result.fields);
      builderState.simple_prompt = result.simple_prompt;
      builderState.prompt_mode = "simple";
      emit(); render();
      // The char counter only recounts on input; nudge it so it shows the new prompt.
      requestAnimationFrame(() => timeline.querySelectorAll(".ds-h3-prompt-panel").forEach(p => p.dispatchEvent(new Event("input", { bubbles: true }))));
      return true;
    },
  };
  if (modeWidget) { const old = modeWidget.callback; modeWidget.callback = function (...args) { old?.apply(this, args); render(); }; }
  const extWidget = externalPromptWidget();
  if (extWidget) { const old = extWidget.callback; extWidget.callback = function (...args) { old?.apply(this, args); render(); }; }
  const lengthWidget = node.widgets?.find(w => w.name === "duration");
  if (lengthWidget) { const old = lengthWidget.callback; lengthWidget.callback = function (...args) { old?.apply(this, args); emit(); render(); }; }
  const fpsWidget = node.widgets?.find(w => w.name === "frame_rate");
  if (fpsWidget) { const old = fpsWidget.callback; fpsWidget.callback = function (...args) { old?.apply(this, args); emit(); render(); }; }
  const oldDrawForeground = node.onDrawForeground;
  node.onDrawForeground = function (...args) { oldDrawForeground?.apply(this, args); const seconds = Math.max(1, Number(lengthWidget?.value) || 5); if (seconds !== lastTimelineLength) render(); };
  node.__dasiwaH3LengthPoll = window.setInterval(() => { const seconds = Math.max(1, Number(lengthWidget?.value) || 5); if (seconds !== lastTimelineLength) render(); }, 200);
  node.__dasiwaH3ExtPoll = window.setInterval(() => {
    const linked = hasExternalPrompt();
    if (linked !== lastExternalPromptLinked) {
      lastExternalPromptLinked = linked;
      render();
    }
    const externalCanvasLinked = hasExternalCanvas();
    if (externalCanvasLinked !== lastExternalCanvasLinked) {
      lastExternalCanvasLinked = externalCanvasLinked;
      render();
    }
  }, 300);
  const oldRemoved = node.onRemoved;
  node.onRemoved = function (...args) {
    nodeRemoved = true;
    closeContinuityAdvanced?.();
    closeClipAssembly?.();
    window.clearTimeout(checkTimer); checkAbort?.abort();
    layoutObserver.disconnect();
    if (layoutFrame) cancelAnimationFrame(layoutFrame);
    window.DaSiWaH3Forge?.close?.(node);
    closePreview(true);
    closePromptNumberPopover?.();
    activeRefModOverlayCleanup?.();
    activeRefModExportCleanup?.();
    document.removeEventListener("keydown", onRefModReloadKey);
    api.removeEventListener?.("df_h3_continuity_saved", onContinuitySaved);
    window.clearInterval(node.__dasiwaH3LengthPoll);
    window.clearInterval(node.__dasiwaH3ExtPoll);
    oldRemoved?.apply(this, args);
  };
  syncNodeBounds();
  requestAnimationFrame(() => syncNodeBounds("grow"));
  render();
}

installH3VaeErrorPopup();
installSegmentGraphValidation(app);

app.registerExtension({
  name: "DaSiWa.MiniMaxH3Director",
  init() { installApiGraphMigration(app); },
  beforeConfigureGraph(graphData) { migrateWorkflow(graphData); },
  beforeLoadGraph() { loadingGraph = true; },
  afterConfigureGraph() {
    loadingGraph = false;
    // API imports skip loadedGraphNode; restore before the host saves its snapshot.
    // Recurse: loadingGraph also suppressed loadedGraphNode restores inside subgraphs.
    const seen = new Set();
    const visit = graph => { if (!graph || seen.has(graph)) return; seen.add(graph); for (const node of graph._nodes || []) { node.__dasiwaH3RestorePersistedState?.(); visit(node.subgraph); } };
    visit(app.graph);
  },
  afterLoadGraph() { loadingGraph = false; },
  onGraphLoadError() { loadingGraph = false; },
  nodeCreated(node) {
    if (node.comfyClass === DIRECTOR_ID) install(node);
  },
  loadedGraphNode(node) {
    if (node.comfyClass === DIRECTOR_ID) {
      install(node);
      node.__dasiwaH3RestorePersistedState?.();
    }
  }
});
