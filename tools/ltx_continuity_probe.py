#!/usr/bin/env python3
"""Minimal LTX continuity workflow (API format): build, submit and poll one segment on a running ComfyUI.

  ltx_continuity_probe.py --port 8197 --session demo --prompt "..." --seconds 5            # new take (checkpoint 1)
  ltx_continuity_probe.py --port 8197 --session demo --prompt "..." --seconds 4 --source <clip_id> --overlap 25

`--dump` prints the graph instead of submitting it. Use --family ltx25 for the single-file Gemma 4 text encoder.
The Director can replace the two empty-latent nodes (E1/E2): connect its video_latent/audio_latent outputs instead.
"""
import argparse, json, sys, time, urllib.request

PRESETS = {
    "ltx23": {"unet": "LTX2/DasiwaLTX23_dragonleapV4_INT8ConvRot.safetensors", "clip": ["gemma_3_12B_it_fp8_e4m3fn.safetensors", "ltx-2.3_text_projection_bf16.safetensors"],
              "vae": "LTX2/LTX23_video_vae_bf16.safetensors", "avae": "LTX2/LTX23_audio_vae_bf16.safetensors"},
    "ltx25": {"unet": "LTX2/ltx25_v1.1-fp8_scaled.safetensors", "clip": ["gemma4_12b_ltx25-int8.safetensors"],
              "vae": "LTX2/LTX25_video_vae.safetensors", "avae": "LTX2/LTX25_audio_vae.safetensors"},
}


def frames_for(seconds, fps):
    return round(seconds * fps / 8) * 8 + 1


def graph(a):
    p = PRESETS[a.family]
    fps = a.fps
    total = frames_for(a.seconds, fps) + (a.overlap - 1 if a.source else 0) // 8 * 8
    clip = ({"class_type": "DualCLIPLoader", "inputs": {"clip_name1": p["clip"][0], "clip_name2": p["clip"][1], "type": "ltxv"}} if len(p["clip"]) == 2
            else {"class_type": "CLIPLoader", "inputs": {"clip_name": p["clip"][0], "type": "ltxv", "device": "default"}})
    g = {
        "U": {"class_type": "UNETLoader", "inputs": {"unet_name": p["unet"], "weight_dtype": "default"}},
        "C": clip,
        "V": {"class_type": "VAELoader", "inputs": {"vae_name": p["vae"]}},
        "AV": {"class_type": "VAELoader", "inputs": {"vae_name": p["avae"]}},
        "P": {"class_type": "CLIPTextEncode", "inputs": {"text": a.prompt, "clip": ["C", 0]}},
        "N": {"class_type": "CLIPTextEncode", "inputs": {"text": a.negative, "clip": ["C", 0]}},
        "CN": {"class_type": "LTXVConditioning", "inputs": {"positive": ["P", 0], "negative": ["N", 0], "frame_rate": fps}},
        "E1": {"class_type": "EmptyLTXVLatentVideo", "inputs": {"width": a.width, "height": a.height, "length": total, "batch_size": 1}},
        "E2": {"class_type": "LTXVEmptyLatentAudio", "inputs": {"frames_number": total, "frame_rate": int(fps), "batch_size": 1, "audio_vae": ["AV", 0]}},
        "CP": {"class_type": "DaSiWaLTXContinuityPrepare", "inputs": {
            "positive": ["CN", 0], "negative": ["CN", 1], "vae": ["V", 0], "video_latent": ["E1", 0], "audio_latent": ["E2", 0],
            "session": a.session, "source_id": a.source or "", "overlap_frames": a.overlap, "strength": a.strength, "fps": fps, "capture": True}},
        "CAT": {"class_type": "LTXVConcatAVLatent", "inputs": {"video_latent": ["CP", 2], "audio_latent": ["CP", 3]}},
        "RN": {"class_type": "RandomNoise", "inputs": {"noise_seed": a.seed}},
        "KS": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": a.sampler}},
        "SC": {"class_type": "BasicScheduler", "inputs": {"model": ["U", 0], "scheduler": a.scheduler, "steps": a.steps, "denoise": 1.0}},
        "GU": {"class_type": "CFGGuider", "inputs": {"model": ["U", 0], "positive": ["CP", 0], "negative": ["CP", 1], "cfg": a.cfg}},
        "S": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["RN", 0], "guider": ["GU", 0], "sampler": ["KS", 0], "sigmas": ["SC", 0], "latent_image": ["CAT", 0]}},
        "SEP": {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["S", 0]}},
        "CR": {"class_type": "LTXVCropGuides", "inputs": {"positive": ["CP", 0], "negative": ["CP", 1], "latent": ["SEP", 0]}},
        "CA": {"class_type": "DaSiWaLTXContinuityAppend", "inputs": {"video_latent": ["CR", 2], "audio_latent": ["SEP", 1], "context": ["CP", 4], "prompt": a.prompt}},
        "D": {"class_type": "VAEDecode", "inputs": {"samples": ["CA", 0], "vae": ["V", 0]}},
        "AD": {"class_type": "LTXVAudioVAEDecode", "inputs": {"samples": ["CA", 1], "audio_vae": ["AV", 0]}},
        "X": {"class_type": "DaSiWa_EnhancedVideoCombine", "inputs": {
            "images": ["D", 0], "frame_rate": fps, "codec": "Auto", "container": "Auto", "bit_depth": "Auto", "quality": 20, "log_level": "Standard",
            "pingpong": False, "save_metadata": False, "filename_prefix": f"ltxcont/{a.session}", "save_output": True, "pass_frames": False,
            "crop_to_audio": False, "audio_codec": "Auto", "audio_bitrate": "192k", "save_first_frame": False, "save_last_frame": False,
            "seed": a.seed, "audio": ["AD", 0]}},
        "PB": {"class_type": "DaSiWaLTXContinuityPublish", "inputs": {"filename": ["X", 1], "ticket": ["CA", 2]}},
    }
    return g


def call(base, path, body=None):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode() if body is not None else None, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8197); ap.add_argument("--family", choices=PRESETS, default="ltx23")
    ap.add_argument("--session", default="probe"); ap.add_argument("--source", default=""); ap.add_argument("--overlap", type=int, default=25)
    ap.add_argument("--prompt", default="A woman in a red coat walks along a rainy street at night, neon signs, cinematic, she says hello")
    ap.add_argument("--negative", default="blurry, distorted, watermark"); ap.add_argument("--seconds", type=float, default=4)
    ap.add_argument("--fps", type=float, default=24); ap.add_argument("--width", type=int, default=768); ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--steps", type=int, default=8); ap.add_argument("--cfg", type=float, default=1.0); ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--sampler", default="euler"); ap.add_argument("--scheduler", default="linear_quadratic"); ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--dump", action="store_true")
    a = ap.parse_args()
    g = graph(a)
    if a.dump:
        print(json.dumps(g, indent=1)); return
    base = f"http://127.0.0.1:{a.port}"
    pid = call(base, "/prompt", {"prompt": g})["prompt_id"]
    t0 = time.time()
    while True:
        h = call(base, f"/history/{pid}")
        if pid in h and h[pid]["status"].get("completed") is not None:
            st = h[pid]["status"]; print(json.dumps({"status": st["status_str"], "seconds": round(time.time() - t0, 1)}))
            for m in st.get("messages", []):
                if m[0] == "execution_error": print(json.dumps(m[1])[:1500])
            print(json.dumps(h[pid]["outputs"])[:800]); break
        time.sleep(3)


if __name__ == "__main__":
    main()
