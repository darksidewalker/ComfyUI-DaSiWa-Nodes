#!/usr/bin/env python3
"""Rebuild the README hero and feature tiles in assets/readme/.

The tiles are composed from the node screenshots in assets/, so rerun this after
replacing a screenshot. Needs Pillow and a Chromium binary (--chrome, or the
newest Playwright headless shell). The Chakra Petch fonts (OFL) are read from
--fonts; without them a system font is used. The icons are Phosphor SVG files (MIT).
"""
import argparse
import html
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
OUT = ASSETS / "readme"

CSS = """
@font-face{font-family:CP;font-weight:700;src:url('%(fonts)s/ChakraPetch-Bold.ttf')}
@font-face{font-family:CP;font-weight:600;src:url('%(fonts)s/ChakraPetch-SemiBold.ttf')}
*{box-sizing:border-box;margin:0}
body{width:%(w)dpx;height:%(h)dpx;overflow:hidden;background:transparent;position:relative;
 font-family:'Adwaita Sans',Inter,sans-serif;color:#f1efed}
.stage{position:absolute;inset:0 0 %(bar)dpx 0;overflow:hidden;
 background:radial-gradient(90%% 120%% at 85%% 0%%,#4a0d13 0%%,transparent 60%%),
 radial-gradient(#ffffff0d 1.5px,transparent 1.6px) 0 0/32px 32px,#120a0c}
.shot{position:absolute;border-radius:12px;box-shadow:0 18px 50px #000b,0 0 0 1px #ffffff1f}
.bar{position:absolute;left:0;right:0;bottom:0;height:%(bar)dpx;border-top:5px solid #a31d25;
 background:linear-gradient(90deg,#120a0c,#3b0d12);padding:0 44px;display:flex;flex-direction:column;justify-content:center}
.bar b{font:700 %(title)dpx/1.12 CP,sans-serif}
.bar span{font-size:%(sub)dpx;color:#cdb6b6;margin-top:6px}
"""

# Shots: (file, left, top, width, clip_top, clip_height); the clip is in source pixels, 0 height = all.
TILES = {
    "image-tools": ("Resize & Resolution", "Sharp batch resizing and the right size for every model", [
        ("DaSiWa-Torch-Resize.png", 70, 40, 540, 0, 0),
        ("ResolutionScaleCalculator.png", 650, 40, 560, 0, 0)]),
    "metadata": ("Civitai-ready Images", "Prompts, LoRA hashes and workflow saved in the picture", [
        ("DaSiWa-MetadataImageSaver.png", -560, 40, 1800, 0, 0)]),
    "rtx": ("RTX Enhancement", "Denoise, deblur, upscale and generate frames", [
        ("RTX_FrameGeneration.png", 60, 50, 660, 0, 0),
        ("RTX_UpscalerRefiner.png", 770, 50, 450, 0, 0)]),
    "export": ("Video Export & Loops", "AV1, VP9, H.265 and H.264 with sound and preview", [
        ("DaSiWa-Enhanced-Video-Combine.png", 60, 40, 560, 0, 0),
        ("DaSiWa-Seamless-Loop.png", 670, 60, 550, 0, 0),
        ("DaSiWa-Watermark.png", 720, 380, 450, 0, 0)]),
    "prompt-builder": ("Wildcards & Presets", "Weighted prompts from a library you can edit", [
        ("DaSiWa_Wildcard_Preset_Prompt_Builder.png", 60, 40, 560, 0, 570),
        ("DaSiWa_Wildcard_Preset_Prompt_Builder.png", 660, 40, 560, 570, 609)]),
    "system-monitor": ("System Monitor", "CPU, RAM, disk and every GPU, live in the toolbar", [
        ("DaSiWa_System_Monitor.png", 60, 44, 1160, 0, 0),
        ("DaSiWa_System_Monitor-full.png", 60, 150, 860, 0, 0),
        ("DaSiWa_System_Monitor-ultracompact.png", 950, 150, 270, 0, 0)]),
}

def shot(name, left, top, width, clip_top, clip_h, style=""):
    w, h = Image.open(ASSETS / name).size
    k = width / w
    height = (clip_h or h) * k
    return (f'<div class="shot" style="left:{left}px;top:{top}px;width:{width}px;height:{height:.0f}px;'
            f'background:url(\'{(ASSETS / name).as_uri()}\') 0 {-clip_top * k:.0f}px/{width}px auto;{style}"></div>')


def caption(title, sub):
    return f'<div class="bar"><b>{html.escape(title)}</b><span>{html.escape(sub)}</span></div>'


def director_body():
    """Full-width tile: four slanted strips across the Director's screens."""
    strips = [
        ("DaSiWa-MiniMaxH3-Director.png", 0, 690, 1000, "-10px -270px"),
        ("DaSiWa-MiniMaxH3-Director-PromptForge.png", 590, 560, 800, "70px -10px"),
        ("DaSiWa-MiniMaxH3-Director-RefMod.png", 1050, 520, 1000, "80px -24px"),
        ("DaSiWa-H3-Join-Clips.png", 1470, 560, 960, "90px -20px"),
    ]
    out = []
    for i, (name, left, width, size, pos) in enumerate(strips):
        a = "0" if i == 0 else "110px"
        b = "100%" if i == len(strips) - 1 else "calc(100% - 110px)"
        out.append(f'<div style="position:absolute;top:0;bottom:0;left:{left}px;width:{width}px;background:#a31d25;'
                   f'clip-path:polygon({a} 0,100% 0,{b} 100%,0 100%)">'
                   f'<div style="position:absolute;inset:0 0 0 {0 if i == 0 else 5}px;'
                   f'clip-path:polygon({a} 0,100% 0,{b} 100%,0 100%);'
                   f'background:#120a0c url(\'{(ASSETS / name).as_uri()}\') no-repeat;background-size:{size}px auto;'
                   f'background-position:{pos}"></div></div>')
    return f'<div class="stage">{"".join(out)}</div>' + caption(
        "MiniMaxH3 Director", "References, prompt, continuity and clip assembly for video with sound, in one node")


def hero_body():
    wires = "".join(
        f'<path d="M{x0} {y0}C{x0 + 190} {y0} {x1 - 190} {y1} {x1} {y1}"/>'
        f'<circle cx="{x0}" cy="{y0}" r="6"/><circle cx="{x1}" cy="{y1}" r="6"/>'
        for x0, y0, x1, y1 in [(1010, 70, 1560, 180), (900, 440, 1540, 60), (1180, 470, 1570, 400), (1120, 30, 1580, 300)])
    return f"""
<div style="position:absolute;inset:0;border-radius:36px;overflow:hidden;border:3px solid #7a1a21;
 background:radial-gradient(60% 130% at 16% 60%,#6b0e16 0%,transparent 62%),
 radial-gradient(#ffffff10 1.500px,transparent 1.600px) 0 0/32px 32px,linear-gradient(100deg,#1a0a0d,#0d0708)">
 <svg width="1600" height="500" style="position:absolute;inset:0" fill="none" stroke="#a31d25" stroke-width="3" opacity=".42">{wires}</svg>
 <img src="{(OUT / 'emblem.webp').as_uri()}" style="position:absolute;left:34px;top:10px;width:480px">
 <div style="position:absolute;left:560px;top:92px">
  <div style="font:700 172px/.9 CP,sans-serif;letter-spacing:-3px;background:linear-gradient(#fff 20%,#a9a6a5 60%,#e9e6e4);
   -webkit-background-clip:text;color:transparent;padding-bottom:12px">DaSiWa</div>
  <div style="font:600 72px/1 CP,sans-serif;letter-spacing:7px;color:#c62f38;margin-top:8px">CUSTOM NODES</div>
  <div style="font-size:31px;color:#dcc9c9;margin-top:34px">Video, image, prompt and workflow tools for ComfyUI</div>
 </div>
</div>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chrome", help="Chromium binary")
    parser.add_argument("--fonts", default="/nonexistent", help="folder with ChakraPetch-Bold.ttf and -SemiBold.ttf")
    args = parser.parse_args()
    chrome = args.chrome
    if not chrome:
        found = sorted(Path.home().glob(".cache/ms-playwright/chromium_headless_shell-*/*/*headless*shell"))
        if not found:
            parser.error("no Chromium found, pass --chrome")
        chrome = str(found[-1])

    fonts = Path(args.fonts).resolve().as_uri()
    OUT.mkdir(parents=True, exist_ok=True)

    def render(name, size, body, bar=0, title=0, sub=0):
        w, h = size
        css = CSS % {"fonts": fonts, "w": w, "h": h, "bar": bar, "title": title, "sub": sub}
        with tempfile.TemporaryDirectory() as tmp:
            page, png = Path(tmp) / "p.html", Path(tmp) / "p.png"
            page.write_text(f"<!doctype html><meta charset=utf-8><style>{css}</style><body>{body}", encoding="utf-8")
            subprocess.run([chrome, "--headless", "--no-sandbox", "--disable-gpu", "--hide-scrollbars",
                            "--allow-file-access-from-files", "--default-background-color=00000000",
                            f"--window-size={w},{h}", f"--screenshot={png}", page.as_uri()],
                           check=True, capture_output=True, timeout=90)
            image = Image.open(png).convert("RGBA")
        target = OUT / name
        if target.suffix == ".jpg":
            image.convert("RGB").save(target, quality=88, optimize=True, progressive=True)
        elif target.suffix == ".webp":
            image.save(target, quality=90, method=6)
        else:
            image.save(target, optimize=True)
        print(f"{target.relative_to(ROOT)}  {target.stat().st_size // 1024} KB")

    render("hero.webp", (1600, 500), hero_body())
    render("director.jpg", (1920, 810), director_body(), 180, 60, 32)
    for key, (title, sub, shots) in TILES.items():
        body = '<div class="stage">' + "".join(shot(*s) for s in shots) + "</div>" + caption(title, sub)
        render(f"{key}.jpg", (1280, 852), body, 190, 62, 34)


if __name__ == "__main__":
    main()
