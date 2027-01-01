"""Mimics: one movement, copied from a video, without the person's look.

A Mimic is a MiniMax H3 RefMod (`models/refmods/<name>_mimic_<type>_refmod.safetensors`, concept *motion*) that also holds the small
clip of grey figures it was made from and the instruction for it. Every RefMod reader loads the H3 part by tensor name;
the clip belongs to no model, so another video model can use it (`DaSiWa Load Mimic`). Nothing is trained.
"""
import json
import os
import re
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

from .helper_refmod_format import _safetensors_path, find_mod_path, iter_refmod_files, refmods_roots

FPS = 24
MAX_FRAMES = 362                       # H3 references: at most 15 s on the 17k + 5 frame grid
CLIP_EDGE = 640                        # the stored clip and the size "Full" encodes
SIZES = {"Full": 640, "Light": 448}    # measured: Light needs half the tokens and follows a little less closely
CLIP_TENSOR = "mimic_clip"
STYLES = ("clay", "body", "all", "custom")    # shaded people, 3D bodies, everything but the background, or your own render
BACKGROUND = 0.894                     # E4: brighter than every figure
# Darkest value and range of each person's grey: middle, dark, then between; clearly apart also in shadow.
SHADES = ((0.22, 0.42), (0.05, 0.27), (0.14, 0.34), (0.36, 0.42), (0.10, 0.22), (0.26, 0.28), (0.02, 0.20), (0.40, 0.30))
# What the first four are called in the instruction. The 3D body render starts dark and gets paler with every person.
GREYS = {"clay": ("light grey", "dark grey", "medium grey", "palest grey"), "body": ("darkest grey", "medium grey", "light grey", "palest grey")}
MAX_MARKS = 4
LIGHT = (0.30, 0.50, 0.81)             # from the upper right, in front (OpenGL normals)


def fit_size(width, height, long_edge):
    """The size near `long_edge` with the clip's shape on H3's 32 px grid; never enlarged."""
    scale = min(1.0, long_edge / max(width, height))
    return tuple(max(64, round(edge * scale / 32) * 32) for edge in (width, height))


def h3_length(count):
    """The longest H3 length (17k + 5) inside `count` frames."""
    if count < 5:
        raise ValueError("A Mimic needs at least 5 frames at 24 fps.")
    count = min(count, MAX_FRAMES)
    return count - (count - 5) % 17


def _resize(frames, width, height):
    """[N, H, W, C] -> the size, a few frames at a time."""
    if frames.shape[1:3] == (height, width):
        return frames
    parts = [F.interpolate(part.movedim(-1, 1).float(), (height, width), mode="area").movedim(1, -1).cpu()
             for part in frames.split(16)]
    return torch.cat(parts)


def _grow(mask, radius):
    """Grows by an octagon (cross and square steps in turn), so that corners stay round."""
    for step in range(radius):
        mask = (F.max_pool2d(mask, 3, 1, 1) if step % 2 else
                torch.maximum(F.max_pool2d(mask, (1, 3), 1, (0, 1)), F.max_pool2d(mask, (3, 1), 1, (1, 0))))
    return mask


def _close(mask, radius):
    """Fills holes and gaps up to twice `radius` pixels wide; the outline stays."""
    return -_grow(-_grow(mask, radius), radius)


def _soften(image, radius):
    if not radius:
        return image
    x = torch.arange(-radius, radius + 1, dtype=image.dtype, device=image.device)
    kernel = torch.exp(-(x / radius) ** 2 / 2)
    kernel = (kernel / kernel.sum()).view(1, 1, 1, -1).repeat(image.shape[1], 1, 1, 1)
    image = F.conv2d(F.pad(image, (radius,) * 4, mode="replicate"), kernel, groups=image.shape[1])
    return F.conv2d(image, kernel.transpose(2, 3), groups=image.shape[1])


def _creases(normal):
    """Hollows negative, ridges positive: eyes, nose, fingers and folds, which tell front from back (OpenGL: x right, y up)."""
    across = F.pad(normal[:, :1, :, 2:] - normal[:, :1, :, :-2], (1, 1))
    down = F.pad(normal[:, 1:2, :-2] - normal[:, 1:2, 2:], (0, 0, 1, 1))
    return across + down


def _nearness(depth, mask):
    """-1 (far) to 1 (near) within what is shown, frame by frame: the scale of a depth map is only valid in its own frame."""
    out = torch.zeros_like(depth)
    for n in range(depth.shape[0]):
        inside = depth[n][mask[n] > 0.5]
        if inside.numel() > 16:
            # Mean and spread flicker less from frame to frame than the nearest and farthest point. The floor keeps the noise
            # of a single flat thing from being stretched to the full range.
            spread, middle = torch.std_mean(inside)
            out[n] = ((depth[n] - middle) / (1.5 * spread).clamp(min=0.05)).clamp(-1, 1)
    return out


def clay_figures(normals, masks, long_edge=CLIP_EDGE, soften=1, detail=0.55, progress=None, depth=None):
    """Grey figures lit by one lamp: only the surface the camera saw, each person in another grey.

    normals: [N, H, W, 3] OpenGL normal map; masks: [N, people, h, w] of 0/1. depth: [N, H, W, C], near = bright: a paler
    grey for what is nearer, which keeps people apart when they share one mask.
    """
    if normals.ndim != 4 or masks.ndim != 4 or normals.shape[0] != masks.shape[0]:
        raise ValueError("The normal map and the tracked people must cover the same frames.")
    if not masks.any():
        raise ValueError("Nobody was found in this part of the video. Choose a part where the people are clearly visible.")
    width, height = fit_size(normals.shape[2], normals.shape[1], long_edge)
    light, out = torch.tensor(LIGHT).view(1, 3, 1, 1), []
    for start in range(0, normals.shape[0], 8):
        normal = F.interpolate(normals[start:start + 8, ..., :3].movedim(-1, 1).float().cpu(), (height, width), mode="area")
        normal = _soften(normal, soften) * 2 - 1
        lit = 0.5 + 0.5 * (normal * light).sum(1, keepdim=True)
        if detail:
            lit = lit + (detail * _creases(normal)).clamp(-0.45, 0.3)
        lit = lit.clamp(0, 1)
        people = F.interpolate(masks[start:start + 8].float().cpu(), (height, width), mode="bilinear", align_corners=False)
        picture = torch.full_like(lit, BACKGROUND)
        # SAM leaves a thin gap where people touch: the first person's surface lies under everybody.
        layers = [(0, _close(people.amax(1, keepdim=True), 6))] if people.shape[1] > 1 else []
        layers += [(n, _close(people[:, n:n + 1], 3)) for n in range(people.shape[1])]
        for n, mask in layers:
            low, span = SHADES[n % len(SHADES)]
            grey = low + span * lit
            if depth is not None:
                near = F.interpolate(depth[start:start + 8, ..., :1].movedim(-1, 1).float().cpu(), (height, width), mode="area")
                grey = (grey + 0.14 * _nearness(near, mask)).clamp(0.05, 0.8)
            picture = picture + (grey - picture) * mask
        out.append(picture.expand(-1, 3, -1, -1).movedim(1, -1).clamp(0, 1))
        if progress:
            progress(min(start + 8, normals.shape[0]))
    return torch.cat(out)


def file_stem(name, style):
    """`<name>_mimic_<type>_refmod`; a name that already ends like that keeps only its own part."""
    name = re.sub(r"\.safetensors$", "", str(name or "").strip(), flags=re.I)
    name = re.sub(r"(_mimic_[a-z]+_refmod|\.mimic)$", "", name, flags=re.I).strip()
    return f"{name or 'motion-' + os.urandom(4).hex()}_mimic_{style}_refmod"


def instruction(name, movement, people=1, who=(), style=""):
    """The text that travels with the file and tells the model what to copy and what not. `who`: names in the order of the greys."""
    movement = " ".join(str(movement or "").split()).rstrip(".")
    title = " ".join(str(name or "").replace("_", " ").replace("-", " ").split())
    what = f"Motion reference, {title}: {movement}." if movement else f"Motion reference, {title}."
    if style == "all":
        return (f"{what} Copy only this movement, its timing, the way every body faces and its body mechanics. Everything grey is a placeholder "
                "for whoever or whatever moves there; nearer things are paler. Take no look, clothing, colour, light or background from it.")
    figures = ("The grey figure is a placeholder: take no look, clothing, colour, light or background from it."
               if people == 1 else
               "The grey figures are placeholders, each shade of grey is one person or object: take no look, clothing, colour, light or background from them.")
    greys = GREYS.get(style, ())
    named = [f"the {greys[n]} figure is {person}" for n, person in enumerate(who) if person and n < len(greys)] if people > 1 else []
    if people == 1 and who and who[0]:
        figures = figures.replace("The grey figure is a placeholder", f"The grey figure is a placeholder for {who[0]}")
    if named:
        named[0] = named[0][0].upper() + named[0][1:]
        figures += f" {', '.join(named)}."
    return f"{what} Copy only this movement, its timing, the way every body faces and its body mechanics. {figures}"


def write_clip(frames, path):
    from .helper_pyav_video import available_encoders, encode_attempt
    encoder = next((e for e in ("libx264", "h264_nvenc", "libopenh264", "mpeg4") if e in available_encoders()), None)
    if not encoder:
        raise ValueError("This Python has no H.264 encoder (PyAV); the Mimic clip cannot be stored.")
    def pictures():
        return ((frame * 255).round().clamp(0, 255).to(torch.uint8).numpy() for frame in frames)
    encode_attempt(str(path), "MP4", encoder, frames.shape[2], frames.shape[1], FPS, 8, 12, pictures)


def read_clip(data):
    import av
    import io
    import numpy as np
    with av.open(io.BytesIO(data)) as container:
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    if not frames:
        raise ValueError("The Mimic holds an empty clip.")
    return torch.from_numpy(np.stack(frames)).float() / 255.0


def save_mimic(figures, vae, name, movement, size, people=1, style="custom", who=()):
    from .nodes_minimax_h3_director_guide import _h3_vae_kind
    from .refmod_export import dasiwa_capture, dasiwa_interrupted, dasiwa_save_bundle, dasiwa_validate_name
    if size not in SIZES:
        raise ValueError("Mimic size must be Full or Light.")
    if _h3_vae_kind(vae) != "video":
        raise ValueError("Connect the MiniMax H3 video VAE to create a Mimic.")
    if style not in STYLES:
        raise ValueError("Mimic type must be clay, body, all or custom.")
    who = [" ".join(str(person or "").split())[:40] for person in who][:people]
    stem = file_stem(name, style)
    name = stem[:-len(f"_mimic_{style}_refmod")]
    dasiwa_validate_name(name)
    if any(os.path.exists(os.path.join(root, f"{stem}.safetensors")) for root in refmods_roots()):
        raise ValueError(f"A Mimic named {name} ({style}) already exists. Choose another name.")
    figures = figures[:h3_length(int(figures.shape[0])), ..., :3]
    clip = _resize(figures, *fit_size(figures.shape[2], figures.shape[1], CLIP_EDGE))
    text = instruction(name, movement, people, who, style)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "clip.mp4"
        write_clip(clip, path)
        stored = torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.uint8)
    dasiwa_interrupted()
    encoded = _resize(clip, *fit_size(clip.shape[2], clip.shape[1], SIZES[size]))
    blocks = dasiwa_capture({"vae": vae, "length": int(encoded.shape[0]), "ref_videos": {"ref_video_1": encoded}})
    # Half precision halves the file; measured, the movement is followed just as closely.
    latent = blocks[0]["latent"].detach().cpu().contiguous().half()
    member = {"kind": "video", "description": text, "source_frame_rate": FPS, "source_frame_count": len(encoded),
              "encoded_frame_count": len(encoded)}
    facts = {"format": "mimic", "version": 1, "name": name, "movement": " ".join(str(movement or "").split()), "instruction": text,
             "people": people, "who": who, "style": style, "size": size, "fps": FPS, "frames": len(clip), "seconds": round(len(clip) / FPS, 3),
             "clip": {"tensor": CLIP_TENSOR, "type": "video/mp4", "width": int(clip.shape[2]), "height": int(clip.shape[1])},
             "encoded": [{"model": "minimax-h3", "tensor": "ref_0", "width": int(encoded.shape[2]), "height": int(encoded.shape[1])}]}
    saved = dasiwa_save_bundle([(latent, member)], [], stem, text, "motion",
                               extra_tensors={CLIP_TENSOR: stored}, extra_metadata={"mimic": json.dumps(facts, ensure_ascii=False)})
    return saved, facts


def read_mimic_facts(path):
    """The `mimic` header of a file, or None when it is no Mimic."""
    from safetensors import safe_open
    try:
        with safe_open(str(path), framework="pt") as handle:
            facts = json.loads((handle.metadata() or {}).get("mimic", "null"))
    except Exception:
        return None
    return facts if isinstance(facts, dict) and facts.get("format") == "mimic" else None


def list_mimics():
    names = []
    for root in refmods_roots():
        if os.path.isdir(root):
            for path in iter_refmod_files(root):
                if path.casefold().endswith(".safetensors") and read_mimic_facts(path):
                    names.append(os.path.splitext(os.path.relpath(path, root))[0].replace(os.sep, "/"))
    return sorted(set(names))


def load_mimic(name):
    from safetensors import safe_open
    path = _safetensors_path(find_mod_path(name))
    facts = read_mimic_facts(path)
    if not facts:
        raise ValueError(f"{name} is not a Mimic.")
    with safe_open(path, framework="pt") as handle:
        try:
            data = handle.get_tensor(facts["clip"]["tensor"]).numpy().tobytes()
        except Exception as error:
            raise ValueError(f"The Mimic {name} has no clip.") from error
    return read_clip(data), facts


# Preview colours of the marks (also in the DEAS wizard).
MARK_COLOURS = ((0.16, 0.65, 1.0), (1.0, 0.55, 0.1), (0.35, 0.85, 0.35), (0.95, 0.35, 0.8))
MAX_POINTS = 16


def read_marks(text, kinds=("person", "object"), least=1):
    """`[{"kind": "person" | "object", "points": [[x, y, 1 or 0], ...]}, ...]`: dots in fractions of the picture, 1 = belongs to it."""
    try:
        marks = [(mark.get("kind", "person"), [(float(x), float(y), bool(on)) for x, y, on in mark["points"]]) for mark in json.loads(text)]
    except (AttributeError, TypeError, KeyError, ValueError) as error:
        raise ValueError("Mimic marks must be a list of people or objects with dots.") from error
    if not least <= len(marks) <= MAX_MARKS:
        raise ValueError(f"Mark {least} to {MAX_MARKS} people or objects.")
    for kind, points in marks:
        if kind not in kinds or len(points) > MAX_POINTS or not any(on for _, _, on in points):
            raise ValueError("Every Mimic mark needs at least one dot on the person or object.")
        if any(not (0 <= x <= 1 and 0 <= y <= 1) for x, y, _ in points):
            raise ValueError("A Mimic dot lies outside the picture.")
    return marks


def _at(mask, x, y):
    height, width = mask.shape
    return bool(mask[min(height - 1, int(y * height)), min(width - 1, int(x * width))] > 0.5)


def pick_person(people, points):
    """The found person all dots lie on and no "not this" dot does; the smallest one when several fit."""
    fits = [p for p in people if all(_at(p, x, y) == on for x, y, on in points)]
    return min(fits, key=lambda p: float(p.sum())) if fits else None


def split_overlaps(masks):
    """Every pixel belongs to one mark only; a ball in front of a person stays the ball."""
    order, taken, out = sorted(range(len(masks)), key=lambda n: float(masks[n].sum())), None, list(masks)
    for n in order:
        mask = (masks[n] > 0.5).float()
        out[n] = mask if taken is None else mask * (1 - taken)
        taken = mask if taken is None else (taken + mask).clamp(0, 1)
    return torch.stack(out)


def mark_preview(image, masks):
    """The first frame with every mark in its colour and a clear outline."""
    out = image[0, ..., :3].float().cpu().clone()
    for n, mask in enumerate(masks.cpu()):
        colour = torch.tensor(MARK_COLOURS[n % len(MARK_COLOURS)])
        rim = (_grow(mask[None, None], 2)[0, 0] - mask).clamp(0, 1)[..., None]
        area = mask[..., None] * 0.5
        out = out * (1 - area) + colour * area
        out = out * (1 - rim) + colour * rim
    return out[None].clamp(0, 1)


def find_marks(sam_model, first, marks, person=None):
    """One mask per mark on the first frame. A dot on a found person takes the whole person, unless the mark is an object."""
    from comfy_extras.nodes_sam3 import SAM3_Detect
    height, width = first.shape[1:3]
    people = []
    if person is not None and any(kind != "object" for kind, _ in marks):
        people = [p.float().cpu() for p in SAM3_Detect.execute(sam_model, first, conditioning=person, threshold=0.4, individual_masks=True).args[0]]
    found = []
    for n, (kind, points) in enumerate(marks):
        mask = pick_person(people, points) if kind != "object" else None
        if mask is None:
            # The dots of the others say what does not belong to this one.
            others = [(x, y) for m, (_, dots) in enumerate(marks) if m != n for x, y, on in dots if on]
            coords = lambda dots: json.dumps([{"x": x * width, "y": y * height} for x, y in dots])
            mask = SAM3_Detect.execute(sam_model, first, positive_coords=coords([(x, y) for x, y, on in points if on]),
                                       negative_coords=coords([(x, y) for x, y, on in points if not on] + others),
                                       refine_iterations=1, individual_masks=True).args[0][0].float().cpu()
        found.append(mask)
    masks = split_overlaps(found)
    empty = next((n for n, mask in enumerate(masks) if mask.sum() < 16), None)
    if empty is not None:
        raise ValueError(f"Nothing was found at mark {empty + 1}. Place another dot in the middle of the person or object.")
    return masks


class DaSiWaMimicMarks:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "sam_model": ("MODEL", {"tooltip": "SAM 3.1 from Load Checkpoint."}),
            "images": ("IMAGE", {"tooltip": "The video frames; only the first one is looked at."}),
            "marks": ("STRING", {"default": '[{"kind": "person", "points": [[0.3, 0.5, 1]]}, {"kind": "person", "points": [[0.7, 0.5, 1]]}]', "multiline": True,
                                 "tooltip": "One entry per person or object on the first frame. points: [x, y, 1] lies on it, [x, y, 0] does not belong to it; fractions of the picture."}),
        }, "optional": {
            "person": ("CONDITIONING", {"tooltip": "SAM text prompt person:16. With it one dot selects the whole person."}),
        }}

    RETURN_TYPES, RETURN_NAMES, FUNCTION, CATEGORY = ("MASK", "INT", "IMAGE"), ("initial_mask", "people", "preview"), "mark", "DaSiWa/Mimic"
    DESCRIPTION = ("Cuts out what you marked with dots on the first frame. Connect it to initial_mask of SAM3 Video Track, without a text prompt: "
                   "then exactly these people or objects are followed, in this order. preview shows what was understood.")

    def mark(self, sam_model, images, marks, person=None):
        first = images[:1]
        masks = find_marks(sam_model, first, read_marks(marks), person)
        return (masks, len(masks), mark_preview(first, masks))


# Measured on seven clips: main figures lie 92 to 100 % inside what stands out, false finds and bystanders 3 % or less.
PERSON_SCORE, PERSON_SHARE = 0.8, 0.5
FLASH_FRAMES, FLASH_AREA = 4, 0.02         # shorter things are flashes; a big one is cut closely
REACH, PERSON_REACH, CLOSE_REACH = 0.04, 0.10, 0.012    # movement per frame, in fractions of the longer edge


def followed(mask, least, reach, edge=160):
    """[N, H, W] -> where the mask can be followed through `least` frames in a row.

    The frames may all lie before or after a cut, so cuts need not be found.
    """
    count, height, width = mask.shape
    least, scale = min(least, count), edge / max(height, width)
    small = F.interpolate(mask[:, None], (max(1, round(height * scale)), max(1, round(width * scale))), mode="area")
    near = [(small > 0.25).float()]
    for _ in range(least - 1):
        near.append(_grow(near[-1], max(1, round(reach * edge))))
    keep = torch.zeros_like(small)
    for frame in range(count):
        for start in range(max(0, frame - least + 1), min(frame, count - least) + 1):
            seen = near[0][frame]
            for other in range(start, start + least):
                seen = seen * near[abs(other - frame)][other]
            keep[frame] = torch.maximum(keep[frame], seen)
    return F.interpolate(_grow(keep, 2), (height, width), mode="bilinear", align_corners=False)[:, 0]


def complete_people(mask, people):
    """`mask` [N, H, W] completed by tracked people [N, P, h, w] who mostly stand out anyway, and without short flashes."""
    size = mask.shape[1:]
    small = F.interpolate(mask[:, None], people.shape[2:], mode="area")[:, 0] > 0.5
    found = None
    for person in people.float().unbind(1):
        # A passer-by or a false find lies outside what stands out.
        if person.sum() <= 0 or (person * small).sum() / person.sum() < PERSON_SHARE:
            continue
        person = torch.minimum(person, followed(person, 3, PERSON_REACH))
        found = person if found is None else torch.maximum(found, person)
    if found is not None:
        found = F.interpolate(found[:, None], size, mode="bilinear", align_corners=False)[:, 0]
    known = mask if found is None else torch.maximum(mask, found)
    out = torch.minimum(mask, followed(known, FLASH_FRAMES, REACH))
    flash = ((mask > 0.5) & (out <= 0.5)).float().mean((1, 2)) > FLASH_AREA
    if flash.any():
        out[flash] = torch.minimum(mask, followed(known, FLASH_FRAMES, CLOSE_REACH))[flash]
    return out if found is None else torch.maximum(out, found)


class DaSiWaMimicForeground:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "background_model": ("BACKGROUND_REMOVAL", {"tooltip": "BiRefNet from Load Background Removal Model."}),
            "images": ("IMAGE", {"tooltip": "The video frames."}),
            "marks": ("STRING", {"default": "[]", "multiline": True,
                                 "tooltip": 'Corrections on the first frame, [] for none: {"kind": "remove", "points": [[0.8, 0.2, 1]]} leaves a thing out, "keep" adds one. Dots as in Mimic Mark People & Objects.'}),
        }, "optional": {
            "sam_model": ("MODEL", {"tooltip": "SAM 3.1 from Load Checkpoint; only needed with marks or complete_people."}),
            "person": ("CONDITIONING", {"tooltip": "SAM text prompt person:16. With it one dot selects a whole person."}),
            "complete_people": ("BOOLEAN", {"default": False, "tooltip": "Brings back heads, arms and legs that drop out behind something bright or fast, and removes flashes of up to three frames. Needs sam_model and person; about 0.15 s per frame."}),
        }}

    RETURN_TYPES, RETURN_NAMES, FUNCTION, CATEGORY = ("MASK", "IMAGE"), ("mask", "preview"), "cut", "DaSiWa/Mimic"
    DESCRIPTION = ("Keeps everything that stands out and removes only the background: nobody and nothing has to be recognised or counted. "
                   "Connect mask to Mimic Clay Figures. preview shows the first frame.")

    def cut(self, background_model, images, marks, sam_model=None, person=None, complete_people=False):
        import comfy.utils
        marks = read_marks(marks, ("remove", "keep"), 0)
        if marks and sam_model is None:
            raise ValueError("Connect SAM 3.1 to use marks.")
        if complete_people and (sam_model is None or person is None):
            raise ValueError("Connect SAM 3.1 and the text prompt person:16 to complete people.")
        bar = comfy.utils.ProgressBar(images.shape[0])
        parts = []
        # A few frames at a time: the node of ComfyUI holds the whole video at 1024 x 1024 in graphics memory.
        for part in images[..., :3].split(4):
            parts.append(background_model.encode_image(part).float().cpu())
            bar.update(len(part))
        # Faint wisps of the room go, soft edges stay.
        mask = ((torch.cat(parts) - 0.35) / 0.3).clamp(0, 1)
        if complete_people and len(images) > 1:
            mask = self.complete(mask, images, sam_model, person)
        if marks:
            tracked = find_marks(sam_model, images[:1], marks, person)[None]
            if images.shape[0] > 1:
                from comfy_extras.nodes_sam3 import SAM3_VideoTrack
                from comfy.ldm.sam3.tracker import unpack_masks
                packed = SAM3_VideoTrack.execute(images, sam_model, initial_mask=tracked[0], max_objects=len(marks)).args[0].get("packed_masks")
                if packed is not None:
                    tracked = F.interpolate(unpack_masks(packed).float().cpu(), mask.shape[1:], mode="bilinear", align_corners=False)
            for kind in ("keep", "remove"):
                for n in (n for n, (k, _) in enumerate(marks) if k == kind and n < tracked.shape[1]):
                    # The rim of a removed thing must not stay behind as a line.
                    mask = torch.maximum(mask, tracked[:, n]) if kind == "keep" else mask * (1 - _grow(tracked[:, n:n + 1], 3)[:, 0])
        return (mask, mark_preview(images[:1], (mask[:1] > 0.5).float()))

    @staticmethod
    def complete(mask, images, sam_model, person):
        from comfy_extras.nodes_sam3 import SAM3_VideoTrack
        from comfy.ldm.sam3.tracker import unpack_masks
        # A lower score lets false finds take all places before the real person appears.
        packed = SAM3_VideoTrack.execute(images[..., :3], sam_model, conditioning=person, detection_threshold=PERSON_SCORE,
                                         max_objects=8, detect_interval=1).args[0].get("packed_masks")
        people = torch.zeros(len(mask), 0, 1, 1) if packed is None else unpack_masks(packed).float().cpu()
        return complete_people(mask, people)


class DaSiWaMimicClay:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "normals": ("IMAGE", {"tooltip": "Normal map of the video from Render MoGe Geometry, output normal_opengl."}),
            "soften": ("INT", {"default": 1, "min": 0, "max": 16, "tooltip": "Blurs folds and faces, so that less of the look is copied. 0 = as filmed; 6 with detail 0 = a smooth figure."}),
        }, "optional": {
            "track_data": ("SAM3_TRACK_DATA", {"tooltip": "The people from SAM3 Video Track over the same frames: each gets another grey."}),
            "mask": ("MASK", {"tooltip": "Instead of track_data: everything to show in one grey, from Mimic Remove Background."}),
            "depth": ("IMAGE", {"tooltip": "With mask: Render MoGe Geometry, output depth. Nearer things get a paler grey, so people who touch stay apart."}),
            "detail": ("FLOAT", {"default": 0.55, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Emphasises faces, hands and folds, so that the model can tell front from back. 0 = plain light."}),
        }}

    RETURN_TYPES, RETURN_NAMES, FUNCTION, CATEGORY = ("IMAGE", "INT"), ("figures", "people"), "render", "DaSiWa/Mimic"
    DESCRIPTION = ("Turns what was filmed into plain grey clay figures. Only what the camera saw is shaded: contacts stay as filmed and "
                   "nothing hidden is invented. With track_data every person gets another grey.")

    def render(self, normals, soften, detail=0.55, track_data=None, mask=None, depth=None):
        import comfy.utils
        bar = comfy.utils.ProgressBar(normals.shape[0])
        if mask is not None:
            if not (mask > 0.5).any():
                raise ValueError("Nothing stands out from the background in this part of the video. Mark what to keep, or choose another part.")
            return (clay_figures(normals, mask[:, None], soften=soften, detail=detail, progress=bar.update_absolute, depth=depth), 1)
        if track_data is None:
            raise ValueError("Connect track_data (people) or mask (everything).")
        from comfy.ldm.sam3.tracker import unpack_masks
        packed = track_data.get("packed_masks")
        if packed is None:
            raise ValueError("Nobody was found in this part of the video. Choose a part where the people are clearly visible.")
        masks = unpack_masks(packed)
        figures = clay_figures(normals, masks[:, :len(SHADES)], soften=soften, detail=detail, progress=bar.update_absolute)
        return (figures, min(int(masks.shape[1]), len(SHADES)))


class DaSiWaMimicSave:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "figures": ("IMAGE", {"tooltip": "The grey figures at 24 fps: Mimic Clay Figures, Render 3D Body Pose or your own render. 0.2 to 15 seconds."}),
            "vae": ("VAE", {"tooltip": "The MiniMax H3 video VAE."}),
            "name": ("STRING", {"default": "", "tooltip": "Name of the movement; the file becomes models/refmods/<name>_mimic_<type>_refmod.safetensors. Never overwrites."}),
            "movement": ("STRING", {"default": "", "multiline": True, "tooltip": "The movement in one or two sentences. It is stored with the file as the instruction for the model."}),
            "size": (list(SIZES), {"default": "Full", "tooltip": "Full follows best (about 8,100 tokens for 5 s of a 16:9 clip). Light needs half of that and follows a little less closely."}),
            "people": ("INT", {"default": 1, "min": 1, "max": 8, "tooltip": "How many figures the clip shows."}),
        }, "optional": {
            "style": (list(STYLES), {"default": "clay", "tooltip": "How the figures were made. It is part of the file name and decides how the greys are called: clay (Mimic Clay Figures), body (Render 3D Body Pose), all (everything but the background), custom (your own render)."}),
            "who": ("STRING", {"default": "", "multiline": True, "tooltip": "Optional: who or what each figure is, one per line, in the order they were marked. It goes into the instruction."}),
        }}

    RETURN_TYPES, RETURN_NAMES, FUNCTION, CATEGORY, OUTPUT_NODE = ("STRING",), ("mimic_name",), "save", "DaSiWa/Mimic", True
    DESCRIPTION = "Stores a movement as a Mimic: a RefMod for the MiniMaxH3 Director that also holds the clip and its instruction. Nothing is trained."

    def save(self, figures, vae, name, movement, size, people, style="custom", who=""):
        saved, facts = save_mimic(figures, vae, name, movement, size, people, style, str(who or "").split("\n") if str(who or "").strip() else ())
        # The same result shape as Create RefMod, so one reader serves both.
        return {"ui": {"dasiwa_refmod_export": [{"name": saved, "members": 1, "counts": {"image": 0, "video": 1, "audio": 0}, "warnings": [],
                "message": f"Saved {saved}.safetensors ({facts['seconds']} s, {size})", "mimic": facts}]}, "result": (saved,)}


class DaSiWaMimicLoad:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"mimic": (list_mimics(), {"tooltip": "Mimics in models/refmods."})}}

    RETURN_TYPES, RETURN_NAMES = ("IMAGE", "STRING", "FLOAT", "INT"), ("figures", "instruction", "fps", "people")
    FUNCTION, CATEGORY = "load", "DaSiWa/Mimic"
    DESCRIPTION = ("Reads the clip and the instruction out of a Mimic, for video models other than MiniMax H3 or to make another size. "
                   "For MiniMax H3 choose the file as RefMod in the Director instead.")

    @classmethod
    def IS_CHANGED(cls, mimic):
        stat = os.stat(_safetensors_path(find_mod_path(mimic)))
        return f"{stat.st_mtime_ns}:{stat.st_size}"

    def load(self, mimic):
        figures, facts = load_mimic(mimic)
        return (figures, str(facts.get("instruction", "")), float(facts.get("fps", FPS)), int(facts.get("people", 1)))
