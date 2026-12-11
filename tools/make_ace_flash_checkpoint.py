"""Bundle the ACE Music V1 Flash weight folders into one ComfyUI checkpoint.

The reference program ships the model as folders (lm/, dit/, decoder/, drafter/);
ComfyUI and the DEAS dock work with single files. This script reads the released
folders and writes one safetensors whose keys carry the component prefix
(`lm.`, `dit.`, `decoder.`, `drafter.`), with `architecture: ace-music-flash`
metadata so the native family classifier recognises it.

Run: <venv>/bin/python tools/make_ace_flash_checkpoint.py --models <folder> --out <checkpoints dir>
"""

import argparse
import json
from pathlib import Path

from safetensors.torch import save_file

COMPONENTS = {
    "lm": ["model.safetensors", "loop/weights.safetensors"],
    "dit": ["weights.safetensors"],
    "decoder": ["weights.safetensors"],
    "drafter": ["model.safetensors"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--name", default="ace_music_v1_flash.safetensors")
    args = parser.parse_args()

    from safetensors.torch import load_file

    tensors = {}
    for component, files in COMPONENTS.items():
        for relative in files:
            path = args.models / component / relative
            if not path.is_file():
                raise SystemExit(f"missing {path}")
            for key, value in load_file(str(path)).items():
                tensors[f"{component}.{key}"] = value
    missing = [c for c in ("lm", "dit", "decoder") if not any(k.startswith(c + ".") for k in tensors)]
    if missing:
        raise SystemExit(f"checkpoint is missing components: {', '.join(missing)}")
    configs = {}
    for component, names in (("lm", ("config.json",)), ("dit", ("config.json",)), ("decoder", ("config.json",))):
        for name in names:
            path = args.models / component / name
            if path.is_file():
                configs[f"{component}/{name}"] = path.read_text()
    loop = args.models / "lm/loop/config.json"
    if loop.is_file():
        configs["lm/loop/config.json"] = loop.read_text()
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / args.name
    save_file(tensors, str(target), metadata={"architecture": "ace-music-flash", "format": "pt",
                                              "configs": json.dumps(configs)})
    print(json.dumps({"file": str(target), "tensors": len(tensors),
                      "bytes": target.stat().st_size}))


if __name__ == "__main__":
    main()
