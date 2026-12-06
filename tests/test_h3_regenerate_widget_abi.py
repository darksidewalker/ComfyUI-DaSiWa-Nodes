"""Saved-workflow ABI gate for DaSiWaH3HiResRegenerate.

ComfyUI restores `widgets_values` by position, so the node's widget order is an ABI: new
inputs must be appended. 0.5.65 broke that by inserting `temporal_chunking` after
`spatial_tiling`, which shifted every later value one slot in workflows saved on 0.5.64 or
earlier (reported on 0.5.67/0.5.68: Temporal Join / Tile References / Weight Residency
"invalid value", Upscale Sharpness "crossfade can't be converted to INT").

These tests pin the real per-release widget order (taken from git) and check that
js/h3_regenerate_widget_compat.js can rebuild each of those layouts from its ADDED_IN table
plus the live schema. Adding or moving an input without recording it here fails the test.
"""
import importlib.util
import inspect
import re
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / 'ComfyUI'))
import comfy.cli_args
comfy.cli_args.args.cpu = True
import folder_paths

PACKAGE = '_dasiwa_h3_widget_abi'
package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT / 'nodes')]
sys.modules[PACKAGE] = package
spec = importlib.util.spec_from_file_location(PACKAGE + '.regenerate', ROOT / 'nodes/nodes_minimax_h3_regenerate.py')
regenerate_module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = regenerate_module
spec.loader.exec_module(regenerate_module)
upscale = __import__(PACKAGE + '.h3_latent_upscale', fromlist=['*'])

# Widget inputs only (socket inputs like model/conditioning/vae and the frontend's
# control_after_generate combo are excluded). Recorded from the node at each release.
HISTORY = {
    '0.5.49': ['lora_name', 'strength', 'upscale_model', 'target', 'seed', 'spatial_tiling'],
    '0.5.55': ['lora_name', 'strength', 'upscale_model', 'target', 'seed', 'spatial_tiling',
               'denoise', 'upscale_sharpness'],
    '0.5.62': ['lora_name', 'strength', 'upscale_model', 'target', 'seed', 'spatial_tiling',
               'denoise', 'upscale_sharpness', 'temporal_join', 'tile_references',
               'tile_memory_estimate', 'weight_residency', 'max_resident_gb'],
    # 0.5.65: temporal_chunking was INSERTED here instead of appended — the break. Kept as it
    # is, because workflows saved on 0.5.65-0.5.68 line up with it. Do not reorder it again.
    '0.5.65': ['lora_name', 'strength', 'upscale_model', 'target', 'seed', 'spatial_tiling',
               'temporal_chunking', 'denoise', 'upscale_sharpness', 'temporal_join',
               'tile_references', 'tile_memory_estimate', 'weight_residency', 'max_resident_gb'],
    # 0.5.68: appended, as every future input must be.
    '0.5.68': ['lora_name', 'strength', 'upscale_model', 'target', 'seed', 'spatial_tiling',
               'temporal_chunking', 'denoise', 'upscale_sharpness', 'temporal_join',
               'tile_references', 'tile_memory_estimate', 'weight_residency', 'max_resident_gb',
               'refine_start'],
}
CURRENT = '0.5.68'
SOCKET_TYPES = {'MODEL', 'CONDITIONING', 'LATENT', 'VAE', 'IMAGE', 'NOISE',
                'MINIMAX_H3_DIRECTOR_GUIDE', 'DF_H3_CONTINUITY_CONTEXT', 'AUDIO', 'MASK'}


def widget_order(monkeypatch):
    monkeypatch.setattr(folder_paths, 'get_filename_list', lambda kind: ['regen.safetensors'])
    monkeypatch.setattr(upscale, 'upscale_model_names',
                        lambda: ['minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors'])
    schema = regenerate_module.DaSiWaH3HiResRegenerate.INPUT_TYPES()
    order = []
    for group in ('required', 'optional'):
        for name, spec in schema[group].items():
            kind = spec[0] if isinstance(spec, (list, tuple)) else spec
            if isinstance(kind, str) and kind in SOCKET_TYPES:
                continue
            order.append(name)
    return order


def added_in_table():
    source = (ROOT / 'js/h3_regenerate_widget_compat_state.js').read_text()
    block = re.search(r'const ADDED_IN = \{(.*?)\n\};', source, re.S).group(1)
    return dict(re.findall(r'([a-z_]+):\s*"([0-9.]+)"', block))


def version_key(value):
    return tuple(int(part) for part in value.split('.'))


def test_history_only_adds_and_never_reorders_except_the_known_0_5_65_insertion():
    previous = None
    for release in sorted(HISTORY, key=version_key):
        order = HISTORY[release]
        if previous is not None:
            assert [name for name in order if name in previous] == previous, release
            added = [name for name in order if name not in previous]
            assert added, release
            if order[:len(previous)] != previous:  # an insertion, not an append
                assert added == ['temporal_chunking'] and release == '0.5.65', release
        previous = order


def test_live_schema_matches_the_newest_pinned_layout(monkeypatch):
    assert widget_order(monkeypatch) == HISTORY[CURRENT]


def test_function_signature_covers_exactly_the_saved_inputs(monkeypatch):
    params = [p for p in inspect.signature(regenerate_module.DaSiWaH3HiResRegenerate.regenerate).parameters
              if p in HISTORY[CURRENT]]
    # The signature is called by keyword, so its own order is free; only INPUT_TYPES order is
    # the saved-graph ABI. What must hold: no input is missing and none was renamed away.
    assert sorted(params) == sorted(HISTORY[CURRENT])


def test_compat_table_rebuilds_every_saved_layout_from_the_live_schema(monkeypatch):
    order = widget_order(monkeypatch)
    added = added_in_table()
    assert set(added) <= set(order), f'ADDED_IN names a removed input: {sorted(set(added) - set(order))}'
    for release, expected in HISTORY.items():
        rebuilt = [name for name in order
                   if name not in added or version_key(added[name]) <= version_key(release)]
        assert rebuilt == expected, f'{release}: ADDED_IN rebuilds {rebuilt}'
    # The layout lengths the reader distinguishes must be unique, or the repair is a guess.
    lengths = [len(HISTORY[r]) + 1 for r in HISTORY]  # +1: the seed's control_after_generate
    assert len(set(lengths)) == len(lengths)


def test_invalid_low_vram_values_explain_the_shift():
    model = types.SimpleNamespace(model=object())
    with pytest.raises(ValueError, match='temporal_join'):
        regenerate_module.DaSiWaH3HiResRegenerate().regenerate(
            model, [], {'samples': object()}, 'x', temporal_join='full')


def test_shift_error_names_the_rescue(monkeypatch):
    source = (ROOT / 'nodes/nodes_minimax_h3_regenerate.py').read_text()
    assert '0.5.65' in source and 'widget' in source.lower()


def test_the_real_schema_repairs_a_shifted_saved_array(monkeypatch, tmp_path):
    """The JS reader runs against the node's actual INPUT_TYPES, not a fixture copy."""
    import json
    import shutil
    import subprocess

    node = shutil.which('node')
    if not node:
        pytest.skip('node is not installed')
    monkeypatch.setattr(folder_paths, 'get_filename_list', lambda kind: ['a.safetensors', 'b.safetensors'])
    monkeypatch.setattr(upscale, 'upscale_model_names',
                        lambda: ['minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors'])
    schema = regenerate_module.DaSiWaH3HiResRegenerate.INPUT_TYPES()
    spec = {'name': 'DaSiWaH3HiResRegenerate',
            'input': {group: {name: (list(spec_) if isinstance(spec_, (list, tuple)) else spec_)
                              for name, spec_ in inputs.items()}
                      for group, inputs in schema.items()}}
    spec_path = tmp_path / 'schema.json'
    spec_path.write_text(json.dumps(spec))
    script = tmp_path / 'repair.mjs'
    script.write_text(f'''
import {{ deriveSchema, layoutForRelease, planRepair }} from '{(ROOT / "js/h3_regenerate_widget_compat_state.js").as_uri()}';
import {{ readFileSync }} from 'node:fs';
const schema = deriveSchema(JSON.parse(readFileSync(process.argv[2], 'utf8')));
const sizes = {{}};
for (const release of ['0.5.49', '0.5.55', '0.5.62', '0.5.65', '0.5.68'])
    sizes[release] = layoutForRelease(schema.layout, release).length;
console.log(JSON.stringify({{ sizes, layout: schema.layout }}));
// The reported case: the node as saved on 0.5.64, restored positionally by ComfyUI into the
// 0.5.68 widget list (Upscale Sharpness received "crossfade", Tile References true, …).
const saved = ['open_h3_regenerate_2k.safetensors', 1, 'minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors',
               '2K', 472572464685067, 'randomize', true, 0.6, 1, 'crossfade', 'full', true, 'auto', 0.0];
const plan = planRepair(schema, schema.layout, saved);
const values = {{}};
schema.layout.forEach((name, index) => {{ values[name] = saved[index]; }});
for (const change of plan.changes) values[change.name] = change.value;
for (const reset of plan.resets) values[reset.name] = reset.value;
console.log(JSON.stringify({{ release: plan.release, values }}));
''')
    out = subprocess.run([node, str(script), str(spec_path)], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    sizes, repaired = (json.loads(line) for line in out.stdout.strip().splitlines())
    assert [name for name in sizes['layout'] if name != 'control_after_generate'] == HISTORY['0.5.68']
    assert sizes['sizes'] == {'0.5.49': 7, '0.5.55': 9, '0.5.62': 14, '0.5.65': 15, '0.5.68': 16}
    assert repaired['release'] == '0.5.62'
    assert repaired['values']['upscale_sharpness'] == 1            # was "crossfade"
    assert repaired['values']['temporal_join'] == 'crossfade'      # was "full"
    assert repaired['values']['tile_references'] == 'full'         # was true
    assert repaired['values']['weight_residency'] == 'auto'        # was 0.0
    assert repaired['values']['tile_memory_estimate'] is True
    assert repaired['values']['denoise'] == 0.6
    assert repaired['values']['temporal_chunking'] is True         # defaulted, not the shifted 0.6
