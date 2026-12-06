// Node-pack 0.5.65 inserted Hi-Res Regenerate's temporal_chunking widget instead of appending
// it, so ComfyUI's positional widgets_values restore shifted every later value in workflows
// saved on 0.5.64 or earlier. These tests pin the repair (js/h3_regenerate_widget_compat_state.js)
// against the real per-release widget order — the same history as tests/test_h3_regenerate_widget_abi.py.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { ADDED_IN, NODE_TYPE, deriveSchema, layoutForRelease, planRepair, savedLayouts } from '../../js/h3_regenerate_widget_compat_state.js';

// The node's current schema (0.5.68): widget inputs only, sockets exactly as registered.
const SCHEMA = {
  name: 'DaSiWaH3HiResRegenerate',
  input: {
    required: {
      model: ['MODEL', {}],
      conditioning: ['CONDITIONING', {}],
      latent: ['LATENT', {}],
      lora_name: [['open_h3_regenerate_2k.safetensors'], {}],
      strength: ['FLOAT', { default: 1.0 }],
      upscale_model: [['interpolation', 'minimax_h3_latent_upscaler_3d_conv_v1.safetensors'], {}],
      target: [['1080P', '2K', '4K', 'Original'], { default: '2K' }],
      seed: ['INT', { default: 0, control_after_generate: true }],
    },
    optional: {
      director_guide: ['MINIMAX_H3_DIRECTOR_GUIDE', {}],
      vae: ['VAE', {}],
      start_image: ['IMAGE', {}],
      noise: ['NOISE', {}],
      continuity_context: ['DF_H3_CONTINUITY_CONTEXT', {}],
      spatial_tiling: ['BOOLEAN', { default: true }],
      temporal_chunking: ['BOOLEAN', { default: true }],
      denoise: ['FLOAT', { default: 1.0 }],
      upscale_sharpness: ['INT', { default: 1 }],
      temporal_join: [['crossfade', 'prefix'], { default: 'crossfade' }],
      tile_references: [['full', 'crop_video', 'crop_all'], { default: 'full' }],
      tile_memory_estimate: ['BOOLEAN', { default: true }],
      weight_residency: [['auto', 'keep', 'stream'], { default: 'auto' }],
      max_resident_gb: ['FLOAT', { default: 0.0 }],
      refine_start: ['FLOAT', { default: 0.6 }],
    },
  },
};

const ORDER = ['lora_name', 'strength', 'upscale_model', 'target', 'seed', 'control_after_generate',
  'spatial_tiling', 'temporal_chunking', 'denoise', 'upscale_sharpness', 'temporal_join',
  'tile_references', 'tile_memory_estimate', 'weight_residency', 'max_resident_gb', 'refine_start'];

function schema() { return deriveSchema(SCHEMA); }

// A value a saved workflow carries for each input, all deliberately non-default so a shift is visible.
const VALUES = {
  lora_name: 'open_h3_regenerate_2k.safetensors', strength: 0.8,
  upscale_model: 'minimax_h3_latent_upscaler_3d_conv_v1.safetensors', target: '4K', seed: 472572464685067,
  control_after_generate: 'fixed', spatial_tiling: false, temporal_chunking: false, denoise: 0.6,
  upscale_sharpness: 3, temporal_join: 'prefix', tile_references: 'crop_video',
  tile_memory_estimate: false, weight_residency: 'stream', max_resident_gb: 4.5, refine_start: 0.9,
};

const saved = release => layoutForRelease(schema().layout, release).map(name => VALUES[name]);

// LiteGraph's restore: a fresh node carries its schema defaults, widgets_values[i] then
// overwrites the i-th serializable widget, then onConfigure runs (where the repair applies).
function load(savedValues) {
  const current = schema();
  const widgets = ORDER.map(name => ({ name, value: current.defaults[name], serialize: true }));
  savedValues.forEach((value, i) => { if (widgets[i]) widgets[i].value = value; });
  const plan = planRepair(current, widgets.map(w => w.name), savedValues);
  if (plan) {
    for (const change of plan.changes) widgets[change.index].value = change.value;
    for (const reset of plan.resets) widgets[reset.index].value = reset.value;
  }
  return { widgets, plan, values: Object.fromEntries(widgets.map(w => [w.name, w.value])) };
}

// What each widget must hold after loading a save written by `release`: its saved value, or
// the current default for inputs that did not exist yet.
function expectedFor(release) {
  const savedNames = layoutForRelease(schema().layout, release);
  return Object.fromEntries(ORDER.map(name =>
    [name, savedNames.includes(name) ? VALUES[name] : schema().defaults[name]]));
}

test('layouts match the node pack history the reporter hit', () => {
  const sizes = Object.fromEntries(savedLayouts(schema().layout).map(e => [e.release, e.layout.length]));
  assert.deepEqual(sizes, { '0.5.49': 7, '0.5.55': 9, '0.5.62': 14, '0.5.65': 15, '0.5.68': 16 });
  assert.equal(ADDED_IN.temporal_chunking, '0.5.65'); // inserted, not appended: the break
});

test('a workflow saved on 0.5.64 gets every shifted value back by name', () => {
  const { plan, values } = load(saved('0.5.62'));
  assert.equal(plan.release, '0.5.62');
  assert.deepEqual(plan.changes.map(c => c.name).sort(),
    ['denoise', 'temporal_join', 'tile_memory_estimate', 'tile_references', 'upscale_sharpness',
     'weight_residency', 'max_resident_gb'].sort());
  // The two inputs this save predates must not keep a foreign shifted value (0.5.64 stored its
  // Upscale Refine Strength in the slot temporal_chunking now occupies).
  assert.deepEqual(plan.resets.map(r => r.name), ['temporal_chunking', 'refine_start']);
  assert.deepEqual(values, expectedFor('0.5.62'));
});

test('0.5.49, 0.5.55 and 0.5.65 saves round-trip too', () => {
  for (const release of ['0.5.49', '0.5.55', '0.5.65']) {
    const { values } = load(saved(release));
    assert.deepEqual(values, expectedFor(release), release);
  }
});

test('a workflow saved by the current pack is left exactly as ComfyUI restored it', () => {
  const { plan, values } = load(saved('0.5.68'));
  assert.equal(plan, null);
  assert.deepEqual(values, expectedFor('0.5.68'));
});

test('a shorter array is only re-mapped when one release fits, never guessed', () => {
  const broken = saved('0.5.62');
  broken[0] = true; // a lora widget cannot be a boolean: no release explains this save
  const { plan } = load(broken);
  assert.equal(plan, null);
  // A save from an unknown future layout (longer than the schema) is not touched either.
  assert.equal(planRepair(schema(), ORDER, [...saved('0.5.68'), 1]), null);
  // A node whose widgets were converted to inputs has a different layout: skip, don't guess.
  const widgets = ORDER.filter(name => name !== 'refine_start');
  assert.equal(planRepair(schema(), widgets, saved('0.5.62')), null);
});

// The browser half: the type-level configure() patch ComfyUI registration installs, with the
// positional restore LiteGraph performs inside configure() reproduced in the fake node.
test('the registered extension repairs the node during configure without replacing its hook', () => {
  const source = readFileSync(new URL('../../js/h3_regenerate_widget_compat.js', import.meta.url), 'utf8')
    .replace(/^import \{ app \} from "\.\.\/\.\.\/scripts\/app\.js";\n/m, '')
    .replace(/^import \{[^}]*\} from "\.\/h3_regenerate_widget_compat_state\.js";\n/m, '');
  let extension;
  const logs = [];
  vm.runInNewContext(source, {
    app: { registerExtension: (value) => { extension = value; } },
    NODE_TYPE, deriveSchema, planRepair,
    console: { log: (message) => logs.push(message), warn: (message) => logs.push(message) },
  });
  const current = schema();
  class NodeType {
    constructor() {
      this.type = NODE_TYPE; this.comfyClass = NODE_TYPE; this.dirty = 0;
      this.widgets = ORDER.map(name => ({ name, value: current.defaults[name], serialize: true }));
    }
    setDirtyCanvas() { this.dirty++; }
    // Stand-in for LiteGraph.configure: positional restore, then onConfigure.
    configure(info) {
      info.widgets_values.forEach((value, index) => { if (this.widgets[index]) this.widgets[index].value = value; });
      this.seen = info.widgets_values.length;
      return 'configured';
    }
  }
  extension.beforeRegisterNodeDef(NodeType, SCHEMA); // ComfyUI registers the type, the patch shadows configure()
  const loaded = (values) => { const node = new NodeType(); assert.equal(node.configure({ widgets_values: values }), 'configured'); return node; };

  const old = loaded(saved('0.5.62'));
  assert.deepEqual(Object.fromEntries(old.widgets.map(w => [w.name, w.value])), expectedFor('0.5.62'));
  assert.equal(old.seen, 14);
  assert.equal(old.dirty, 1);
  assert.match(logs.join('\n'), /saved on node pack 0\.5\.62/);

  const fresh = loaded(saved('0.5.68'));
  assert.deepEqual(fresh.widgets.map(w => w.value), ORDER.map(name => VALUES[name]));
  assert.equal(fresh.dirty, 0); // a current save is left exactly as ComfyUI restored it
  assert.equal(logs.filter(l => /saved on node pack/.test(l)).length, 1);
});
