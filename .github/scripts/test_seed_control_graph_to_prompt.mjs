// The Seed Control queue pre-pass wraps the frontend's graphToPrompt (js/dasiwa_seed_control.js).
// It must roll seeds, keep `this` bound to the app for the original serializer, run once per
// prompt build, and never recurse through its own wrapper.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

function harness() {
  const source = readFileSync(new URL('../../js/dasiwa_seed_control.js', import.meta.url), 'utf8')
    .replace(/^import \{ app \} from "\.\.\/\.\.\/scripts\/app\.js";\n/m, '');
  const rolled = [];
  const extension = { name: '' };
  const app = {
    graph: { _nodes: [
      { comfyClass: 'DaSiWa_SeedControl', __dasiwaSeedPrepareSeed: () => rolled.push('local') },
      { comfyClass: 'KSampler' },
      { comfyClass: 'DaSiWa_SeedControl', subgraph: { _nodes: [
        { comfyClass: 'DaSiWa_SeedControl', __dasiwaSeedPrepareSeed: () => rolled.push('nested') }] } },
    ] },
    async graphToPrompt(...args) {
      this.serialized = (this.serialized ?? 0) + 1;
      this.args = args;
      return { output: {}, workflow: {} };
    },
    registerExtension(value) { Object.assign(extension, value); },
  };
  // Each load runs in its own module context (like a real double extension load),
  // while the app object — and its patched flag — is shared.
  const load = () => vm.runInContext(source, vm.createContext(
    { app, console: { log() {}, warn() {}, error() {} }, Promise, Set, Array, Object, JSON }));
  load();
  return { app, rolled, extension, load };
}

test('the wrapper rolls every Seed Control seed before the original serializer runs', async () => {
  const { app, rolled } = harness();
  const before = app.serialized ?? 0;
  const prompt = await app.graphToPrompt({ verbose: true });
  assert.deepEqual(rolled, ['local', 'nested']);          // graph tree, including subgraphs
  assert.equal(app.serialized, before + 1);               // the original ran exactly once
  assert.deepEqual(app.args, [{ verbose: true }]);        // arguments reach the original
  assert.ok(prompt.output && prompt.workflow);
  assert.equal(app.__dasiwaSeedGraphPromptPatched, true);
});

test('the patch is idempotent and keeps the app as `this` for the original', async () => {
  const { app, rolled, load } = harness();
  const original = app.__dasiwaSeedOriginalGraphToPrompt;
  assert.equal(typeof original, 'function');
  await app.graphToPrompt();
  assert.equal(app.serialized, 1, 'no recursion through the wrapper');
  load();  // a second extension load must not wrap the wrapper
  await app.graphToPrompt();
  assert.equal(app.serialized, 2, 'the original still runs exactly once per call');
  assert.equal(app.__dasiwaSeedOriginalGraphToPrompt, original, 'the saved original is unchanged');
  assert.equal(rolled.length, 4, 'two seeds per prompt build, and no double-wrapping');
});
