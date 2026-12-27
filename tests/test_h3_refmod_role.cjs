const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { test } = require('node:test');

const source = fs.readFileSync(path.join(__dirname, '..', 'js', 'minimax_h3_forge_state.js'), 'utf8').replace(/^export /gm, '');
const { refModRole, refModDescription } = vm.runInNewContext(source + '\n({ refModRole, refModDescription })');
const plain = value => JSON.parse(JSON.stringify(value));

test('a row without a role behaves as before', () => {
  assert.deepEqual(plain(refModRole({}, 'video')), { role: 'motion', key: '' });
  assert.deepEqual(plain(refModRole({}, 'image')), { role: 'subject', key: '' });
  assert.deepEqual(plain(refModRole({ forge_role: 'nonsense' }, 'video')), { role: 'motion', key: '' });
});

test('an identity video names its subject and changes the reference identity', () => {
  assert.deepEqual(plain(refModRole({ forge_role: 'subject', forge_who: '2' }, 'video')), { role: 'subject', key: ':subject-2', who: [2] });
  assert.deepEqual(plain(refModRole({ forge_role: 'subject', forge_who: '40' }, 'video')), { role: 'subject', key: ':subject' });
});

test('motion is for videos only and audio never takes a role', () => {
  assert.equal(refModRole({ forge_role: 'motion' }, 'image').role, 'subject');
  assert.equal(refModRole({ forge_role: 'motion' }, 'video').role, 'motion');
  assert.equal(refModRole({ forge_role: 'custom' }, 'audio').key, '');
});

test("a single file's edited row text wins; a bundle's members keep their own notes", () => {
  const single = { description: 'file text', members: [{ description: 'file text' }] };
  assert.equal(refModDescription({ description: 'my text' }, single, 0), 'my text');
  assert.equal(refModDescription({}, single, 0), 'file text');
  assert.equal(refModDescription({}, { members: [{ description: 'member' }] }, 0), 'member');
  const bundle = { description: 'overview', members: [{ description: 'first' }, { description: '' }] };
  assert.equal(refModDescription({ description: 'my text' }, bundle, 0), 'first');
  assert.equal(refModDescription({ description: 'my text' }, bundle, 1), '');
});
