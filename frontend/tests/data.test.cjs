const { test } = require('node:test');
const assert = require('node:assert/strict');
const D = require('../data.js');
const { makeDemo } = require('../demo.js');

function files(overrides = {}) {
  return { 'config.toml': 'num_clients=3\nrounds=2\nk=1\npolicy="top_k"',
    'selections.jsonl': [0, 1].flatMap(round => [0, 1, 2].map(client => JSON.stringify({ round, client, selected_peer: (client + 1) % 3 }))).join('\n'), ...overrides };
}
test('selection-only runs have no invented learning, communication, or controller results', () => {
  const run = D.parseRun(files());
  const a = D.analyze(run);
  assert.equal(a.complete, true); assert.equal(a.contributions, 6); assert.equal(a.finalAccuracy, null);
  assert.equal(run.summary.runtime_seconds, undefined); assert.equal(a.controller.length, 0);
  assert.ok(a.verdicts.some(v => v.title === 'Learning conclusion unavailable'));
});
test('closest collaborator groups are counted as contributions, not K', () => {
  const input = files({ 'config.toml': 'num_clients=3\nrounds=1\nk=99\npolicy="closest"\nnum_collaborators=2',
    'selections.jsonl': [0, 1, 2].map(client => JSON.stringify({ round: 0, client, selected_peers: [0, 1, 2].filter(i => i !== client), peer_selection_entropy: 1 })).join('\n') });
  const a = D.analyze(D.parseRun(input));
  assert.equal(a.contributions, 6); assert.deepEqual(a.matrix[0], [0, 1, 1]);
});
test('malformed, duplicate, ineligible, and wrong-budget selections fail clearly', () => {
  for (const row of [{ round: 0, client: 0, selected_peer: 0 }, { round: 0, client: 0, selected_peer: 3 },
    { round: 2, client: 0, selected_peer: 1 }, { round: 0, client: 0, selected_peers: [1, 2] }]) {
    assert.throws(() => D.parseRun(files({ 'selections.jsonl': JSON.stringify(row) })));
  }
  assert.throws(() => D.parseRun(files({ 'selections.jsonl': '{' })), /invalid JSON/);
  const row = JSON.stringify({ round: 0, client: 0, selected_peer: 1 });
  assert.throws(() => D.parseRun(files({ 'selections.jsonl': row + '\n' + row })), /duplicate/);
  assert.throws(() => D.parseRun({}), /config.toml/);
});
test('saved flat TOML preserves quoted comments, values, and rejects unsupported structures', () => {
  const c = D.parseConfig('num_clients=3\nrounds=10\nname="a#b" # comment\nvalue=1_000\nflag=true\nrate=5e-2');
  assert.equal(c.name, 'a#b'); assert.equal(c.value, 1000); assert.equal(c.flag, true); assert.equal(c.rate, 0.05);
  for (const tail of ['\n[table]', '\nrounds=20', '\nvalue=nan', '\nvalue=[1,2]']) assert.throws(() => D.parseConfig('num_clients=3\nrounds=10' + tail));
});
test('partial runs and missing final clients produce warnings and no matched learning claim', () => {
  const run = D.parseRun(files({ 'selections.jsonl': JSON.stringify({ round: 0, client: 0, selected_peer: 1 }),
    'evaluations.jsonl': [{ round: -1, client: 0, test_accuracy: 0.1 }, { round: 0, client: 0, test_accuracy: 0.5 }].map(JSON.stringify).join('\n') }));
  const a = D.analyze(run);
  assert.equal(a.complete, false); assert.ok(a.warnings.length >= 2);
  assert.ok(a.verdicts.some(v => v.title === 'Learning conclusion unavailable'));
});
test('means group unsorted client data by round and exclude absent metrics', () => {
  assert.deepEqual(D.series([{ round: 1, client: 0, loss: 2 }, { round: 0, client: 0, loss: 1 },
    { round: 1, client: 1, loss: 4 }, { round: 2, client: 1 }], 'loss'),
    [{ round: 0, value: 1, count: 1 }, { round: 1, value: 3, count: 2 }]);
});
test('demo is explicit, deterministic, client-filterable, and counts states separately from exploration choices', () => {
  const run = makeDemo(), a = D.analyze(run), one = D.analyze(run, 2);
  assert.equal(run.demo, true); assert.deepEqual(run, makeDemo());
  assert.equal(a.triggers, 6); assert.equal(a.states.exploring, 18); assert.equal(a.outside, 9);
  assert.equal(one.contributions, 30); assert.equal(one.triggers, 1); assert.equal(one.selected.length, 30);
  assert.ok(one.selected.every(r => r.client === 2));
  assert.ok(a.verdicts.some(v => v.title === 'Policy advantage remains untested'));
});
test('unavailable pools and short horizons explain why adaptation may never run', () => {
  const run = D.parseRun(files({ 'config.toml': 'num_clients=3\nrounds=2\nk=2\npolicy="adaptive"' }));
  const warnings = D.analyze(run).warnings.join(' ');
  assert.match(warnings, /outside Top-K/); assert.match(warnings, /earliest possible/); assert.match(warnings, /missing or incomplete/);
});
test('invalid transition payloads fail during parsing, before the view is replaced', () => {
  for (const transitions of ['bad', [null], [{ to_state: 'unknown' }]]) {
    assert.throws(() => D.parseRun(files({ 'controller.jsonl': JSON.stringify({ round: 0, client: 0, state_for_selection: 'normal', transitions }) })), /transitions/);
  }
});
test('missing optional branch or transition fields never fabricate zero exploration counts', () => {
  const demo = makeDemo();
  const missingBranches = { ...demo, selections: demo.selections.map(({ selection_branch, ...row }) => row) };
  const a = D.analyze(missingBranches);
  assert.equal(a.outside, null); assert.equal(a.triggers, 6);
  assert.ok(a.warnings.some(w => w.includes('Selection branches')));
  assert.ok(a.verdicts.some(v => v.text.includes('actual outside-pool choice count unavailable')));
  const missingTransitions = { ...demo, controller: demo.controller.map(({ transitions, ...row }) => row) };
  const b = D.analyze(missingTransitions);
  assert.equal(b.triggers, null); assert.equal(b.outside, 9);
  assert.ok(b.warnings.some(w => w.includes('Controller transitions')));
  assert.ok(b.verdicts.some(v => v.title === 'Exploration trigger count unavailable'));
});
