'use strict';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { indexSource, lookup, signatureAt, standard } = require('../language');
const { readFrames, startClient } = require('../client');

test('local signatures include documentation, effects, attributes and contracts while editing', () => {
  const src = [
    '// 🚀',
    '/// Boosts the throttle.',
    '/// Limited to 100.',
    '@envelope(max_heap: 0_B)',
    'pub fn boost(',
    '  x: i64,',
    '  grid: Grid[i64, 2, 3],',
    ') -> i64 with !Actuator',
    'requires { x <= 90 }',
    'ensures { result.now <= 100 }',
    '{ return x + 10 }',
    'fn main() { boost(min_i64(5, 6), ',
  ].join('\r\n');
  const index = indexSource(src);
  const fn = lookup(index, 'boost');
  assert.equal(fn.offset, src.indexOf('boost('));
  assert.match(fn.doc, /Limited to 100/);
  assert.match(fn.header, /^@envelope/);
  assert.match(fn.header, /ensures \{ result.now <= 100 \}$/);
  assert.equal(fn.sig, 'pub fn boost(x: i64, grid: Grid[i64, 2, 3]) -> i64 with !Actuator');
  const help = signatureAt(index, src.length);
  assert.deepEqual(help.labels, ['x: i64', 'grid: Grid[i64, 2, 3]']);
  assert.equal(help.active, 1);
});

test('nested comments and quoted text cannot declare fake symbols or change argument index', () => {
  const src = '/* /* nested */\nfn hidden() {}\n*/\n// fn absent() {}\nfn log(s: Str, i: i64) {}\nlog("), 🚀,", ';
  const index = indexSource(src);
  assert.deepEqual(index.symbols.map(s => s.name), ['log']);
  assert.equal(index.code.length, src.length);
  assert.equal(signatureAt(index, src.length).active, 1);
});

test('standard library is available offline and local declarations take precedence', () => {
  const index = indexSource('');
  assert.equal(standard.get('std.math').kind, 'Module');
  assert.equal(lookup(index, 'clamp_f64').module, 'std.math');
  assert.match(lookup(index, 'clamp_f64').doc, /inclusive range/);
  const shadow = indexSource('// Custom clamp\nfn clamp_f64(x: f64) -> f64 { x }');
  assert.equal(lookup(shadow, 'clamp_f64').doc, 'Custom clamp');
  assert.equal(lookup(index, 'unknown_function'), undefined);
});

test('method help skips self and tracks unfinished multiline calls', () => {
  const src = 'impl A {\n    fn at(&self, row: i64, col: i64) -> i64 { 0 }\n}\na.at(\n1, ';
  const info = signatureAt(indexSource(src), src.length);
  assert.deepEqual(info.labels, ['row: i64', 'col: i64']);
  assert.equal(info.active, 1);
});

test('LSP framing respects split UTF-8 characters and adjacent messages', () => {
  const received = [];
  const read = readFrames(msg => received.push(msg));
  const body = JSON.stringify({ value: '🌐' });
  const frame = Buffer.from('Content-Length: ' + Buffer.byteLength(body) + '\r\n\r\n' + body);
  const split = frame.indexOf('🌐') + 1;
  read(frame.subarray(0, split));
  read(Buffer.concat([frame.subarray(split), frame]));
  assert.deepEqual(received, [{ value: '🌐' }, { value: '🌐' }]);
});

test('missing compiler resolves initialization and reports the problem', async () => {
  const errors = [];
  const server = startClient('apsis-missing-test-compiler', assert.fail, assert.fail, e => errors.push(e));
  assert.equal(await server.ready, false);
  assert.equal(errors.length, 1);
  server.dispose();
});

test('real LSP diagnostics, formatting and inlay requests', { skip: !process.env.APSIS_BIN }, async t => {
  const uri = 'untitled:sample.apsis';
  const messages = [];
  const server = startClient(process.env.APSIS_BIN, d => messages.push(d), assert.fail, assert.fail);
  t.after(server.dispose);
  assert.ok(await server.ready);
  const text = 'fn main() -> i64 {\nx := 42\nreturn x\n}';
  server.notify('textDocument/didOpen', { textDocument: { uri, version: 1, text } });
  const params = { textDocument: { uri } };
  const [format, hints] = await Promise.all(['formatting', 'inlayHint'].map(method => server.request('textDocument/' + method, params)));
  assert.match(format[0].newText, /\n    x := 42/);
  assert.equal(hints[0].label, ': i64');
  assert.equal(messages[0].uri, uri);
  assert.deepEqual(messages[0].diagnostics, []);
  server.notify('textDocument/didChange', { textDocument: { uri, version: 2 }, contentChanges: [{ text: 'fn broken(' }] });
  await server.request('textDocument/formatting', params);
  assert.ok(messages[1].diagnostics.length);
});
