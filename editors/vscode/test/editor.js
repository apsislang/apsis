// Run via --extensionTestsPath in an isolated VS Code-compatible extension host.
const assert = require('node:assert/strict');
const vscode = require('vscode');

exports.run = async () => {
  const source = [
    'import std.math',
    '/// Adds a bounded boost.',
    '@total',
    'fn boost(n: i64) -> i64',
    'requires { n <= 90 && n >= 0 }',
    'ensures { result.now <= 100 }',
    '{ return n + 10 }',
    'fn main() -> i64 {',
    'return boost(clamp_i64(5, 0, 90))',
    '}',
  ].join('\n');
  const doc = await vscode.workspace.openTextDocument({ language: 'apsis', content: source });
  const extension = vscode.extensions.getExtension('apsislang.apsis-lang');
  await extension.activate();
  const execute = (cmd, ...args) => vscode.commands.executeCommand('vscode.execute' + cmd + 'Provider', doc.uri, ...args);
  const pos = new vscode.Position(8, 9);
  async function hover(p) {
    const results = await execute('Hover', p);
    return results.flatMap(h => h.contents.map(c => c.value.replaceAll('&nbsp;', ' '))).join('\n');
  }
  assert.match(await hover(pos), /Adds a bounded boost/);
  assert.match(await hover(pos), /ensures/);
  assert.match(await hover(new vscode.Position(8, 16)), /inclusive range/);
  assert.equal((await execute('Definition', pos))[0].range.start.line, 3);
  assert.ok((await execute('DocumentSymbol')).some(s => s.name === 'boost'));
  assert.ok((await execute('CompletionItem', pos)).items.some(s => s.label === 'clamp_i64'));
  const help = await execute('SignatureHelp', new vscode.Position(8, 26), ',');
  assert.equal(help.activeParameter, 1);
  if (process.env.APSIS_BIN) {
    const edits = await execute('FormatDocument', { tabSize: 4, insertSpaces: true });
    let formatted = source;
    for (const edit of edits.sort((a, b) => b.range.start.compareTo(a.range.start))) {
      formatted = formatted.slice(0, doc.offsetAt(edit.range.start)) + edit.newText + formatted.slice(doc.offsetAt(edit.range.end));
    }
    assert.match(formatted, /    return boost/);
    assert.equal(doc.getText(), source);
  }
  const fixture = require('node:path').resolve(__dirname, '../../../selfhost/compiler.apsis');
  const caller = await vscode.workspace.openTextDocument(fixture);
  const callee = await vscode.workspace.openTextDocument(vscode.Uri.joinPath(caller.uri, '..', 'codegen_accel.apsis'));
  const name = [...callee.getText().matchAll(/^fn (\w+)\(/gm)].map(m => m[1]).find(n => caller.getText().includes(n + '('));
  assert.ok(name, 'expected a call to codegen_accel');
  const at = caller.positionAt(caller.getText().indexOf(name + '('));
  const definitions = await vscode.commands.executeCommand('vscode.executeDefinitionProvider', caller.uri, at);
  assert.equal(definitions[0].uri.fsPath, callee.uri.fsPath);
  const cards = await vscode.commands.executeCommand('vscode.executeHoverProvider', caller.uri, at);
  assert.ok(cards.some(card => card.contents.some(c => c.value.includes('fn ' + name + '('))));
  console.log('Apsis extension host checks passed');
  if (process.env.APSIS_TEST_RESULT) require('node:fs').writeFileSync(process.env.APSIS_TEST_RESULT, 'passed');
};
