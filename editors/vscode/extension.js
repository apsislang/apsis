'use strict';

const vscode = require('vscode');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { indexSource, lookup, signatureAt, standard } = require('./language');
const { startClient } = require('./client');

const selector = [{ language: 'apsis', scheme: 'file' }, { language: 'apsis', scheme: 'untitled' }];
const indexes = new WeakMap();
function index(doc) {
  const cached = indexes.get(doc);
  if (cached?.version === doc.version) return cached;
  const value = { ...indexSource(doc.getText()), version: doc.version };
  indexes.set(doc, value);
  return value;
}

async function symbolAt(doc, pos, token) {
  const range = doc.getWordRangeAtPosition(pos, /@?[a-zA-Z_]\w*/);
  if (!range) return;
  const source = index(doc);
  const start = doc.offsetAt(range.start);
  const name = source.code.slice(start, doc.offsetAt(range.end));
  if (!name.trim()) return;
  const module = /std(?:\.|::)$/.test(source.code.slice(Math.max(0, start - 5), start));
  const symbol = lookup(source, module ? 'std.' + name : name);
  if (symbol) return { symbol, range, target: doc };

  // Follow explicit relative imports only. VS Code reuses an already-open
  // document here, so unsaved changes in a sibling module are visible.
  if (!vscode.workspace.isTrusted || doc.uri.scheme !== 'file') return;
  const imports = /^[ \t]*(?:import|use)\s+([a-zA-Z_]\w*(?:(?:\.|::)\w+)*)(?:(?:\.|::)\{([^}]*)\})?/gm;
  for (const [, modulePath, members] of source.code.matchAll(imports)) {
    if (token.isCancellationRequested) return;
    const parts = modulePath.split(/\.|::/);
    if (parts[0] === 'std' || (members && !members.split(',').some(m => m.trim() === name))) continue;
    const uri = vscode.Uri.joinPath(doc.uri, '..', parts.join('/') + '.apsis');
    try {
      const target = await vscode.workspace.openTextDocument(uri);
      const imported = index(target).symbols.find(s => s.name === name);
      if (imported) return { symbol: imported, range, target };
    } catch { /* module may not exist yet */ }
  }
}

function documentation(symbol) {
  const md = new vscode.MarkdownString();
  if (symbol.module) md.appendCodeblock('import ' + symbol.module, 'apsis');
  // Only render Markdown from the bundled catalog. Workspace comments are plain text.
  if (symbol.doc) {
    if (symbol.module) md.appendMarkdown(symbol.doc);
    else md.appendText(symbol.doc);
  }
  return md;
}

function registerLanguage(context) {
  const languages = vscode.languages;
  context.subscriptions.push(
    languages.registerHoverProvider(selector, {
      async provideHover(doc, pos, token) {
        const found = await symbolAt(doc, pos, token);
        if (!found) return;
        const { symbol, range } = found;
        const signature = new vscode.MarkdownString().appendCodeblock(symbol.header || symbol.sig, 'apsis');
        const contents = [signature];
        if (symbol.doc || symbol.module) contents.push(documentation(symbol));
        return new vscode.Hover(contents, range);
      },
    }),
    languages.registerSignatureHelpProvider(selector, {
      provideSignatureHelp(doc, pos) {
        const info = signatureAt(index(doc), doc.offsetAt(pos));
        if (!info) return;
        const sig = new vscode.SignatureInformation(info.symbol.sig, documentation(info.symbol));
        sig.parameters = info.labels.map(label => new vscode.ParameterInformation(label));
        return { signatures: [sig], activeSignature: 0, activeParameter: info.active };
      },
    }, '(', ','),
    languages.registerDefinitionProvider(selector, {
      async provideDefinition(doc, pos, token) {
        const found = await symbolAt(doc, pos, token);
        if (found?.symbol.offset === undefined) return;
        return new vscode.Location(found.target.uri, found.target.positionAt(found.symbol.offset));
      },
    }),
    languages.registerDocumentSymbolProvider(selector, {
      provideDocumentSymbols(doc) {
        return index(doc).symbols.map(s => {
          const range = new vscode.Range(doc.positionAt(s.offset), doc.positionAt(s.offset + s.name.length));
          return new vscode.DocumentSymbol(s.name, s.sig, vscode.SymbolKind[s.kind], range, range);
        });
      },
    }),
    languages.registerCompletionItemProvider(selector, {
      provideCompletionItems(doc, pos) {
        const prefix = doc.lineAt(pos.line).text.slice(0, pos.character);
        const modulesOnly = /\bstd(?:\.|::)\w*$/.test(prefix);
        const annotation = /@\w*$/.exec(prefix);
        const symbols = new Map(standard);
        for (const s of index(doc).symbols) symbols.set(s.name, s);
        const items = [];
        for (const s of symbols.values()) {
          if (modulesOnly && s.kind !== 'Module') continue;
          if (annotation && !s.name.startsWith('@')) continue;
          const label = modulesOnly ? s.name.slice(4) : s.name;
          const item = new vscode.CompletionItem(label, vscode.CompletionItemKind[s.kind]);
          if (annotation) item.range = new vscode.Range(pos.line, annotation.index, pos.line, pos.character);
          item.detail = s.sig;
          item.documentation = documentation(s);
          if (s.module) item.sortText = 'z' + label;
          items.push(item);
        }
        return items;
      },
    }, '.', '@', ':')
  );
}

function serverPath() {
  const value = vscode.workspace.getConfiguration('apsis').get('server.path', 'apsis').trim();
  if (value.startsWith('~/')) return path.join(os.homedir(), value.slice(2));
  if (value !== 'apsis') return value;
  const name = process.platform === 'win32' ? 'apsis.exe' : 'apsis';
  const dirs = [...(process.env.PATH || '').split(path.delimiter), path.join(os.homedir(), '.local', 'bin'),
    path.join(os.homedir(), '.cargo', 'bin'), '/opt/homebrew/bin', '/usr/local/bin'];
  for (const dir of dirs.filter(dir => path.isAbsolute(dir))) {
    const file = path.join(dir, name);
    try { fs.accessSync(file, fs.constants.X_OK); return file; } catch { /* try next location */ }
  }
  return name;
}

function activate(context) {
  registerLanguage(context);
  const { languages, workspace, window, commands } = vscode;
  const output = window.createOutputChannel('Apsis');
  const diagnostics = languages.createDiagnosticCollection('apsis');
  const status = languages.createLanguageStatusItem('apsis.server', selector);
  status.name = 'Apsis Language Server';
  status.command = { title: 'Restart Apsis Language Server', command: 'apsis.restartServer' };
  let client;
  const open = new Set();
  const uri = doc => doc.uri.toString();
  const matches = doc => languages.match(selector, doc) > 0;
  function sync(doc) {
    if (!client || !matches(doc)) return;
    const textDocument = { uri: uri(doc), version: doc.version };
    if (!open.has(textDocument.uri)) {
      open.add(textDocument.uri);
      client.notify('textDocument/didOpen', {
        textDocument: { ...textDocument, languageId: 'apsis', text: doc.getText() },
      });
    } else {
      client.notify('textDocument/didChange', { textDocument, contentChanges: [{ text: doc.getText() }] });
    }
  }
  function publish({ uri: key, diagnostics: items }) {
    if (!open.has(key)) return;
    const target = vscode.Uri.parse(key);
    diagnostics.set(target, items.map(d => {
      const { start, end } = d.range;
      const range = new vscode.Range(start.line, start.character, end.line, end.character);
      const item = new vscode.Diagnostic(range, d.message, (d.severity || 1) - 1);
      item.source = 'apsis';
      item.code = d.code;
      return item;
    }));
  }
  let starting;
  function stop() {
    starting?.dispose();
    starting = client = undefined;
    open.clear();
    diagnostics.clear();
  }
  async function restart() {
    stop();
    status.severity = vscode.LanguageStatusSeverity.Information;
    status.text = 'Apsis · editor features only';
    status.detail = 'Trust this workspace to run the compiler.';
    if (!workspace.isTrusted) return;
    const executable = serverPath();
    status.text = 'Apsis · starting';
    status.detail = executable;
    function failed(reason) {
      stop();
      status.text = 'Apsis · editor features only';
      status.severity = vscode.LanguageStatusSeverity.Warning;
      status.detail = 'Check apsis.server.path. Hover and completions are still available.';
      output.appendLine(executable + ': ' + reason);
      window.showWarningMessage('Apsis could not start or lost its language server. Check apsis.server.path in Settings.',
        'Settings', 'Show Output').then(choice => {
        if (choice === 'Settings') commands.executeCommand('workbench.action.openSettings', 'apsis.server.path');
        if (choice === 'Show Output') output.show();
      });
    }
    try {
      const server = startClient(executable, publish, message => output.appendLine(message), failed);
      starting = server;
      if (!await server.ready || starting !== server) return;
      client = server;
      status.text = 'Apsis · language server running';
      workspace.textDocuments.forEach(sync);
    } catch (error) { failed(error.message); }
  }

  async function request(doc, method, params, token) {
    const version = doc.version;
    const server = client;
    if (!server || !open.has(uri(doc))) return [];
    const result = await server.request('textDocument/' + method, { textDocument: { uri: uri(doc) }, ...params }, token);
    if (token.isCancellationRequested || doc.version !== version || client !== server) return [];
    return result || [];
  }
  context.subscriptions.push(
    { dispose: stop }, output, diagnostics, status,
    commands.registerCommand('apsis.restartServer', restart),
    commands.registerCommand('apsis.showOutput', () => output.show()),
    workspace.onDidGrantWorkspaceTrust(restart),
    workspace.onDidChangeConfiguration(e => { if (e.affectsConfiguration('apsis.server.path')) restart(); }),
    workspace.onDidOpenTextDocument(sync),
    workspace.onDidChangeTextDocument(e => { if (e.contentChanges.length) sync(e.document); }),
    workspace.onDidCloseTextDocument(doc => {
      if (!open.delete(uri(doc))) return;
      diagnostics.delete(doc.uri);
      client?.notify('textDocument/didClose', { textDocument: { uri: uri(doc) } });
    }),
    languages.registerDocumentFormattingEditProvider(selector, {
      async provideDocumentFormattingEdits(doc, options, token) {
        const edits = await request(doc, 'formatting', { options }, token);
        // apsis lsp formats the entire in-memory buffer, including unsaved edits.
        if (!edits.length || edits[0].newText === doc.getText()) return [];
        return [vscode.TextEdit.replace(new vscode.Range(doc.positionAt(0), doc.positionAt(doc.getText().length)), edits[0].newText)];
      },
    }),
    languages.registerInlayHintsProvider(selector, {
      async provideInlayHints(doc, range, token) {
        const hints = await request(doc, 'inlayHint', { range }, token);
        return hints.map(h => new vscode.InlayHint(new vscode.Position(h.position.line, h.position.character),
          h.label, vscode.InlayHintKind.Type)).filter(h => range.contains(h.position));
      },
    })
  );
  return restart();
}

module.exports = { activate };
