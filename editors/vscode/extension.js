'use strict';

const vscode = require('vscode');
const { spawn, execFile } = require('child_process');

let lspProc = null;
let diagCollection = null;
let seq = 1;
let stdoutBuf = Buffer.alloc(0);

function sendLsp(msg) {
  if (!lspProc || !lspProc.stdin || lspProc.stdin.destroyed) return;
  const body = Buffer.from(JSON.stringify(msg), 'utf8');
  const header = Buffer.from(`Content-Length: ${body.length}\r\n\r\n`, 'utf8');
  lspProc.stdin.write(Buffer.concat([header, body]));
}

function handleLspMessage(msg) {
  if (msg.method === 'textDocument/publishDiagnostics' && msg.params && diagCollection) {
    const uri = vscode.Uri.parse(msg.params.uri);
    const diags = (msg.params.diagnostics || []).map((d) => {
      const start = new vscode.Position(d.range.start.line, d.range.start.character);
      const end = new vscode.Position(d.range.end.line, d.range.end.character);
      const sev =
        d.severity === 2
          ? vscode.DiagnosticSeverity.Warning
          : vscode.DiagnosticSeverity.Error;
      const item = new vscode.Diagnostic(new vscode.Range(start, end), d.message, sev);
      if (d.code) item.code = d.code;
      item.source = 'apsis';
      return item;
    });
    diagCollection.set(uri, diags);
  }
}

function onStdout(chunk) {
  stdoutBuf = Buffer.concat([stdoutBuf, chunk]);
  while (true) {
    const sep = stdoutBuf.indexOf('\r\n\r\n');
    if (sep === -1) break;
    const headerStr = stdoutBuf.slice(0, sep).toString('utf8');
    const match = /Content-Length:\s*(\d+)/i.exec(headerStr);
    if (!match) {
      stdoutBuf = stdoutBuf.slice(sep + 4);
      continue;
    }
    const len = parseInt(match[1], 10);
    if (stdoutBuf.length < sep + 4 + len) break;
    const bodyStr = stdoutBuf.slice(sep + 4, sep + 4 + len).toString('utf8');
    stdoutBuf = stdoutBuf.slice(sep + 4 + len);
    try {
      handleLspMessage(JSON.parse(bodyStr));
    } catch (_) {}
  }
}

function startLsp(serverPath) {
  try {
    lspProc = spawn(serverPath, ['lsp'], { stdio: ['pipe', 'pipe', 'pipe'] });
  } catch (_) {
    lspProc = null;
    return;
  }
  lspProc.on('error', () => {
    lspProc = null;
  });
  lspProc.stdout.on('data', onStdout);
  sendLsp({
    jsonrpc: '2.0',
    id: seq++,
    method: 'initialize',
    params: { processId: process.pid, rootUri: null, capabilities: {} },
  });
  sendLsp({ jsonrpc: '2.0', method: 'initialized', params: {} });
}

function activate(context) {
  const cfg = vscode.workspace.getConfiguration('apsis');
  const serverPath = cfg.get('server.path', 'apsis');

  diagCollection = vscode.languages.createDiagnosticCollection('apsis');
  context.subscriptions.push(diagCollection);
  startLsp(serverPath);

  const notifyOpen = (doc) => {
    if (doc.languageId !== 'apsis') return;
    sendLsp({
      jsonrpc: '2.0',
      method: 'textDocument/didOpen',
      params: {
        textDocument: {
          uri: doc.uri.toString(),
          languageId: 'apsis',
          version: doc.version,
          text: doc.getText(),
        },
      },
    });
  };

  vscode.workspace.textDocuments.forEach(notifyOpen);
  context.subscriptions.push(
    vscode.workspace.onDidOpenTextDocument(notifyOpen),
    vscode.workspace.onDidChangeTextDocument((e) => {
      if (e.document.languageId !== 'apsis') return;
      sendLsp({
        jsonrpc: '2.0',
        method: 'textDocument/didChange',
        params: {
          textDocument: { uri: e.document.uri.toString(), version: e.document.version },
          contentChanges: [{ text: e.document.getText() }],
        },
      });
    }),
    vscode.languages.registerDocumentFormattingEditProvider('apsis', {
      provideDocumentFormattingEdits(document) {
        return new Promise((resolve) => {
          if (document.isUntitled) return resolve([]);
          execFile(serverPath, ['fmt', document.uri.fsPath], () => resolve([]));
        });
      },
    })
  );
}

function deactivate() {
  if (lspProc) {
    try {
      sendLsp({ jsonrpc: '2.0', id: seq++, method: 'shutdown', params: null });
      sendLsp({ jsonrpc: '2.0', method: 'exit', params: null });
      lspProc.kill();
    } catch (_) {}
    lspProc = null;
  }
}

module.exports = { activate, deactivate };
