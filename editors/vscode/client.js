'use strict';

const { spawn } = require('node:child_process');

// JSON-RPC frames are byte-counted. A read can split a UTF-8 character or
// contain several replies interleaved with diagnostics.
function readFrames(onMessage) {
  let buffer = Buffer.alloc(0);
  return chunk => {
    buffer = Buffer.concat([buffer, chunk]);
    for (;;) {
      const split = buffer.indexOf('\r\n\r\n');
      if (split < 0) return;
      const match = /^Content-Length:\s*(\d+)/im.exec(buffer.toString('ascii', 0, split));
      if (!match) throw new Error('Invalid LSP header');
      const end = split + 4 + Number(match[1]);
      if (buffer.length < end) return;
      const message = JSON.parse(buffer.toString('utf8', split + 4, end));
      buffer = buffer.subarray(end);
      onMessage(message);
    }
  };
}

function startClient(path, onDiagnostics, log, onFailure) {
  const child = spawn(path, ['lsp'], { stdio: 'pipe', windowsHide: true });
  const pending = new Map();
  let seq = 0;
  let stopped = false;
  function send(message) {
    if (stopped || !child.stdin.writable) return;
    const body = JSON.stringify({ jsonrpc: '2.0', ...message });
    child.stdin.write('Content-Length: ' + Buffer.byteLength(body) + '\r\n\r\n' + body);
  }
  function dispose() {
    if (stopped) return;
    stopped = true;
    for (const resolve of pending.values()) resolve();
    child.stdin.end();
    if (child.pid && child.exitCode === null) child.kill();
  }
  function fail(error) {
    if (stopped) return;
    dispose();
    onFailure(error.message);
  }
  function notify(method, params) { send({ method, params }); }
  function request(method, params, token) {
    if (stopped || token?.isCancellationRequested) return Promise.resolve();
    const id = ++seq;
    return new Promise(resolve => {
      const finish = result => {
        clearTimeout(timeout);
        cancel?.dispose();
        pending.delete(id);
        resolve(result);
      };
      const timeout = setTimeout(() => { log(method + ' timed out'); finish(); }, 10000);
      const cancel = token?.onCancellationRequested(() => finish());
      pending.set(id, finish);
      send({ id, method, params });
    });
  }
  child.on('error', fail);
  child.stdin.on('error', fail);
  child.on('close', code => fail(new Error('Language server exited (' + code + ')')));
  child.stderr.on('data', chunk => log(chunk.toString()));
  const receive = readFrames(message => {
    if (stopped) return;
    if (message.method === 'textDocument/publishDiagnostics') onDiagnostics(message.params);
    else {
      if (message.error) log(message.error.message);
      pending.get(message.id)?.(message.result);
    }
  });
  child.stdout.on('data', chunk => {
    try { receive(chunk); } catch (error) { fail(error); }
  });
  // Don't write into a failed spawn (ENOENT can otherwise raise SIGPIPE).
  const spawned = new Promise(resolve => {
    child.once('spawn', () => resolve(true));
    child.once('error', () => resolve(false));
  });
  const ready = spawned.then(ok => ok && request('initialize', { processId: process.pid, rootUri: null, capabilities: {} }))
    .then(result => {
      if (!result?.capabilities) { fail(new Error('Language server initialization failed')); return false; }
      notify('initialized', {});
      return true;
    });
  return { ready, notify, request, dispose };
}

module.exports = { readFrames, startClient };
