'use strict';

// The installed compiler is optional. Keep a lightweight index of the current
// buffer so signatures work even in a half-written call or an untrusted folder.
const standard = new Map();
for (const mod of require('./std-reference.json').modules) {
  standard.set(mod.name, { name: mod.name, kind: 'Module', sig: 'import ' + mod.name, doc: mod.summary });
  for (const fn of mod.functions) {
    standard.set(fn.name, { ...fn, kind: 'Function', module: mod.name });
  }
  for (const { name, ty, value } of mod.consts) {
    standard.set(name, { name, kind: 'Constant', sig: 'const ' + name + ': ' + ty + ' = ' + value, module: mod.name });
  }
  for (const { name, detail } of mod.types) {
    standard.set(name, { name, kind: 'Struct', sig: 'type ' + name + ' = ' + detail, module: mod.name });
  }
}

const keywords = {
  requires: 'Precondition. The caller must satisfy this condition before the function runs.',
  ensures: 'Postcondition. Describes what the function guarantees on return.',
  invariant: 'A property that must hold across loop iterations or changes to a value.',
  decreases: 'A decreasing measure used to prove loop termination.',
  inout: 'Grants the callee exclusive access to mutate a value in place.',
  take: 'Transfers ownership of a value to the callee.',
  '@total': 'Requires a pure, terminating function with proofs of bounds and contracts.',
  '@envelope': 'Declares resource limits such as max_heap, max_stack and wcet.',
  '@test': 'Marks a function for the Apsis test runner.',
  proof_hole: 'Reports the current proof goals and known facts (E0518).',
};
for (const [name, doc] of Object.entries(keywords)) {
  standard.set(name, { name, kind: 'Keyword', sig: name, doc });
}

// Preserve UTF-16 offsets, including surrogate pairs, to match VS Code.
function mask(source) {
  const tokens = /\/\/[^\n]*|\/\*|\*\/|"(?:\\.|[^"\\\n])*"?|'(?:\\.|[^'\\\n])'/g;
  let start = 0;
  const parts = [];
  let match;
  while ((match = tokens.exec(source))) {
    let end = match.index + match[0].length;
    if (match[0] === '/*') {
      let depth = 1;
      const delimiters = /\/\*|\*\//g;
      delimiters.lastIndex = end;
      while (depth) {
        const next = delimiters.exec(source);
        if (!next) { end = source.length; break; }
        depth += next[0] === '/*' ? 1 : -1;
        end = delimiters.lastIndex;
      }
    }
    parts.push(source.slice(start, match.index), source.slice(match.index, end).replace(/[^\n]/g, ' '));
    start = tokens.lastIndex = end;
  }
  return parts.join('') + source.slice(start);
}

function preceding(source, start) {
  let at = start;
  const attrs = [], docs = [];
  while (at > 0) {
    const prev = source.lastIndexOf('\n', at - 2) + 1;
    const line = source.slice(prev, at).trim();
    if (/^(?:@|#\[)/.test(line) && !docs.length) attrs.unshift(line);
    else if (line.startsWith('//')) docs.unshift(line.replace(/^\/\/\/?\s?/, ''));
    else break;
    at = prev;
  }
  return { attrs, doc: docs.join('\n') };
}

function indexSource(source) {
  const code = mask(source);
  const symbols = [];
  const kinds = { fn: 'Function', type: 'Struct', struct: 'Struct', enum: 'Enum', trait: 'Interface',
    unit: 'Constant', space: 'Namespace', const: 'Constant' };
  const decl = /^[ \t]*(?:(?:@[\w]+(?:\([^\n]*?\))?|#\[[^\n]*?\]|pub|ghost|linear|distinct|const|comptime)[ \t]+)*(fn|type|struct|enum|trait|unit|space|const)[ \t]+([A-Za-z_]\w*)/gm;
  for (const m of code.matchAll(decl)) {
    const [, keyword, name] = m;
    const offset = m.index + m[0].length - name.length;
    const { attrs, doc } = preceding(source, m.index);
    let end = code.indexOf('\n', offset);
    if (end < 0) end = code.length;
    if (keyword === 'fn') {
      const brace = /\b(?:requires|ensures)\s*\{|\{|;|^[ \t]*(?:pub\s+)?fn\b/gm;
      brace.lastIndex = offset + name.length;
      let next;
      while ((next = brace.exec(code))) {
        if (!/^(requires|ensures)/.test(next[0])) { end = next.index; break; }
        const close = code.indexOf('}', brace.lastIndex);
        if (close < 0) break;
        brace.lastIndex = close + 1;
      }
    }
    const header = source.slice(m.index, end).trim().replace(/\n[ \t]*/g, '\n');
    const sig = header.split(/\s+(?=requires\b|ensures\b)/)[0]
      .replace(/\s+/g, ' ').replace(/\( /g, '(').replace(/,?\s+\)/g, ')');
    symbols.push({ name, kind: kinds[keyword], offset, sig, doc, header: [...attrs, header].join('\n') });
  }
  return { code, symbols };
}

function lookup(index, name) {
  return index.symbols.find(s => s.name === name) || standard.get(name);
}

// Count separators only at the current nesting depth. Both type arguments
// (e.g. Grid[T, 2, 3]) and nested calls can contain commas.
function argumentsAt(code, end) {
  let depth = 0;
  const commas = [];
  for (let i = end - 1; i >= 0; --i) {
    const c = code[i];
    if (')]}'.includes(c)) depth++;
    else if ('([{'.includes(c)) {
      if (depth === 0) return c === '(' ? { open: i, commas: commas.reverse() } : undefined;
      depth--;
    } else if (c === ',' && !depth) commas.push(i);
    else if (c === ';' && !depth) break;
  }
}

function signatureAt(index, offset) {
  const args = argumentsAt(index.code, offset);
  if (!args) return;
  const caller = index.code.slice(0, args.open).match(/([A-Za-z_]\w*)\s*(?:\[[^\n()]*\])?\s*$/);
  if (!caller) return;
  const symbol = lookup(index, caller[1]);
  if (symbol?.kind !== 'Function') return;
  const sig = symbol.sig;
  const end = sig.lastIndexOf(')');
  const params = argumentsAt(sig, end);
  if (!params) return;
  const boundaries = [params.open, ...params.commas, end];
  const labels = boundaries.slice(1).map((stop, i) => sig.slice(boundaries[i] + 1, stop).trim()).filter(Boolean);
  if (index.code[caller.index - 1] === '.' && /^(?:&(?:mut )?)?self\b/.test(labels[0])) labels.shift();
  return { symbol, labels, active: Math.min(args.commas.length, Math.max(0, labels.length - 1)) };
}

module.exports = { indexSource, lookup, signatureAt, standard };
