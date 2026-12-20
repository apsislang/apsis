# Apsis Language Support for VS Code, Cursor, VSCodium & Antigravity

Official syntax highlighting, language configuration, formatting, and Language Server Protocol (`apsis lsp`) integration for the **[Apsis](https://apsislang.org)** programming language.

## Features

- **TextMate Syntax Highlighting** for `.apsis` files (MVS `inout`/`take`, linear `~T`, algebraic effects `with !Effect`, SI units, `Pose[A -> B]`, `@layout`, `@envelope`, `@total`, `@quantum`, `@perceive`, `@isr`, `requires`/`ensures`/`ghost`).
- **Live Diagnostics, Hover, Completions & Formatting** powered by `apsis lsp` and `apsis fmt` (zero-dependency single binary).
- **Zero External JS Dependencies**: No `node_modules` bundle.

## Installation

### Option 1 — One-Line `.vsix` Install (VS Code, Cursor, Windsurf, VSCodium, Antigravity)

```sh
# 1. Install the `apsis` compiler & LSP binary (if not already installed)
curl -fsSL https://apsislang.org/install.sh | sh

# 2. Download & install the prebuilt VSIX into your editor:
curl -fsSL https://apsislang.org/assets/apsis-lang-0.3.0.vsix -o /tmp/apsis-lang-0.3.0.vsix
code   --install-extension /tmp/apsis-lang-0.3.0.vsix   # VS Code
# Or replace `code` with: `cursor`, `agy`, `windsurf`, or `codium`
```

Or install via the editor UI: download [`apsis-lang-0.3.0.vsix`](https://apsislang.org/assets/apsis-lang-0.3.0.vsix), open the Command Palette (`Cmd+Shift+P` / `Ctrl+Shift+P`), run **`Extensions: Install from VSIX...`**, and select the downloaded `.vsix` file.

### Option 2 — Build `.vsix` or Symlink Directly from This Repository

```sh
# Build `apsis-lang-0.3.0.vsix` locally (zero npm / vsce dependencies, Python 3 stdlib only):
python3 editors/vscode/build_vsix.py /tmp/apsis-lang-0.3.0.vsix
code --install-extension /tmp/apsis-lang-0.3.0.vsix

# Or symlink directly into your editor's extensions folder (`~/.vscode/extensions`, `~/.cursor/extensions`, `~/.vscode-oss/extensions`):
ln -sfn "$(pwd)/editors/vscode" ~/.vscode/extensions/apsislang.apsis-lang-0.3.0
```

## Configuration

- `apsis.server.path` (default: `"apsis"`): Path to the `apsis` compiler binary if it is not on your `PATH` (e.g. `"~/.local/bin/apsis"`).

## Links

- Website & Interactive Playground: https://apsislang.org
- Documentation: https://apsislang.org/docs/
- Source Repository: https://github.com/apsislang/apsis
