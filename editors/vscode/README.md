# Apsis for VS Code

Open an `.apsis` file and hover over a function name or call. The extension shows its signature, effects, contracts, attributes and any adjacent `///` or `//` documentation. Try hovering over `clamp_i64` below.

```apsis
import std.math

/// Keep throttle commands between idle and full power.
fn safe_throttle(request: i64) -> i64 {
    return clamp_i64(request, 0, 100)
}

fn main() -> i64 {
    return safe_throttle(120)
}
```

## Install

Download [Apsis Language 0.3.1](https://apsislang.org/assets/apsis-lang-0.3.1.vsix), then run **Extensions: Install from VSIX…** from the Command Palette. Restart the extension host if prompted. For a terminal install, use your editor's CLI (`code`, `codium`, `cursor`, `agy` or `windsurf`).

```sh
curl -fsSL https://apsislang.org/assets/apsis-lang-0.3.1.vsix -o /tmp/apsis-lang-0.3.1.vsix
code --install-extension /tmp/apsis-lang-0.3.1.vsix
```

## Editor features

- Get parameter help as you type a call. Complete local declarations and browse the bundled standard library with `std.`.
- Use **Go to Definition** for local declarations and directly imported relative files in trusted workspaces. **Go to Symbol in Editor** lists functions, types and constants.
- Type `main`, `fn`, `total`, `test`, `envelope` or `proof` to insert a snippet.
- The orbital logo identifies the extension and acts as the default file icon when the active icon theme supports language icons.

These tools use a lightweight source index and work without a compiler. Name lookup does not resolve overloads, indirect imports or package dependencies.

## Compiler integration

Install the [Apsis compiler](https://apsislang.org/) to enable live diagnostics, inferred type hints and **Format Document** in a trusted workspace. Formatting returns edits to the open buffer, so you can review and undo them before saving.

```sh
curl -fsSL https://apsislang.org/install.sh | sh
```

The extension checks PATH, `~/.local/bin`, `~/.cargo/bin` and common Homebrew locations. To choose a different executable, set `apsis.server.path` in user settings. Use **Apsis: Restart Language Server** to reconnect and **Apsis: Show Output** for troubleshooting.

## Development

The extension has no runtime npm dependencies. From the repository root, run the following commands to refresh the bundled docs, run the Node tests with the real language server and create a VSIX.

```sh
cargo build -p apsis-cli
target/debug/apsis doc --std-json > editors/vscode/std-reference.json
APSIS_BIN="$PWD/target/debug/apsis" node --test editors/vscode/test/*.test.js
python3 editors/vscode/build_vsix.py /tmp/apsis-lang-0.3.1.vsix
```

Use `editors/vscode/test/editor.js` as the extension host's `--extensionTestsPath` with `--extensionDevelopmentPath` pointing to `editors/vscode`. Set `APSIS_BIN` and configure the test profile's compiler path to include formatting checks.
