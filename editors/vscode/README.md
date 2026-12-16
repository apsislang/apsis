# Apsis Language Support for VS Code

Official syntax highlighting, language configuration, formatting, and Language Server Protocol (`apsis lsp`) integration for the **[Apsis](https://apsislang.org)** programming language.

## Features

- **TextMate Syntax Highlighting** for `.apsis` files (MVS `inout`/`take`, linear `~T`, algebraic effects `with !Effect`, SI units, `Pose[A -> B]`, `@layout`, `@envelope`, `@quantum`, `@perceive`, `@isr`, `requires`/`ensures`/`ghost`).
- **Live Diagnostics & Formatting** powered by `apsis lsp` / `apsis fmt` (zero-dependency single binary).
- **Zero External JS Dependencies**: No bloated `node_modules` bundle.

## Quick Setup

1. Install the `apsis` CLI:
   ```sh
   curl -fsSL https://apsislang.org/install.sh | sh
   ```
2. Open any `.apsis` file in VS Code.
3. Optional: configure `apsis.server.path` in Settings if `apsis` is not on your `PATH`.

## Links

- Website & Interactive Playground: https://apsislang.org
- Documentation: https://apsislang.org/docs/
- Source Repository: https://github.com/apsislang/apsis
