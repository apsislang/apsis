# Changelog

## 0.4.0

- Aligned with Apsis v0.4.0 (Stage-3 silicon DMA, RoCEv2/InfiniBand RDMA collectives, live `apsisd` RCU/conformal daemon, and 11-module pure-Apsis `selfhost/` parity).

## 0.3.1

- Added the Apsis icon, hover documentation, signature help, navigation, completions and snippets.
- Bundled the standard library reference for offline use.
- Added in-memory formatting, type hints, server status and restart controls.
- Kept language features available when the compiler is missing or the workspace is untrusted.

## 0.3.0

- Aligned with Apsis v0.3.0 (Stage-2 pure-Apsis self-hosted compiler & prover release).
- Added zero-dependency `.vsix` packaging (`build_vsix.py`) and one-line CLI/UI installation across VS Code, Cursor, Antigravity, Windsurf, and VSCodium.

## 0.1.0

- Initial release of Apsis Language Support for VS Code.
- TextMate grammar and bracket/comment language configuration for `.apsis`.
- Zero-dependency `apsis lsp` diagnostics bridge and `apsis fmt` document formatting provider.
