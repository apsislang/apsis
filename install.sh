#!/bin/sh
# Apsis One-Line Installer (https://apsislang.org)
# Usage: curl -fsSL https://apsislang.org/install.sh | sh
set -eu

REPO="apsislang/apsis"
INSTALL_DIR="${APSIS_INSTALL_DIR:-$HOME/.local/bin}"
VERSION="${APSIS_VERSION:-latest}"

OS_RAW="$(uname -s)"
ARCH_RAW="$(uname -m)"

case "$OS_RAW" in
  Darwin) OS="macos" ;;
  Linux)  OS="linux" ;;
  *)
    echo "error: unsupported OS '$OS_RAW' (supported: macOS, Linux)" >&2
    exit 1
    ;;
esac

case "$ARCH_RAW" in
  arm64|aarch64) ARCH="arm64" ;;
  x86_64|amd64)  ARCH="x86_64" ;;
  *)
    echo "error: unsupported architecture '$ARCH_RAW' (supported: arm64, x86_64)" >&2
    exit 1
    ;;
esac

if [ "$OS" = "macos" ] && [ "$ARCH" != "arm64" ]; then
  echo "error: prebuilt macOS binaries target Apple Silicon (arm64); build from source with 'cargo build --release -p apsis-cli'" >&2
  exit 1
fi

ARCHIVE="apsis-${OS}-${ARCH}.tar.gz"
if [ "$VERSION" = "latest" ]; then
  BASE_URL="https://github.com/${REPO}/releases/latest/download"
else
  BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "Downloading ${ARCHIVE} (${VERSION})..."
curl -fsSL "${BASE_URL}/${ARCHIVE}" -o "${TMP_DIR}/${ARCHIVE}"
curl -fsSL "${BASE_URL}/SHA256SUMS.txt" -o "${TMP_DIR}/SHA256SUMS.txt"

EXPECTED="$(grep "  ${ARCHIVE}\$" "${TMP_DIR}/SHA256SUMS.txt" | awk '{print $1}')"
if [ -n "$EXPECTED" ]; then
  if command -v sha256sum >/dev/null 2>&1; then
    ACTUAL="$(sha256sum "${TMP_DIR}/${ARCHIVE}" | awk '{print $1}')"
  elif command -v shasum >/dev/null 2>&1; then
    ACTUAL="$(shasum -a 256 "${TMP_DIR}/${ARCHIVE}" | awk '{print $1}')"
  else
    ACTUAL=""
  fi
  if [ -n "$ACTUAL" ] && [ "$ACTUAL" != "$EXPECTED" ]; then
    echo "error: SHA-256 mismatch for ${ARCHIVE}" >&2
    echo "  expected: ${EXPECTED}" >&2
    echo "  actual:   ${ACTUAL}" >&2
    exit 1
  fi
  echo "Verified SHA-256 checksum."
fi

mkdir -p "$INSTALL_DIR"
tar -xzf "${TMP_DIR}/${ARCHIVE}" -C "$INSTALL_DIR" apsis
chmod +x "${INSTALL_DIR}/apsis"
if tar -tzf "${TMP_DIR}/${ARCHIVE}" apsisd >/dev/null 2>&1; then
  tar -xzf "${TMP_DIR}/${ARCHIVE}" -C "$INSTALL_DIR" apsisd
  chmod +x "${INSTALL_DIR}/apsisd"
fi

echo "Installed apsis -> ${INSTALL_DIR}/apsis"
case ":${PATH}:" in
  *":${INSTALL_DIR}:"*) ;;
  *)
    echo ""
    echo "Add ${INSTALL_DIR} to your PATH:"
    echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
    ;;
esac
echo "Run 'apsis --help' to get started."
