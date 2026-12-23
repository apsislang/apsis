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
case "$VERSION" in
  latest) BASE_URL="https://github.com/${REPO}/releases/latest/download" ;;
  .*|-*|*[!a-zA-Z0-9._+-]*) echo "error: invalid Apsis release tag" >&2; exit 1 ;;
  *) BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}" ;;
esac

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

download() {
  curl -q -fsSL --proto '=https' --proto-redir '=https' "$BASE_URL/$1" -o "$TMP_DIR/$1"
}

echo "Downloading ${ARCHIVE} (${VERSION})..."
download "$ARCHIVE"
download SHA256SUMS.txt

# Require exactly one sha256sum record for the selected archive.
EXPECTED="$(awk -v file="$ARCHIVE" '
  $2 == file {
    if (NF != 2 || length($1) != 64 || $1 ~ /[^0-9a-fA-F]/) exit 1
    count++
    digest = tolower($1)
  }
  END { if (count != 1) exit 1; print digest }
' "$TMP_DIR/SHA256SUMS.txt")" || {
  echo "error: missing, duplicate or invalid checksum for $ARCHIVE" >&2
  exit 1
}
if command -v sha256sum >/dev/null 2>&1; then
  ACTUAL="$(sha256sum < "$TMP_DIR/$ARCHIVE")"
elif command -v shasum >/dev/null 2>&1; then
  ACTUAL="$(shasum -a 256 < "$TMP_DIR/$ARCHIVE")"
else
  echo "error: need sha256sum or shasum to verify the release" >&2
  exit 1
fi
ACTUAL="${ACTUAL%% *}"
if [ "$ACTUAL" != "$EXPECTED" ] || [ "$ACTUAL" != "${APSIS_SHA256:-$ACTUAL}" ]; then
  echo "error: SHA-256 mismatch for $ARCHIVE" >&2
  exit 1
fi
echo "Verified SHA-256 checksum."

# Stream only the expected binaries, without applying archive paths or modes.
tar -tzf "$TMP_DIR/$ARCHIVE" > "$TMP_DIR/members"
set -- apsis
if grep -qx apsisd "$TMP_DIR/members"; then
  set -- apsis apsisd
fi
for binary do
  tar -xOzf "$TMP_DIR/$ARCHIVE" "$binary" > "$TMP_DIR/$binary"
  if [ ! -s "$TMP_DIR/$binary" ] || [ -d "$INSTALL_DIR/$binary" ] || [ -L "$INSTALL_DIR/$binary" ]; then
    echo "error: invalid release member or install destination for $binary" >&2
    exit 1
  fi
  chmod 755 "$TMP_DIR/$binary"
done
mkdir -p "$INSTALL_DIR"
for binary do
  mv -f "$TMP_DIR/$binary" "$INSTALL_DIR/$binary"
done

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
