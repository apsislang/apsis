#!/bin/sh
# Exercise the release installer offline, using the same archive layout as release.yml.
set -eu
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
export APSIS_INSTALL_DIR="$work/installed" APSIS_VERSION=v0.4.0
export FIXTURES="$work/release"
mkdir "$FIXTURES" "$work/bin"
export PATH="$work/bin:$PATH"

cat > "$work/bin/curl" <<'MOCK'
#!/bin/sh
set -eu
[ "$1" = "-q" ] && [ "$3 $4 $5 $6" = "--proto =https --proto-redir =https" ] || exit 1
case "$7" in
  https://github.com/apsislang/apsis/releases/download/v0.4.0/*) ;;
  *) exit 1 ;;
esac
[ "$8" = "-o" ]
cp "$FIXTURES/${7##*/}" "$9"
MOCK
chmod +x "$work/bin/curl"

case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) platform=macos-arm64 ;;
  Linux-x86_64) platform=linux-x86_64 ;;
  Linux-arm64|Linux-aarch64) platform=linux-arm64 ;;
  *) echo "No release for this host"; exit 0 ;;
esac
archive="apsis-$platform.tar.gz"
for name in apsis apsisd extra; do
  echo "$name" > "$FIXTURES/$name"
done
tar -czf "$FIXTURES/$archive" -C "$FIXTURES" apsis apsisd extra
digest="$(shasum -a 256 < "$FIXTURES/$archive")"
digest="${digest%% *}"
sums="$FIXTURES/SHA256SUMS.txt"
reject_install() {
  if sh install.sh > "$work/log" 2>&1; then
    echo "Installer unexpectedly succeeded for $1" >&2
    exit 1
  fi
  [ ! -e "$APSIS_INSTALL_DIR/apsis" ]
}
reject_install "missing checksum file"
echo "$digest  other.tar.gz" > "$sums"
reject_install "unlisted archive"
echo "invalid  $archive" > "$sums"
reject_install "bad digest format"
printf '%s  %s\n' "$digest" "$archive" "$digest" "$archive" > "$sums"
reject_install "duplicate entry"
printf '%064d  %s\n' 0 "$archive" > "$sums"
reject_install "digest mismatch"
echo "$digest  $archive" > "$sums"
export APSIS_SHA256=incorrect
reject_install "wrong pin"
export APSIS_SHA256="$digest"
sh install.sh
for name in apsis apsisd; do
  cmp "$FIXTURES/$name" "$APSIS_INSTALL_DIR/$name"
  [ -x "$APSIS_INSTALL_DIR/$name" ]
done
[ ! -e "$APSIS_INSTALL_DIR/extra" ]
