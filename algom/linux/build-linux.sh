#!/bin/sh
set -eu
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
bridge_dir=$(dirname "$script_dir")
out_dir=${1:-"$script_dir/dist/ALGOm"}

if [ -e "$out_dir" ]; then
  printf 'Output already exists: %s\nChoose a different output path.\n' "$out_dir" >&2
  exit 1
fi

if ! pkg-config --exists gtk+-3.0 libcurl; then
  printf 'Missing Linux desktop build dependencies (gtk+-3.0 and libcurl).\n' >&2
  printf 'On Ubuntu/Debian: sudo apt install build-essential pkg-config libgtk-3-dev libcurl4-openssl-dev\n' >&2
  exit 1
fi

unit_test=$(mktemp)
for name in download_progress stale_partials; do
  cc -Wall -Wextra "$script_dir/${name}_test.c" -o "$unit_test"
  "$unit_test"
done
rm -f "$unit_test"

cargo build --release --manifest-path "$bridge_dir/Cargo.toml"
cargo_target=${CARGO_TARGET_DIR:-"$bridge_dir/target"}

mkdir -p "$out_dir"
cp "$cargo_target/release/algo-nanos-bridge" "$out_dir/algo-nanos-bridge"
cp "$bridge_dir/assets/ALGOm.png" "$out_dir/ALGOm.png"
chmod 755 "$out_dir/algo-nanos-bridge"

cc -O2 -Wall -Wextra \
  "$script_dir/ALGOm.c" \
  $(pkg-config --cflags --libs gtk+-3.0 libcurl) \
  -o "$out_dir/ALGOm"
chmod 755 "$out_dir/ALGOm"

cat > "$out_dir/ALGOm.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=ALGO(m)
Comment=Your local AI model runner for ALGO(n)
Exec=$out_dir/ALGOm
Icon=$out_dir/ALGOm.png
Terminal=false
Categories=Development;Education;
DESKTOP

printf 'Built %s/ALGOm\n' "$out_dir"
