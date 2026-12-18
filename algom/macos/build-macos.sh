#!/bin/sh
set -eu
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
bridge_dir=$(dirname "$script_dir")
app_path=${1:-/private/tmp/ALGOm.app}
if [ -e "$app_path" ]; then
  printf 'Output already exists: %s\nChoose a different output path.\n' "$app_path" >&2
  exit 1
fi
export CMAKE_POLICY_VERSION_MINIMUM="${CMAKE_POLICY_VERSION_MINIMUM:-3.5}"
if [ -z "${SDKROOT:-}" ] && command -v xcrun >/dev/null 2>&1; then
  SDKROOT=$(xcrun --show-sdk-path)
  export SDKROOT
fi
if [ -n "${SDKROOT:-}" ] && [ -z "${CMAKE_OSX_SYSROOT:-}" ]; then
  export CMAKE_OSX_SYSROOT="$SDKROOT"
fi
cargo build --release --manifest-path "$bridge_dir/Cargo.toml"
mkdir -p "$app_path/Contents/MacOS" "$app_path/Contents/Resources"
cat > "$app_path/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleDevelopmentRegion</key><string>en</string>
<key>CFBundleExecutable</key><string>ALGOm</string>
<key>CFBundleIconFile</key><string>ALGOm</string>
<key>CFBundleIdentifier</key><string>in.algoskills.algom.experimental</string>
<key>CFBundleName</key><string>ALGO(m)</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>0.1.0</string>
<key>NSHighResolutionCapable</key><true/>
<key>LSMinimumSystemVersion</key><string>12.0</string>
</dict></plist>
PLIST
cargo_target=${CARGO_TARGET_DIR:-"$bridge_dir/target"}
cp "$cargo_target/release/algo-nanos-bridge" "$app_path/Contents/Resources/algo-nanos-bridge"
cp "$bridge_dir/assets/ALGOm.icns" "$app_path/Contents/Resources/ALGOm.icns"
llama_src="${LLAMA_CPP_DIR:-$HOME/.nanos/llama-cpp/llama-b13435}"
if [ -x "$llama_src/llama-server" ]; then
  mkdir -p "$app_path/Contents/Resources/llama-cpp"
  cp -a "$llama_src/llama-server" "$app_path/Contents/Resources/llama-cpp/"
  for lib in "$llama_src"/libggml*.dylib "$llama_src"/libllama.1*.dylib "$llama_src"/libllama.dylib "$llama_src"/libllama-common*.dylib "$llama_src"/libllama-server-impl.dylib "$llama_src"/libmtmd*.dylib; do
    if [ -e "$lib" ] || [ -L "$lib" ]; then
      cp -a "$lib" "$app_path/Contents/Resources/llama-cpp/"
    fi
  done
fi
clang -fno-modules -fobjc-arc -Wno-deprecated-declarations -framework Cocoa "$script_dir/ALGOm.m" -o "$app_path/Contents/MacOS/ALGOm"
codesign --force --deep --sign - "$app_path" >/dev/null
printf 'Built %s\n' "$app_path"
