#!/bin/sh
# One-line installer for denserender (native Softspace GPU render engine — macOS Metal + Cross-Platform wgpu)
set -eu

REPO_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
OS_NAME="$(uname -s)"
mkdir -p "$HOME/.local/bin"

if [ "$OS_NAME" = "Darwin" ]; then
    echo "[denserender] Building native Apple Silicon Metal engine..."
    make -C "$REPO_DIR/engines/metal" all
    echo "[denserender] Building macOS IOReport/SMC energy meter..."
    clang -O2 "$REPO_DIR/tools/energy.c" -o "$REPO_DIR/tools/energy" -framework IOKit -framework CoreFoundation -lIOReport || true
fi

if command -v cargo >/dev/null 2>&1; then
    echo "[denserender] Building cross-platform Rust/wgpu engine (Vulkan / Metal / DirectX 12)..."
    (cd "$REPO_DIR/engines/wgpu" && cargo build --release)
elif [ "$OS_NAME" != "Darwin" ]; then
    echo "[denserender] Rust toolchain (cargo) is required on Linux/BSD to compile engines/wgpu." >&2
    exit 1
fi

chmod +x "$REPO_DIR/bin/denserender" "$REPO_DIR/src/scene_builder.py"
ln -sf "$REPO_DIR/bin/denserender" "$HOME/.local/bin/denserender"
echo "[denserender] Installed: $HOME/.local/bin/denserender"
"$REPO_DIR/bin/denserender" version
