$ErrorActionPreference = "Stop"
$RepoDir = Split-Path -Parent $MyInvocation.MyCommand.Path

if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    throw "Rust toolchain (cargo) is required on Windows (https://rustup.rs)."
}

Write-Host "[denserender] Building cross-platform Rust/wgpu engine (DirectX 12 / Vulkan)..."
Push-Location (Join-Path $RepoDir "engines\wgpu")
try {
    cargo build --release
} finally {
    Pop-Location
}

Write-Host "[denserender] Ready. Run with: python bin\denserender gates"
