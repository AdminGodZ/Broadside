#!/bin/sh
# Vercel's build image has Node but no Rust: install rustup on first use (the
# toolchain, its components and the wasm target come from rust-toolchain.toml),
# then build the site with Astro. The output is site/dist.
set -e

# One fixed rustup, checked before it runs. To move to a newer one, take the version from
# https://static.rust-lang.org/rustup/release-stable.toml and the checksum from
# https://static.rust-lang.org/rustup/archive/VERSION/x86_64-unknown-linux-gnu/rustup-init.sha256
RUSTUP_VERSION=1.29.4
RUSTUP_SHA256=dd881cd289f588cae10e098b675fe77e2dc66cba7246a2ef2381f33a0f363c13

if ! command -v cargo >/dev/null 2>&1; then
  if [ ! -x "$HOME/.cargo/bin/cargo" ]; then
    installer="$(mktemp -d)/rustup-init"
    curl --proto '=https' --tlsv1.2 -fsSL -o "$installer" \
      "https://static.rust-lang.org/rustup/archive/$RUSTUP_VERSION/x86_64-unknown-linux-gnu/rustup-init"
    echo "$RUSTUP_SHA256  $installer" | sha256sum -c -
    chmod +x "$installer"
    "$installer" -y --profile minimal --default-toolchain none
  fi
  PATH="$HOME/.cargo/bin:$PATH"
  export PATH
fi
cd "$(dirname "$0")/.."
rustup toolchain install
cd site
npm ci --no-audit --no-fund
npm run build
