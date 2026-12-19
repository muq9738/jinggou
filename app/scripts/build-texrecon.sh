#!/usr/bin/env bash
# Build and install nmoehrle/mvs-texturing (texrecon, BSD-3) from source on macOS/Linux.
# Usage: bash app/scripts/build-texrecon.sh [INSTALL_PREFIX]
#
# Dependencies:
#   macOS: brew install cmake ninja libpng jpeg-turbo libtiff tbb
#   Linux: sudo apt-get install -y build-essential cmake ninja-build git libpng-dev libjpeg-dev libtiff-dev libtbb-dev libeigen3-dev
set -euo pipefail

TEXRECON_COMMIT="f3374298ac959cb5afe47a14e4d35d2ac7fbdbb1"
REPO_URL="https://github.com/nmoehrle/mvs-texturing.git"

default_runtime_dir() {
  if [[ -n "${JINGGOU_GAUSSIAN_DIR:-}" ]]; then
    echo "${JINGGOU_GAUSSIAN_DIR}"
  elif [[ "$(uname -s)" == "Darwin" ]]; then
    echo "${HOME}/Library/Application Support/JingGou/gaussian"
  else
    echo "${XDG_DATA_HOME:-${HOME}/.local/share}/jinggou/gaussian"
  fi
}

INSTALL_DIR="${1:-$(default_runtime_dir)/texrecon}"
WORK_DIR="${TEXRECON_BUILD_DIR:-$(mktemp -d -t jinggou-texrecon.XXXXXX)}"
CLEANUP_WORK=0
if [[ -z "${TEXRECON_BUILD_DIR:-}" ]]; then
  CLEANUP_WORK=1
fi
cleanup() {
  if [[ "${CLEANUP_WORK}" == "1" ]]; then
    rm -rf "${WORK_DIR}"
  fi
}
trap cleanup EXIT

echo "Building texrecon @ ${TEXRECON_COMMIT}"
echo "Install target: ${INSTALL_DIR}"

for tool in git cmake; do
  if ! command -v "${tool}" >/dev/null 2>&1; then
    echo "error: required tool '${tool}' not found" >&2
    exit 1
  fi
done

if [[ ! -d "${WORK_DIR}/src/.git" ]]; then
  git clone --no-checkout "${REPO_URL}" "${WORK_DIR}/src"
fi
git -C "${WORK_DIR}/src" fetch --depth 1 origin "${TEXRECON_COMMIT}" 2>/dev/null || true
git -C "${WORK_DIR}/src" checkout --detach "${TEXRECON_COMMIT}"

CMAKE_ARGS=(
  -S "${WORK_DIR}/src"
  -B "${WORK_DIR}/build"
  -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5
)
if command -v ninja >/dev/null 2>&1; then
  CMAKE_ARGS+=(-G Ninja)
fi
if [[ "$(uname -s)" == "Darwin" ]]; then
  if command -v brew >/dev/null 2>&1; then
    CMAKE_ARGS+=(-DCMAKE_PREFIX_PATH="$(brew --prefix)")
  fi
fi

cmake "${CMAKE_ARGS[@]}"
cmake --build "${WORK_DIR}/build" --target texrecon -j "$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"

BUILT_BIN="$(find "${WORK_DIR}/build" -type f -name texrecon -perm -u+x | head -n 1)"
if [[ -z "${BUILT_BIN}" ]]; then
  echo "error: texrecon binary not found after build" >&2
  exit 1
fi

mkdir -p "${INSTALL_DIR}"
cp "${BUILT_BIN}" "${INSTALL_DIR}/texrecon"
chmod 755 "${INSTALL_DIR}/texrecon"
echo "Installed texrecon -> ${INSTALL_DIR}/texrecon"
