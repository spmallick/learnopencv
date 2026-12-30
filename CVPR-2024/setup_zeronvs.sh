#!/usr/bin/env bash
# Install the ZeroNVS single-image distillation example into a new directory.
set -euo pipefail

if [[ $# != 1 || -e "$1" ]]; then
    echo "Usage: bash setup_zeronvs.sh NEW_DIRECTORY" >&2
    exit 2
fi
here="$(cd "$(dirname "$0")" && pwd)"
for tool in git uv nvcc c++; do
    command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 1; }
done
mkdir -p "$1"
cd "$1"
uv venv --python 3.12 .venv
python_bin="$PWD/.venv/bin/python"
export MAX_JOBS="${MAX_JOBS:-3}"
uv pip install --python "$python_bin" --index-url https://download.pytorch.org/whl/cu126 \
    torch==2.13.0 torchvision==0.28.0
uv pip install --python "$python_bin" -r "$here/requirements-zeronvs.txt"

# Use the upstream gitlink for the diffusion module, via HTTPS without SSH keys.
checkout() {
    local repo="$1" commit="$2" directory="$3"
    git init -q "$directory"
    git -C "$directory" fetch -q --depth=1 "https://github.com/$repo.git" "$commit"
    git -C "$directory" checkout -q --detach "$commit"
    [[ "$(git -C "$directory" rev-parse HEAD)" == "$commit" ]]
}
checkout kylesargent/ZeroNVS 5bfa13550594d20b17f4cd2ed434eebc144edea2 ZeroNVS
diffusion_commit="$(git -C ZeroNVS rev-parse HEAD:zeronvs_diffusion)"
checkout kylesargent/zeronvs_diffusion "$diffusion_commit" ZeroNVS/zeronvs_diffusion
checkout NVlabs/tiny-cuda-nn 3daa6e5b8b8e0fa17971a1a20acfbb3754494b38 tiny-cuda-nn
git -C tiny-cuda-nn submodule update --init --depth=1

# Prepare the CUDA sources in this new workspace, leaving site-packages unchanged.
"$python_bin" "$here/prepare_zeronvs_build.py" "$PWD"
uv pip install --python "$python_bin" --no-build-isolation \
    ./tiny-cuda-nn/bindings/torch \
    git+https://github.com/NVlabs/nvdiffrast.git@253ac4fcea7de5f396371124af597e6cc957bfae \
    git+https://github.com/ashawkey/envlight.git@05b5851e854429d72ecaf5b206ed64ce55fae677 \
    git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6
uv pip check --python "$python_bin"
echo "ZeroNVS environment created in $PWD"
