#!/usr/bin/env bash
set -euo pipefail

: "${CHARACTER_SWAP_REVIEW_PASSWORD:?Set CHARACTER_SWAP_REVIEW_PASSWORD in your Pod secrets.}"
app_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cuda_runtime=${CHARACTER_SWAP_CUDA_RUNTIME:-cuda@12}
port=${CHARACTER_SWAP_PORT:-7860}
case "$cuda_runtime" in
    cuda@12|cuda@13) ;;
    *) echo "Use CHARACTER_SWAP_CUDA_RUNTIME=cuda@12 or cuda@13." >&2; exit 2 ;;
esac

if ! command -v ffmpeg >/dev/null || ! command -v ffprobe >/dev/null; then
    apt-get update
    apt-get install -y --no-install-recommends ffmpeg
fi
if ! command -v uv >/dev/null; then
    curl -fsSL https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

cd "$app_dir"
uv venv --python 3.13 --seed --allow-existing .venv
source .venv/bin/activate

if [[ ! -f facefusion/facefusion.py ]]; then
    git clone --depth 1 --branch 3.10.1 https://github.com/facefusion/facefusion.git facefusion
fi
install_marker=".venv/facefusion-3.10.1-$cuda_runtime"
if [[ ! -f "$install_marker" ]]; then
    (cd facefusion && python install.py "$cuda_runtime" --skip-conda)
    python -c 'import gradio, PIL, onnxruntime; assert "CUDAExecutionProvider" in onnxruntime.get_available_providers(), "CUDA ONNX Runtime provider missing"'
    rm -f .venv/facefusion-3.10.1-cuda@12 .venv/facefusion-3.10.1-cuda@13
    touch "$install_marker"
fi

sample_args=()
if [[ -n "${CHARACTER_SWAP_SAMPLE_DIR:-}" ]]; then
    sample_args=(--sample-dir "$CHARACTER_SWAP_SAMPLE_DIR")
fi
exec python app.py --facefusion facefusion --provider cuda \
    --listen-host 0.0.0.0 --port "$port" "${sample_args[@]}"
