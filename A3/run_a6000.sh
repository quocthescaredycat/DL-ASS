#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

if [[ ${1:-} == --help ]]; then
    echo 'Usage: bash A3/run_a6000.sh [physical GPU index, default 1]'
    echo 'Fine-tunes the existing CLIP ViT-B/32 (eight frames) with a benchmarked BF16 batch.'
    echo 'Optional: A3_INIT_CHECKPOINT=/path/to/original/best.pt A3_WORKERS=4'
    echo 'Rerun the same command with the same settings to resume.'
    exit 0
fi
if [[ $(uname -s) != Linux || $# -gt 1 || ! ${1:-1} =~ ^[0-9]+$ ]]; then
    echo 'Run on Linux with a single physical NVIDIA GPU index. See --help.' >&2
    exit 2
fi

gpu_index=${1:-1}
export A3_NVIDIA_GPU
A3_NVIDIA_GPU=$(nvidia-smi -i "$gpu_index" --query-gpu=uuid --format=csv,noheader,nounits)
[[ "$A3_NVIDIA_GPU" =~ ^GPU-[0-9a-fA-F-]+$ ]]
export CUDA_VISIBLE_DEVICES="$A3_NVIDIA_GPU"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

data="$PWD/output/a3/msrvtt"
runtime="$PWD/output/a3/a6000_runtime"
runs="$data/m3_clip_a6000_tuned"
weights="$runtime/clip-vit-base-patch32"
workers=${A3_WORKERS:-4}
export HF_HOME="$runtime/huggingface" UV_CACHE_DIR="$runtime/uv-cache" UV_PYTHON_INSTALL_DIR="$runtime/python"
export UV_INSTALL_DIR="$runtime/bin" UV_NO_MODIFY_PATH=1
mkdir -p "$runtime" "$runs" "$weights"
exec 9>"$runtime/training.lock"
if ! flock -n 9; then
    echo 'An A3 runner is already active in this checkout.' >&2
    exit 1
fi
exec > >(tee -a "$runs/runner.log") 2>&1
trap 'echo "A3 stopped at script line $LINENO. Rerun the same command to resume." >&2' ERR
echo "A3 started at $(date -Is), commit $(git rev-parse HEAD), physical GPU $gpu_index ($A3_NVIDIA_GPU)"
nvidia-smi -i "$A3_NVIDIA_GPU" --query-gpu=name,memory.total,memory.free,driver_version --format=csv
settings=$(printf 'gpu=%s\nworkers=%s\ninitial_checkpoint=%s' \
    "$A3_NVIDIA_GPU" "$workers" "${A3_INIT_CHECKPOINT:-rebuild}")
if [[ -f "$runs/settings.txt" && $(<"$runs/settings.txt") != "$settings" ]]; then
    echo 'The existing run uses different settings. Restore the original settings or move its output folder.' >&2
    exit 1
fi
printf '%s\n' "$settings" > "$runs/settings.txt"

uv_bin="$runtime/bin/uv"
if [[ ! -x "$uv_bin" ]]; then
    curl -fsSL --retry 3 https://astral.sh/uv/0.9.18/install.sh -o "$runtime/install-uv.sh"
    bash "$runtime/install-uv.sh"
fi
python="$runtime/venv/bin/python"
if [[ ! -f "$runtime/installed" || ! -x "$python" ]]; then
    "$uv_bin" venv --allow-existing --python 3.12.10 "$runtime/venv"
    "$uv_bin" pip install --python "$python" --index-url https://download.pytorch.org/whl/cu126 \
        torch==2.9.1 torchvision==0.24.1
    "$uv_bin" pip install --python "$python" av==19.0.2 numpy==2.5.5 pillow==12.1.1 \
        transformers==4.57.6 safetensors==0.7.0
    touch "$runtime/installed"
fi
"$python" -c 'import av, numpy, PIL, torch, torchvision, transformers; assert torch.cuda.device_count() == 1, "Expected one visible CUDA GPU"; assert torch.cuda.is_bf16_supported(including_emulation=False), "This profile needs native CUDA BF16"; print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory); print(torch.ones(1, device="cuda").item())'
"$uv_bin" pip freeze --python "$python" > "$runs/environment.txt"

download() {
    local url=$1 target=$2
    if [[ ! -s "$target" ]]; then
        echo "Downloading $(basename "$target")"
        curl -fL --retry 4 --retry-delay 2 -o "$target.part" "$url"
        mv -- "$target.part" "$target"
    fi
}

media=https://huggingface.co/datasets/friedrichor/MSR-VTT/resolve/c1af215a96934854f42683c19c51391aaee6f962
annotations=https://huggingface.co/datasets/AlexZigma/msr-vtt/resolve/07e51da7557bc01590bb841e6ea3fb5526efabdf/data
clip=https://huggingface.co/openai/clip-vit-base-patch32/resolve/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268
download "$media/MSRVTT_Videos.zip" "$data/MSRVTT_Videos.zip"
download "$annotations/test_videodatainfo.json.zip" "$data/test_videodatainfo.json.zip"
if [[ ! -s "$data/train_val_videodatainfo.json" ]]; then
    download "$annotations/MSR-VTT.ZIP" "$data/original_split.zip"
    "$python" - "$data" <<'PY'
import hashlib
import sys
from pathlib import Path
from zipfile import ZipFile

from A3.audit_msrvtt import ANNOTATION_SHA256

root = Path(sys.argv[1])
name = "train_val_videodatainfo.json"
with ZipFile(root / "original_split.zip") as bundle:
    content = bundle.read("MSR-VTT/train_val_annotation/" + name)
if hashlib.sha256(content).hexdigest() != ANNOTATION_SHA256[name]:
    raise ValueError("Unexpected original train/validation annotation hash")
temporary = root / (name + ".part")
temporary.write_bytes(content)
temporary.replace(root / name)
PY
fi
for name in pytorch_model.bin config.json preprocessor_config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.json merges.txt; do
    download "$clip/$name" "$weights/$name"
done
if [[ ! -s "$data/media_audit.json" ]]; then
    echo 'Auditing the video archive and building the original MSR-VTT splits'
    "$python" -m A3.audit_msrvtt --root "$data" --workers "$workers" --stage media
fi
"$python" -m A3.audit_msrvtt --root "$data" --stage manifest
"$python" -m A3.compare_msrvtt_fusion verify-data "$data"

common=(--root "$data" --output-root "$runs" --clip-weights "$weights"
    --device cuda --amp --amp-dtype bfloat16 --seed 42 --frames 8 --captions 4 --workers "$workers"
    --cnn-frame-chunk 0 --eval-video-batch 16 --frame-cache "$runs/eval_rgb")
if [[ ! -s "$runs/gpu_probe.json" ]]; then
    "$python" -m A3.probe_clip_gpu --experiment M3-CLIP-learned "${common[@]}" --clip-fusion learned \
        --no-checkpointing --probe-output "$runs/gpu_probe.json"
fi
profile=$("$python" -c 'import json, sys; s=json.load(open(sys.argv[1]))["selected"]; print(s["batch_size"], "--checkpointing" if s["checkpointing"] else "--no-checkpointing")' "$runs/gpu_probe.json")
read -r batch_size checkpoint_flag <<< "$profile"
echo "CLIP ViT-B/32, eight frames, BF16 training, batch $batch_size, $checkpoint_flag"

train() {
    local name=$1
    shift
    local folder="$runs/$name/seed_42/full"
    if [[ -f "$folder/result.json" ]]; then
        echo "Reusing completed training at $folder"
        return
    fi
    local resume=()
    if [[ -f "$folder/config.json" ]]; then
        resume=(--resume)
    fi
    "$python" -m A3.train_msrvtt_e2e train --experiment "$name" "${common[@]}" \
        --batch-size "$batch_size" "$checkpoint_flag" --optimizer-diagnostics \
        "$@" "${resume[@]}"
}

initial_checkpoint=${A3_INIT_CHECKPOINT:-}
if [[ -z "$initial_checkpoint" ]]; then
    train CLIP-B32-FULL
    initial_checkpoint="$runs/CLIP-B32-FULL/seed_42/full/best.pt"
else
    echo 'Using the supplied mean CLIP checkpoint as the shared initialization'
    [[ -s "$initial_checkpoint" ]]
fi

for fusion in mean learned; do
    train "M3-CLIP-$fusion" --clip-init "$initial_checkpoint" --clip-fusion "$fusion" \
        --epochs 3 --min-epochs 3 --patience 0
done
for fusion in mean learned; do
    folder="$runs/M3-CLIP-$fusion/seed_42/full"
    if [[ ! -s "$folder/test_evaluation.json" ]]; then
        "$python" -m A3.train_msrvtt_e2e evaluate --root "$data" --checkpoint "$folder/best.pt" \
            --split test --device cuda --examples --output "$folder/test_evaluation.json"
    fi
done
"$python" -m A3.compare_msrvtt_fusion summarize "$runs"
echo "Complete. Results: $runs/ablation_summary.json"
