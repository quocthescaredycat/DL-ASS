# Shared setup for A3 A6000 runners. Source this file from the repository root.
export A3_NVIDIA_GPU
A3_NVIDIA_GPU=$(nvidia-smi -i "$gpu_index" --query-gpu=uuid --format=csv,noheader,nounits)
[[ "$A3_NVIDIA_GPU" =~ ^GPU-[0-9a-fA-F-]+$ ]]
export CUDA_VISIBLE_DEVICES="$A3_NVIDIA_GPU"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

data="$PWD/output/a3/msrvtt"
runtime="$PWD/output/a3/a6000_runtime"
runs="$data/$run_folder"
weights="$runtime/$weight_folder"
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
settings=$(runner_settings)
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
