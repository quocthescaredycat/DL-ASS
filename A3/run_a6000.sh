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
run_folder=m3_clip_a6000_tuned
weight_folder=clip-vit-base-patch32
clip=https://huggingface.co/openai/clip-vit-base-patch32/resolve/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268
workers=${A3_WORKERS:-4}
runner_settings() {
    printf 'gpu=%s\nworkers=%s\ninitial_checkpoint=%s' "$A3_NVIDIA_GPU" "$workers" "${A3_INIT_CHECKPOINT:-rebuild}"
}
source A3/a6000_setup.sh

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
