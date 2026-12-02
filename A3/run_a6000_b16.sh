#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

if [[ ${1:-} == --help ]]; then
    echo 'Usage: bash A3/run_a6000_b16.sh [physical GPU index, default 1]'
    echo 'Profiles native OpenAI CLIP ViT-B/16, then evaluates zero-shot and fine-tunes mean and residual fusion arms.'
    echo 'Optional: A3_B16_PROFILE_STEPS=50 A3_B16_WORKERS=8 A3_B16_SEED=42'
    echo 'Rerun with the same settings to resume.'
    exit 0
fi
if [[ $(uname -s) != Linux || $# -gt 1 || ! ${1:-1} =~ ^[0-9]+$ ]]; then
    echo 'Run on Linux with a single physical NVIDIA GPU index. See --help.' >&2
    exit 2
fi

gpu_index=${1:-1}
seed=${A3_B16_SEED:-42}
steps=${A3_B16_PROFILE_STEPS:-50}
loader_workers=${A3_B16_WORKERS:-}
if [[ ! $seed =~ ^(0|[1-9][0-9]*)$ || ! $steps =~ ^[1-9][0-9]*$ || $steps -lt 2 ||
      ( -n $loader_workers && ! $loader_workers =~ ^[0-9]+$ ) ]]; then
    echo 'Use a nonnegative seed and worker count, and at least two profiling steps.' >&2
    exit 2
fi
run_folder="m3_clip_a6000_b16/seed_$seed"
weight_folder=clip-vit-base-patch16
clip=https://huggingface.co/openai/clip-vit-base-patch16/resolve/57c216476eefef5ab752ec549e440a49ae4ae5f3
workers=8
runner_settings() {
    printf 'gpu=%s\nseed=%s\nprofile_steps=%s\nloader_workers=%s' "$A3_NVIDIA_GPU" "$seed" "$steps" "${loader_workers:-auto}"
}
source A3/a6000_setup.sh

common=(--root "$data" --output-root "$runs" --clip-weights "$weights"
    --clip-backbone b16 --device cuda --seed "$seed" --captions 4
    --cnn-frame-chunk 0 --eval-video-batch 4 --frame-cache "$runs/eval_rgb")
if [[ ! -s "$runs/hardware_profile.json" ]]; then
    worker_option=()
    if [[ -n $loader_workers ]]; then
        worker_option=(--profile-workers "$loader_workers")
    fi
    "$python" -m A3.profile_clip_b16 "${common[@]}" --profile-steps "$steps" \
        "${worker_option[@]}" --profile-output "$runs/hardware_profile.json"
fi
profile=$("$python" -c 'import json, sys; p=json.load(open(sys.argv[1])); s=p["selected"]; print(s["frames"], s["batch_size"], "--checkpointing" if s["checkpointing"] else "--no-checkpointing", p["loader"]["selected_workers"])' "$runs/hardware_profile.json")
read -r frames batch_size checkpoint_flag workers <<< "$profile"
echo "CLIP ViT-B/16, $frames frames, BF16 training, batch $batch_size, $checkpoint_flag, workers $workers"

zero_shot() {
    local count=$1 output="$runs/zero_shot_${1}f.json"
    if [[ ! -s $output ]]; then
        "$python" -m A3.train_msrvtt_e2e zero-shot-clip "${common[@]}" \
            --experiment CLIP-B16-zero-shot --frames "$count" --workers "$workers" \
            --no-amp --amp-dtype float16 --output "$output"
    fi
}

zero_shot 8
if [[ $frames != 8 ]]; then
    zero_shot "$frames"
fi
for fusion in mean learned; do
    name="CLIP-B16-$fusion"
    folder="$runs/$name/seed_$seed/full"
    if [[ ! -s "$folder/result.json" ]]; then
        resume=()
        if [[ -f "$folder/config.json" ]]; then
            resume=(--resume)
        fi
        "$python" -m A3.train_msrvtt_e2e train --experiment "$name" "${common[@]}" \
            --frames "$frames" --batch-size "$batch_size" --workers "$workers" "$checkpoint_flag" \
            --optimizer-diagnostics "${resume[@]}"
    fi
    if [[ ! -s "$folder/test_evaluation.json" ]]; then
        "$python" -m A3.train_msrvtt_e2e evaluate --root "$data" --checkpoint "$folder/best.pt" \
            --split test --device cuda --examples --output "$folder/test_evaluation.json"
    fi
done
"$python" -m A3.compare_msrvtt_fusion summarize-b16 "$runs"
echo "Complete. Results: $runs/ablation_summary.json"
