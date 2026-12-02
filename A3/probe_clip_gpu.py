"""Select a physical contrastive batch using measured CLIP training steps on CUDA."""

import argparse
import gc
import time
from pathlib import Path

import torch

from .train_msrvtt_e2e import (
    PRESETS, PhaseTimes, build_model, build_optimizer, forward_batch, prepare_config, set_seed, training_options,
)
from .train_msrvtt_baselines import save_json

CANDIDATE_BATCHES = (8, 16, 24, 32, 48, 64, 96, 128, 192, 256)


def measure(model, optimizer, config, device, size, steps=2):
    frames, captions = config["frames"], config["captions"]
    videos = torch.arange(size, device=device)
    batch = {
        "video": torch.randint(0, 256, (size, frames, 224, 298, 3), dtype=torch.uint8, device=device),
        "input_ids": torch.randint(1, 49000, (size * captions, config["max_text_length"]), device=device),
        "attention_mask": torch.ones((size * captions, config["max_text_length"]), dtype=torch.bool, device=device),
        "video_rows": videos,
        "caption_clips": videos.repeat_interleave(captions),
    }
    batch["input_ids"][:, 0] = 49406
    batch["input_ids"][:, -1] = 49407
    timings = []
    for step in range(steps):
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        _, _, loss = forward_batch(model, batch, device, config, PhaseTimes(device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config["clip_grad"], error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        if step:
            timings.append(time.perf_counter() - start)
        del loss
    return {"batch_size": size, "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "clips_per_second": size * len(timings) / sum(timings)}


def probe(config):
    device = torch.device(config["device"])
    free, capacity = torch.cuda.mem_get_info(device)
    budget = int(min(capacity * 0.85, free * 0.90))
    model = build_model(config).to(device).train()
    optimizer, _ = build_optimizer(model, config, 1)
    for group in optimizer.param_groups:
        # Allocate real AdamW state without updating the pretrained parameters.
        group["lr"] = 0.0
    measured = []
    for checkpointing in (False, True):
        if checkpointing:
            model.clip.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            model.clip.gradient_checkpointing_disable()
        for size in CANDIDATE_BATCHES:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            try:
                result = measure(model, optimizer, config, device, size)
            except torch.cuda.OutOfMemoryError:
                result = {"batch_size": size, "out_of_memory": True}
            optimizer.zero_grad(set_to_none=True)
            gc.collect()
            result["checkpointing"] = checkpointing
            measured.append(result)
            print(f"A6000 probe {result}", flush=True)
            if result.get("peak_reserved_bytes", budget + 1) > budget:
                break

    candidates = [row for row in measured if row.get("peak_reserved_bytes", budget + 1) <= budget]
    if not candidates:
        raise RuntimeError("No measured batch fits the CUDA memory budget. Check free VRAM on the selected GPU.")
    best_speed = max(row["clips_per_second"] for row in candidates)
    # Prefer more in-batch negatives among configurations with comparable throughput.
    selected = max((row for row in candidates if row["clips_per_second"] >= 0.85 * best_speed),
                   key=lambda row: (row["batch_size"], row["clips_per_second"]))
    return {"gpu": torch.cuda.get_device_name(device), "free_bytes_at_start": free, "capacity_bytes": capacity,
            "budget_bytes": budget, "measurements": measured, "selected": selected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    training_options(parser, PRESETS["M3-CLIP-learned"])
    parser.add_argument("--probe-output", type=Path, required=True)
    args = parser.parse_args()
    if args.device != "cuda" or args.amp_dtype != "bfloat16" or not args.captions:
        parser.error("The A6000 probe requires CUDA, BF16, and a fixed positive caption budget")
    output = args.probe_output
    del args.probe_output
    config = prepare_config(args)
    set_seed(config["seed"], config["deterministic"], config["cpu_threads"])
    report = probe(config)
    save_json(output, report)
    print(f"A6000 selected {report['selected']}", flush=True)


if __name__ == "__main__":
    main()
