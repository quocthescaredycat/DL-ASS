"""Measure ViT-B/16 GPU candidates and select safe parallel input loading."""

import argparse
import gc
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .compare_msrvtt_fusion import MANIFEST_HASHES
from .msrvtt_e2e_data import ClipBatches, RetrievalData, inspect_dataset, make_loader
from .probe_clip_gpu import measure
from .train_msrvtt_baselines import save_json
from .train_msrvtt_e2e import CLIP_B16_PRESET, build_model, build_optimizer, prepare_config, set_seed, training_options


def profile_gpu(config, steps):
    device = torch.device(config["device"])
    free, total = torch.cuda.mem_get_info(device)
    budget = int(min(total * 0.85, free * 0.90))
    model = build_model(config).to(device).train()
    optimizer, _ = build_optimizer(model, config, 1)
    for group in optimizer.param_groups:
        group["lr"] = 0.0
    torch.set_float32_matmul_precision("high")
    measurements = []

    def attempt(frames, batch, checkpointing):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        row = {"frames": frames, "batch_size": batch, "checkpointing": checkpointing}
        try:
            candidate = {**config, "frames": frames}
            row.update(measure(model, optimizer, candidate, device, batch))
            if row["peak_reserved_bytes"] <= budget:
                row.update(measure(model, optimizer, candidate, device, batch, steps=steps))
                row["optimizer_steps"] = steps
        except torch.cuda.OutOfMemoryError:
            row["out_of_memory"] = True
        finally:
            optimizer.zero_grad(set_to_none=True)
        gc.collect()
        measurements.append(row)
        print(f"B/16 GPU pilot {row}", flush=True)

    def feasible():
        return [row for row in measurements if row.get("optimizer_steps") == steps
                and row["peak_reserved_bytes"] <= budget and not row.get("out_of_memory")]

    for frames in (8, 16):
        for batch in (32, 64, 128):
            attempt(frames, batch, False)
    if not any(row["frames"] == 16 for row in feasible()):
        model.clip.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        for batch in (32, 16, 8):
            attempt(16, batch, True)
            if any(row["frames"] == 16 for row in feasible()):
                break
        if not feasible():
            for batch in (32, 16, 8):
                attempt(8, batch, True)
                if feasible():
                    break
    candidates = feasible()
    if not candidates:
        raise RuntimeError("No B/16 pilot completed inside the CUDA memory budget")
    frames = max(row["frames"] for row in candidates)
    candidates = [row for row in candidates if row["frames"] == frames]
    fastest = max(row["clips_per_second"] for row in candidates)
    selected = max((row for row in candidates if row["clips_per_second"] >= 0.85 * fastest),
                   key=lambda row: (row["batch_size"], row["clips_per_second"]))
    return {"gpu": torch.cuda.get_device_name(device), "memory_budget_bytes": budget,
            "measurements": measurements, "selected": selected}


def available_host_memory():
    available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    limit = Path("/sys/fs/cgroup/memory.max")
    usage = limit.with_name("memory.current")
    if limit.is_file() and usage.is_file():
        bound = limit.read_text().strip()
        if bound != "max":
            available = min(available, int(bound) - int(usage.read_text()))
    return available


def profile_loader(config, selection, explicit_workers):
    config = {**config, "frames": selection["frames"], "batch_size": selection["batch_size"]}
    manifests, hashes = inspect_dataset(Path(config["root"]))
    if hashes != MANIFEST_HASHES:
        raise ValueError("Cannot profile against different MSR-VTT manifests")
    data = RetrievalData(config, "train", manifests, hashes)
    size = config["batch_size"]
    rows = np.arange(min(len(data), size * 4))
    sampler = ClipBatches(rows, size, config["seed"])
    candidates = (explicit_workers,) if explicit_workers is not None else (0, 4, 8, 16)
    shm = os.statvfs("/dev/shm")
    shared_budget = 0.80 * shm.f_bavail * shm.f_frsize
    host_budget = 0.50 * available_host_memory()
    batch_bytes = size * config["frames"] * 224 * 298 * 3
    cpus = len(os.sched_getaffinity(0))

    def populate_cache(row):
        data[(int(row), 0)]

    with ThreadPoolExecutor(max_workers=min(cpus, 8)) as pool:
        for _ in pool.map(populate_cache, rows):
            pass
    measurements = []
    for workers in candidates:
        row = {"workers": workers}
        if workers and (workers > cpus or
                        (workers * 2 + 2) * batch_bytes > min(shared_budget, host_budget)):
            row["skipped"] = "CPU, shared-memory or host-memory budget"
        else:
            loader = None
            try:
                loader = make_loader(data, sampler, workers, True)
                for _ in loader:
                    pass
                started = time.perf_counter()
                for _ in loader:
                    pass
                row["cached_clips_per_second"] = len(rows) / (time.perf_counter() - started)
            except (OSError, RuntimeError) as exc:
                if not workers:
                    raise
                row["error"] = str(exc)
            finally:
                del loader
        measurements.append(row)
        print(f"B/16 loader pilot {row}", flush=True)
    viable = [row for row in measurements if "cached_clips_per_second" in row]
    if not viable:
        raise RuntimeError("Requested workers could not run. Use a smaller A3_B16_WORKERS value.")
    fastest = max(row["cached_clips_per_second"] for row in viable)
    near_fastest = [row["workers"] for row in viable if row["cached_clips_per_second"] >= 0.90 * fastest]
    workers = min(near_fastest, key=lambda count: (abs(count - 8), count))
    return {"measurements": measurements, "selected_workers": workers, "cached_clips": len(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    training_options(parser, {**CLIP_B16_PRESET, "clip_fusion": "learned"})
    parser.add_argument("--profile-output", type=Path, required=True)
    parser.add_argument("--profile-steps", type=int, default=50)
    parser.add_argument("--profile-workers", type=int)
    args = parser.parse_args()
    output, steps, workers = args.profile_output, args.profile_steps, args.profile_workers
    if steps < 2 or (workers is not None and workers < 0):
        parser.error("Use at least two optimizer steps and nonnegative worker counts")
    del args.profile_output, args.profile_steps, args.profile_workers
    config = prepare_config(args)
    set_seed(config["seed"], config["deterministic"], config["cpu_threads"])
    report = profile_gpu(config, steps)
    report["loader"] = profile_loader(config, report["selected"], workers)
    save_json(output, report)


if __name__ == "__main__":
    main()
