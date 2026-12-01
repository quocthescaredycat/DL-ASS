"""Train, resume, and evaluate raw-input MSR-VTT retrieval experiments."""

import argparse
import json
import math
import os
import platform
import random
import re
import shutil
import subprocess
import time
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from .extract_msrvtt_features import TEXT_LIMIT, TEXT_MODEL, TEXT_REVISION, sha256
from .msrvtt_clip import (
    CLIP_B16_MODEL,
    CLIP_B16_REVISION,
    CLIP_B16_WEIGHTS_SHA256,
    CLIP_MODEL,
    CLIP_REVISION,
    CLIP_TEXT_LIMIT,
    CLIP_WEIGHTS_SHA256,
    CLIPRetrieval,
)
from .msrvtt_e2e import TEXT_ENCODERS, VIDEO_ENCODERS, RetrievalModel
from .msrvtt_e2e_data import (
    ClipBatches,
    RetrievalData,
    check_feature_report,
    inspect_dataset,
    make_loader,
)
from .msrvtt_e2e_eval import build_gallery_loader, evaluate, move_inputs
from .train_msrvtt_baselines import DATA, peak_memory, save_json

TASKS = ("video-only", "text-only", "multimodal", "attention")
MODES = ("frozen", "partial", "full", "scratch")
FROZEN = {"mode": "frozen", "cached_features": True, "batch_size": 128, "amp": False,
          "projection": "linear", "epochs": 20, "patience": 0, "schedule": "constant", "clip_grad": 0}
PRESETS = {
    "B1": {**FROZEN, "captions": 1},
    "B2": {**FROZEN, "captions": 4},
    "B3": {**FROZEN, "captions": 4, "projection": "mlp"},
    "B4": {**FROZEN, "captions": 4, "projection": "mlp", "epochs": 30},
    "B5": {"mode": "partial"},
    "B6": {"mode": "full"},
    "B7": {"mode": "full", "frames": 16},
    "B8": {"model": "attention", "mode": "full"},
    "B9": {"model": "attention", "mode": "full", "attention": "uniform"},
    "FROZEN-MATCH": {"mode": "frozen"},
    "M2-VIDEO": {"model": "video-only"},
    "M2-TEXT": {"model": "text-only"},
    "CLIP-B32-FULL": {
        "batch_size": 24, "epochs": 5, "min_epochs": 3, "patience": 2,
        "cnn_lr": 1e-6, "text_lr": 1e-6, "projection_lr": 1e-5,
        "weight_decay": 0.01, "exclude_bias_norm_decay": True, "eval_video_batch": 4,
        "max_text_length": CLIP_TEXT_LIMIT, "multi_positive_infonce": True,
        "save_epoch_checkpoints": True, "save_every": 64, "checkpointing": True, "amp": False,
    },
}
for fusion in ("mean", "learned"):
    PRESETS[f"M3-CLIP-{fusion}"] = PRESETS["CLIP-B32-FULL"]
CLIP_B16_PRESET = {
    **PRESETS["CLIP-B32-FULL"], "clip_backbone": "b16", "frames": 16, "batch_size": 128,
    "epochs": 15, "min_epochs": 5, "patience": 4, "cnn_lr": 1e-5, "text_lr": 5e-6,
    "projection_lr": 1e-5, "clip_fusion_lr": 1e-4, "workers": 8,
    "amp": True, "amp_dtype": "bfloat16", "checkpointing": False,
}
for fusion in ("mean", "learned"):
    PRESETS[f"CLIP-B16-{fusion}"] = {**CLIP_B16_PRESET, "clip_fusion": fusion}


class PhaseTimes:
    def __init__(self, device):
        self.device = device
        self.elapsed = defaultdict(float)
        self.events = []

    @contextmanager
    def phase(self, name):
        if self.device.type == "cuda":
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            yield
            end.record()
            self.events.append((name, start, end))
        else:
            start = time.perf_counter()
            yield
            self.elapsed[name] += time.perf_counter() - start

    def flush(self):
        if self.events:
            self.events[-1][2].synchronize()
            for name, start, end in self.events:
                self.elapsed[name] += start.elapsed_time(end) / 1000
            self.events.clear()
        return dict(self.elapsed)


def set_seed(seed, deterministic, cpu_threads):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(cpu_threads)
    torch.use_deterministic_algorithms(deterministic)


def build_optimizer(model, config, batches):
    roles = model.parameters_by_role()
    no_decay = set()
    if config.get("exclude_bias_norm_decay"):
        for module in model.modules():
            if isinstance(module, (torch.nn.BatchNorm2d, torch.nn.LayerNorm)):
                no_decay.update(id(parameter) for parameter in module.parameters(recurse=False))
            if isinstance(getattr(module, "bias", None), torch.nn.Parameter):
                no_decay.add(id(module.bias))
        if model.logit_scale is not None:
            no_decay.add(id(model.logit_scale))
    groups = []
    rates = {"cnn": config["cnn_lr"], "transformer": config["text_lr"],
             "projection": config["projection_lr"]}
    if "fusion" in roles:
        rates["fusion"] = config["clip_fusion_lr"]
    for role, lr in rates.items():
        params = [param for param in roles[role] if param.requires_grad or config["progressive"]]
        decay_params = [parameter for parameter in params if id(parameter) not in no_decay]
        no_decay_params = [parameter for parameter in params if id(parameter) in no_decay]
        if decay_params:
            groups.append({"name": role, "params": decay_params, "lr": lr})
        if no_decay_params:
            groups.append({"name": f"{role}_no_decay", "params": no_decay_params, "lr": lr, "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(groups, weight_decay=config["weight_decay"], betas=(0.9, 0.999), eps=1e-8,
                                  foreach=False, fused=bool(config.get("clip_weights") and config["device"] == "cuda"))
    schedule_epochs = config["epochs"] - config.get("extension", {}).get("completed_epochs", 0)
    total = math.ceil(batches / config["accumulation"]) * schedule_epochs
    warmup = min(math.ceil(total * config["warmup_fraction"]), max(total - 1, 0))

    def multiplier(step):
        if config["schedule"] == "constant":
            return 1.0
        if step < warmup:
            return (step + 1) / warmup
        progress = min((step - warmup) / max(total - warmup - 1, 1), 1.0)
        floor = config.get("min_lr_ratio", 0.05)
        return floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def parameter_counts(model):
    counts = {role: {"total": sum(p.numel() for p in params),
                     "trainable": sum(p.numel() for p in params if p.requires_grad)}
              for role, params in model.parameters_by_role().items()}
    return {**counts, "total": sum(row["total"] for row in counts.values()),
            "trainable": sum(row["trainable"] for row in counts.values())}


def epoch_weight_diagnostics(model, initial):
    updates = {}
    for role, parameters in model.parameters_by_role().items():
        updates[role] = math.sqrt(sum(
            (parameter.detach().cpu() - initial[id(parameter)]).norm().item() ** 2
            for parameter in parameters if id(parameter) in initial))
    batch_norm = [module for module in model.modules() if isinstance(module, torch.nn.BatchNorm2d)]
    if not batch_norm:
        return {"weight_update_l2": updates}
    means = torch.cat([module.running_mean for module in batch_norm])
    variances = torch.cat([module.running_var for module in batch_norm])
    return {"weight_update_l2": updates, "batchnorm_running_stats": {
        "finite": bool(means.isfinite().all() & variances.isfinite().all()),
        "max_abs_mean": means.abs().max().item(), "min_variance": variances.min().item(),
        "max_variance": variances.max().item(),
    }}


def probe_before(model):
    return {name: param.detach().to("cpu", copy=True) for name, param in model.probes().items()}


def probe_gradients(model):
    return {name: {"trainable": param.requires_grad, "gradient_present": param.grad is not None,
                   "gradient_finite": bool(param.grad.isfinite().all()) if param.grad is not None else None,
                   "gradient_norm": float(param.grad.float().norm()) if param.grad is not None else None}
            for name, param in model.probes().items()}


def probe_changes(model, before, evidence):
    for name, param in model.probes().items():
        delta = (param.detach().cpu() - before[name]).abs().max().item()
        result = evidence[name]
        result["max_abs_weight_change"] = delta
        if result["trainable"]:
            if not result["gradient_finite"] or not result["gradient_norm"] or delta == 0:
                raise AssertionError(f"Expected finite gradient and optimizer update for {name}: {result}")
        elif result["gradient_present"] or delta != 0:
            raise AssertionError(f"Frozen parameter changed for {name}: {result}")
    return evidence


def forward_batch(model, batch, device, config, timing):
    with timing.phase("transfer_seconds"):
        gpu = move_inputs(batch, device)
    with timing.phase("preprocess_seconds"):
        gpu["pixels"] = model.prepare_video(gpu)
    with timing.phase("forward_seconds"):
        dtype = torch.bfloat16 if config.get("amp_dtype") == "bfloat16" else torch.float16
        with torch.autocast(device.type, enabled=config["amp"], dtype=dtype):
            scores, mask = model(gpu)
        loss = model.retrieval_loss(scores, mask)
    return scores, mask, loss


def measured_gpu_samples(directory):
    name = shutil.which("nvidia-smi")
    if not name:
        return None
    stream = (directory / "gpu.csv").open("a", encoding="utf-8")
    try:
        # Whole-device statistics also include other applications on the selected card.
        gpu = os.environ.get("A3_NVIDIA_GPU")
        return subprocess.Popen([name, "--query-gpu=timestamp,utilization.gpu,memory.used,power.draw",
                                 "--format=csv,noheader,nounits", "-l", "2", *(["-i", gpu] if gpu else [])],
                                stdout=stream, stderr=subprocess.DEVNULL,
                                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    finally:
        stream.close()


def atomic_checkpoint(target, state):
    temporary = target.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(target)


def point_to_checkpoint(target, snapshot):
    temporary = target.with_suffix(".link")
    temporary.unlink(missing_ok=True)
    os.link(snapshot, temporary)
    temporary.replace(target)


def prune_clip_snapshots(directory, best_epoch, current_epoch):
    keep = {f"epoch_{epoch:02d}.pt" for epoch in (0, best_epoch, current_epoch)}
    for snapshot in directory.glob("epoch_*.pt"):
        if snapshot.name not in keep:
            snapshot.unlink()


def eligible_for_stop(config, completed, best_epoch):
    earliest_stop = max(best_epoch, sum(config["progressive"] or ()))
    return (config["patience"] > 0 and completed >= config.get("min_epochs", 1)
            and completed - earliest_stop >= config["patience"])


def optimizer_evidence(model, optimizer):
    evidence = {}
    for group in optimizer.param_groups:
        params = group["params"]
        evidence[group["name"]] = {
            "tensors_with_gradients": sum(param.grad is not None for param in params),
            "tensors_with_adamw_step": sum(float(optimizer.state[param].get("step", 0)) == 1 for param in params),
            "optimizer_tensors": len(params),
        }
        if model.stage == "full" and not all(value == len(params) for value in evidence[group["name"]].values()):
            raise AssertionError(f"Missing full-stage gradients or AdamW updates: {evidence}")
    return evidence


def collect_gpu_window(directory, start, end, progress):
    path = directory / "gpu.csv"
    if not path.exists():
        return
    since, until = (stamp.strftime("%Y/%m/%d %H:%M:%S.%f")[:23] for stamp in (start, end))
    with path.open(encoding="ascii") as stream:
        for line in stream:
            fields = line.split(",")
            timestamp = fields[0].strip()
            if len(fields) < 4 or not since <= timestamp < until or not fields[1].strip().isdigit():
                continue
            utilization = int(fields[1])
            progress["samples"] += 1
            progress["total_percent"] += utilization
            progress["max_percent"] = max(progress["max_percent"], utilization)


def stage_for(config, epoch):
    if config["progressive"]:
        frozen, partial = config["progressive"]
        if epoch < frozen:
            return "frozen"
        if epoch < frozen + partial:
            return "partial"
    return config["mode"]


def capture_rng(device):
    name, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            "python": random.getstate(), "numpy": (name, keys.tolist(), position, has_gauss, cached_gaussian)}


def restore_rng(state, device):
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)
    if "python" in state:
        random.setstate(state["python"])
        name, keys, position, has_gauss, cached_gaussian = state["numpy"]
        np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached_gaussian))


def training_epoch(model, loader, optimizer, scheduler, scaler, config, device, state, save):
    record = state["current"]
    prior_batches = record["batches"]
    metrics = torch.zeros(5, device=device, dtype=torch.float64)
    times = PhaseTimes(device)
    epoch_begin = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    remaining = len(loader) - prior_batches
    loader.batch_sampler.start_batch = prior_batches
    iterator = iter(loader)
    if not remaining:
        return record
    consecutive_skips = 0
    begin = time.perf_counter()
    for index, batch in enumerate(iterator):
        record["loader_wait_seconds"] += time.perf_counter() - begin
        record["decode_worker_seconds"] += batch["decode_worker_seconds"]
        record["collate_worker_seconds"] += batch["collate_worker_seconds"]
        window = min(config["accumulation"], remaining - index // config["accumulation"] * config["accumulation"])
        scores, mask, loss = forward_batch(model, batch, device, config, times)
        with times.phase("backward_seconds"):
            scaler.scale(loss / window).backward()
        record["batches"] += 1
        seen_captions = batch["caption_rows"].tolist()
        state["captions_seen"].update(seen_captions)
        state["videos_seen"].update(batch["video_rows"].tolist())
        state["caption_exposures"] += len(seen_captions)
        with torch.no_grad():
            max_k = min(10, scores.shape[0])
            ordered = scores.detach().T.argsort(descending=True, stable=True)[:, :max_k]
            matches = mask.T.gather(1, ordered)
            metrics[0] += loss.detach()
            metrics[1] += scores.shape[1]
            for offset, k in enumerate((1, 5, 10), 2):
                metrics[offset] += matches[:, :k].any(1).sum()
        if (index + 1) % config["accumulation"] == 0 or index + 1 == remaining:
            needs_probe = model.stage not in state["encoder_update_checks"]
            before = probe_before(model) if needs_probe else None
            with times.phase("optimizer_seconds"):
                scaler.unscale_(optimizer)
                evidence = probe_gradients(model) if needs_probe else None
                if config["clip_grad"]:
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["clip_grad"],
                                                              error_if_nonfinite=not scaler.is_enabled())
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                updated = scaler.get_scale() >= previous_scale
                if updated:
                    if config.get("clip_weights"):
                        with torch.no_grad():
                            model.logit_scale.clamp_(max=math.log(100))
                    learning_rates = {group["name"]: group["lr"] for group in optimizer.param_groups}
                    record.setdefault("first_update_learning_rates", learning_rates)
                    record["last_update_learning_rates"] = learning_rates
                    scheduler.step()
                    state["optimizer_updates"] += 1
                    consecutive_skips = 0
                    if needs_probe and config.get("save_epoch_checkpoints") and state["optimizer_updates"] == 1:
                        state["optimizer_parameter_checks"] = optimizer_evidence(model, optimizer)
                else:
                    state["amp_skipped_updates"] += 1
                    consecutive_skips += 1
                optimizer.zero_grad(set_to_none=True)
            if config.get("optimizer_diagnostics"):
                stats = record.setdefault("gradient_norm_before_clip", {"count": 0, "sum": 0.0, "max": 0.0,
                                                                        "nonfinite": 0})
                norm = float(grad_norm)
                if math.isfinite(norm):
                    stats["count"] += 1
                    stats["sum"] += norm
                    stats["max"] = max(stats["max"], norm)
                    stats["mean"] = stats["sum"] / stats["count"]
                else:
                    stats["nonfinite"] += 1
                record["amp_skipped_updates"] = record.get("amp_skipped_updates", 0) + int(not updated)
            if consecutive_skips == 16:
                raise RuntimeError(f"FP16 skipped 16 successive updates at batch {record['batches']}; "
                                   f"loss={loss.detach().item()}, scaler={scaler.get_scale()}")
            if needs_probe and updated:
                state["encoder_update_checks"][model.stage] = probe_changes(model, before, evidence)
            if config["save_every"] and updated and state["optimizer_updates"] % config["save_every"] == 0:
                collect_epoch_progress(record, times, metrics, epoch_begin)
                save()
                print(f"{config['experiment']} epoch {state['epoch'] + 1}: "
                      f"checkpointed batch {record['batches']}/{len(loader)}, "
                      f"{state['optimizer_updates']} optimizer updates", flush=True)
                epoch_begin = time.perf_counter()
        if len(times.events) > 256:
            times.flush()
        begin = time.perf_counter()
    collect_epoch_progress(record, times, metrics, epoch_begin)
    return record


def collect_epoch_progress(record, times, metrics, started):
    for name, seconds in times.flush().items():
        record[name] = record.get(name, 0.0) + seconds
    times.elapsed.clear()
    for index, value in enumerate(metrics.tolist()):
        record["metric_sums"][index] += value
    metrics.zero_()
    record["train_wall_seconds"] += time.perf_counter() - started


def new_progress():
    return {"batches": 0, "metric_sums": [0.0] * 5, "train_wall_seconds": 0.0,
            "loader_wait_seconds": 0.0, "decode_worker_seconds": 0.0, "collate_worker_seconds": 0.0}


def make_result(state, data, config, model):
    return {
        "status": "complete", "selected_epoch": state["best_epoch"], "epochs_completed": len(state["history"]),
        "selected_validation": (state["history"][state["best_epoch"] - 1]["validation"] if state["best_epoch"]
                                else state["epoch_zero_validation"]),
        "caption_coverage": coverage(state, data), "optimizer_updates": state["optimizer_updates"],
        "amp_skipped_updates": state["amp_skipped_updates"], "training_batches": sum(row["batches"] for row in state["history"]),
        "parameter_counts_at_end": parameter_counts(model), "encoder_update_checks": state["encoder_update_checks"],
        "optimizer_parameter_checks": state.get("optimizer_parameter_checks"),
        "wall_seconds": state["elapsed_seconds"], "peak_vram": state["peak_vram"],
        "eval_protocol": protocol(config),
    }


def coverage(state, data):
    count = len(state["captions_seen"])
    return {"unique_captions": count, "caption_exposures": state["caption_exposures"],
            "retained_train_captions": len(data.captions), "percent": 100 * count / len(data.captions),
            "unique_videos": len(state["videos_seen"]), "retained_train_videos": len(data)}


def protocol(config):
    from .train_msrvtt_baselines import PROTOCOLS

    if config.get("clip_weights"):
        frames = str(config["frames"]) if config.get("patch_size") == 16 else "eight"
        if config.get("clip_fusion") == "learned":
            return f"All captions to full B0 gallery; {frames} uniform CLIP frames, caption-conditioned residual frame scores"
        return f"All captions to full B0 gallery; {frames} uniform CLIP frames, mean of unit embeddings, cosine ranking"
    task = config["model"]
    if task == "video-only":
        return f"First {config['frames'] // 2} sampled frames to last {config['frames'] // 2}; full B0 gallery"
    if task == "attention":
        return "All captions to full B0 video gallery; learned pair-specific or uniform frame pooling"
    if task == "multimodal":
        return f"All captions to {config['frames']}-frame mean-pooled video; full B0 gallery"
    return PROTOCOLS[task]


def load_frozen_projections(model, config):
    source = config["init_frozen_projections"]
    path = Path(source["path"])
    if sha256(path) != source["sha256"]:
        raise ValueError("The projection checkpoint changed after configuration")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if config["model"] == "text-only":
        original = json.loads((path.parent / "config.json").read_text(encoding="utf-8"))
        report_path = Path(config["root"]) / "feature_cache/full/report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        text = config["pretraining"]["text"]
        if (checkpoint["baseline"] != "text-only" or original["baseline"] != "text-only"
                or original["embedding_dim"] != config["embedding_dim"]
                or original["cache_report_sha256"] != sha256(report_path)
                or report["source_csv_sha256"] != config["manifest_sha256"]
                or (report["recipe"]["text_model"], report["recipe"]["text_revision"])
                != (text["model"], text["revision"])):
            raise ValueError("Projection initialization requires a compatible B0 text-only checkpoint")
        model.text_head.load_state_dict({
            key.removeprefix("query_projection."): value
            for key, value in checkpoint["state_dict"].items()
        })
        return
    original = checkpoint["config"]
    matching_fields = ("model", "frames", "image_size", "projection", "embedding_dim", "hidden_dim",
                       "pretraining", "manifest_sha256")
    if original["mode"] != "frozen" or not original["feature_cache"] or any(
            original[field] != config[field] for field in matching_fields):
        raise ValueError("Projection initialization requires a compatible cached frozen checkpoint")
    heads = {name for name in model.state_dict() if name.startswith(("visual_head.", "text_head."))}
    if checkpoint["model"].keys() != heads:
        raise ValueError("The checkpoint must contain exactly the target projection heads")
    for name in ("visual_head", "text_head"):
        prefix = name + "."
        parameters = {key.removeprefix(prefix): value for key, value in checkpoint["model"].items()
                      if key.startswith(prefix)}
        getattr(model, name).load_state_dict(parameters)


def extend_completed_run(config, epoch_directory):
    extension = config["extension"]
    source = Path(extension["path"])
    original = json.loads((source / "config.json").read_text(encoding="utf-8"))
    changes = {"experiment", "output_root", "token_cache", "epochs", "patience", "min_epochs", "source_sha256",
               "extension"}
    if {key: value for key, value in original.items() if key not in changes} != {
            key: value for key, value in config.items() if key not in changes}:
        raise ValueError("An extension must keep the original model, training settings and dataset")
    for epoch in range(1, extension["completed_epochs"] + 1):
        name = f"epoch_{epoch:02d}.pt"
        snapshot = source / "checkpoints" / name
        target = epoch_directory / name
        if not target.exists():
            os.link(snapshot, target)
        elif not target.samefile(snapshot):
            raise ValueError(f"Conflicting source snapshot: {target}")
    return epoch_directory / f"epoch_{extension['completed_epochs']:02d}.pt"


def build_model(config, *, pretrained=True):
    if config.get("clip_weights"):
        return CLIPRetrieval(config, pretrained=pretrained)
    return RetrievalModel(config, pretrained=pretrained)


def train(config, directory, manifests, hashes, resume=False):
    device = torch.device(config["device"])
    started = time.perf_counter()
    directory.mkdir(parents=True, exist_ok=resume)
    if resume and json.loads((directory / "config.json").read_text(encoding="utf-8")) != config:
        raise ValueError("Resume requires the original run configuration")
    if resume and (directory / "result.json").exists():
        raise ValueError("The experiment is already complete")
    save_json(directory / "config.json", config)
    data = RetrievalData(config, "train", manifests, hashes)
    validation = RetrievalData(config, "val", manifests, hashes)
    train_rows = np.arange(len(data))
    sampler = ClipBatches(train_rows, config["batch_size"], config["seed"])
    loader = make_loader(data, sampler, 0 if data.cached or data.task == "text-only" else config["workers"],
                         device.type == "cuda")
    val_loader = build_gallery_loader(validation, config, device)
    has_recovery = resume and (
        (directory / "last.pt").exists() or (directory / "best.pt").exists()
        or any((directory / "checkpoints").glob("epoch_*.pt")))
    initialization = config.get("clip_init")
    model = build_model(config, pretrained=not (has_recovery or initialization))
    if initialization and not has_recovery:
        source = Path(initialization["path"])
        if sha256(source) != initialization["sha256"]:
            raise ValueError("CLIP initialization checkpoint changed")
        warm_start = torch.load(source, map_location="cpu", weights_only=True)
        previous = warm_start["config"]
        if (previous.get("manifest_sha256") != hashes
                or previous.get("clip_weights", {}).get("input_sha256") != config["clip_weights"]["input_sha256"]
                or previous.get("clip_fusion", "mean") != "mean"
                or previous.get("frames") != config["frames"]):
            raise ValueError("Expected a mean CLIP checkpoint with the same manifests, weights and frame count")
        model.clip.load_state_dict({key.removeprefix("clip."): value for key, value in warm_start["model"].items()})
        del warm_start
    model.to(device)
    optimizer, scheduler = build_optimizer(model, config, len(loader))
    scaler = torch.amp.GradScaler(device.type, enabled=config["amp"] and config.get("amp_dtype") != "bfloat16",
                                  init_scale=1024)
    save_json(directory / "dataset.json", {"manifests": hashes, "training_tokens": data.token_info,
                                           "validation_tokens": validation.token_info,
                                           "training_videos": len(data), "training_captions": len(data.captions),
                                           "validation_videos": len(validation), "validation_captions": len(validation.captions)})
    state = {"epoch": 0, "history": [], "current": new_progress(), "optimizer_updates": 0,
             "amp_skipped_updates": 0, "best_epoch": 0, "best_hits": -1, "captions_seen": set(),
             "videos_seen": set(), "caption_exposures": 0, "encoder_update_checks": {},
             "elapsed_seconds": 0.0, "peak_vram": None}
    checkpoint = directory / "last.pt"
    best_checkpoint = directory / "best.pt"
    snapshots = config.get("save_epoch_checkpoints", False)
    epoch_directory = directory / "checkpoints"
    if snapshots:
        epoch_directory.mkdir(exist_ok=True)
    candidates = [checkpoint, best_checkpoint, *sorted(epoch_directory.glob("epoch_*.pt"))]
    recovery = max((path for path in candidates if path.exists()), key=lambda path: path.stat().st_mtime_ns,
                   default=checkpoint) if resume else checkpoint
    extension = config.get("extension")
    restart_schedule = extension and (
        not recovery.exists() or recovery.name in {
            f"epoch_{epoch:02d}.pt" for epoch in range(1, extension["completed_epochs"] + 1)
        })
    if restart_schedule:
        recovery = extend_completed_run(config, epoch_directory)
        if sha256(recovery) != extension["last_sha256"]:
            raise ValueError("The final source checkpoint changed after configuration")
    if (resume or restart_schedule) and recovery.exists():
        saved = torch.load(recovery, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        if restart_schedule:
            for group, lr in zip(optimizer.param_groups, scheduler.get_last_lr()):
                group["lr"] = lr
        else:
            scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        state = saved["progress"]
        state["captions_seen"] = set(state["captions_seen"])
        state["videos_seen"] = set(state["videos_seen"])
        restore_rng(saved["rng"], device)
        del saved
    elif config.get("init_frozen_projections"):
        load_frozen_projections(model, config)
        if not (directory / "initial_validation.json").exists():
            initial_val, _ = evaluate(model, validation, val_loader, config, device)
            save_json(directory / "initial_validation.json", initial_val)
    initial_wall = state["elapsed_seconds"]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    gpu_window_start = None

    def capture_resources(record):
        nonlocal gpu_window_start
        peak = peak_memory(device)
        if peak:
            previous = record.get("peak_vram", peak)
            record["peak_vram"] = {key: max(value, previous[key]) for key, value in peak.items()}
        if gpu_window_start is not None:
            end = datetime.now()
            samples = record.setdefault("gpu_utilization", {"samples": 0, "total_percent": 0, "max_percent": 0})
            collect_gpu_window(directory, gpu_window_start, end, samples)
            samples["mean_percent"] = samples["total_percent"] / samples["samples"] if samples["samples"] else None
            gpu_window_start = end

    def save(path=checkpoint, *, in_epoch=True):
        if snapshots and in_epoch:
            capture_resources(state["current"])
        state["elapsed_seconds"] = initial_wall + time.perf_counter() - started
        peak = peak_memory(device)
        if peak:
            previous = state["peak_vram"] or peak
            state["peak_vram"] = {key: max(value, previous[key]) for key, value in peak.items()}
        progress = {**state, "captions_seen": sorted(state["captions_seen"]), "videos_seen": sorted(state["videos_seen"])}
        atomic_checkpoint(path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                 "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                                 "progress": progress, "rng": capture_rng(device), "config": config})

    if config.get("clip_weights"):
        if "epoch_zero_validation" not in state:
            initial_val, _ = evaluate(model, validation, val_loader, config, device)
            state["epoch_zero_validation"] = initial_val
            state["best_hits"] = initial_val["top_k_hits"]["1"]
            snapshot = epoch_directory / "epoch_00.pt"
            save(snapshot, in_epoch=False)
            point_to_checkpoint(best_checkpoint, snapshot)
            point_to_checkpoint(checkpoint, snapshot)
        if not (directory / "initial_validation.json").exists():
            initial_val = state["epoch_zero_validation"]
            save_json(directory / "initial_validation.json", initial_val)
            print(f"{config['experiment']} epoch 0: validation R@1={initial_val['recall@1']:.3f}%, 0 updates", flush=True)

    monitor = measured_gpu_samples(directory) if device.type == "cuda" else None
    try:
        for epoch in range(state["epoch"], config["epochs"]):
            if eligible_for_stop(config, epoch, state["best_epoch"]):
                break
            if snapshots and device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                gpu_window_start = datetime.now() if monitor else None
            sampler.epoch = epoch
            model.set_stage(stage_for(config, epoch))
            model.train()
            if config.get("optimizer_diagnostics"):
                initial_weights = {id(parameter): parameter.detach().to("cpu", copy=True)
                                   for parameter in model.parameters() if parameter.requires_grad}
                diagnostic_start_batch = state["current"]["batches"]
            if config.get("train_tf32"):
                precision = torch.get_float32_matmul_precision()
                torch.set_float32_matmul_precision("high")
                try:
                    record = training_epoch(model, loader, optimizer, scheduler, scaler, config, device, state, save)
                finally:
                    torch.set_float32_matmul_precision(precision)
            else:
                record = training_epoch(model, loader, optimizer, scheduler, scaler, config, device, state, save)
            if config.get("optimizer_diagnostics"):
                record.update(epoch_weight_diagnostics(model, initial_weights))
                record["weight_update_from_batch"] = diagnostic_start_batch
                del initial_weights
            val, _ = evaluate(model, validation, val_loader, config, device)
            if snapshots:
                capture_resources(record)
                if device.type == "cuda" and not record.get("gpu_utilization", {}).get("samples"):
                    raise RuntimeError("No GPU utilization samples were collected for this epoch")
            loss, queries, k1, k5, k10 = record.pop("metric_sums")
            if not math.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at epoch {epoch + 1}")
            record.update({"epoch": epoch + 1, "stage": model.stage, "train_loss": loss / record["batches"],
                           "train_in_batch_recall": {f"recall@{k}": 100 * hits / queries for k, hits in
                                                     zip((1, 5, 10), (k1, k5, k10))},
                           "validation": val, "caption_coverage": coverage(state, data),
                           "cumulative_optimizer_updates": state["optimizer_updates"],
                           "parameter_counts": parameter_counts(model),
                           "learning_rates_for_next_step": {g["name"]: g["lr"] for g in optimizer.param_groups}})
            improved = val["top_k_hits"]["1"] > state["best_hits"]
            if improved:
                state["best_epoch"], state["best_hits"] = epoch + 1, val["top_k_hits"]["1"]
            state["history"].append(record)
            state["epoch"], state["current"] = epoch + 1, new_progress()
            if snapshots:
                snapshot = epoch_directory / f"epoch_{epoch + 1:02d}.pt"
                save(snapshot, in_epoch=False)
                if improved:
                    point_to_checkpoint(best_checkpoint, snapshot)
                point_to_checkpoint(checkpoint, snapshot)
                if config.get("compact_clip_snapshots"):
                    prune_clip_snapshots(epoch_directory, state["best_epoch"], state["epoch"])
            else:
                if improved:
                    save(best_checkpoint)
                save()
            save_json(directory / "epochs.json", state["history"])
            print(f"{config['experiment']} seed {config['seed']} epoch {epoch + 1}/{config['epochs']} "
                  f"{model.stage}: loss={record['train_loss']:.4f}, validation R@1={val['recall@1']:.3f}%, "
                  f"coverage={record['caption_coverage']['percent']:.2f}%, "
                  f"train={record['train_wall_seconds']:.1f}s, val={val['wall_seconds']:.1f}s", flush=True)
        if snapshots:
            point_to_checkpoint(best_checkpoint, epoch_directory / f"epoch_{state['best_epoch']:02d}.pt")
            point_to_checkpoint(checkpoint, epoch_directory / f"epoch_{state['epoch']:02d}.pt")
        elif recovery == best_checkpoint:
            save()
        save_json(directory / "epochs.json", state["history"])
        result = make_result(state, data, config, model)
        result["sha256"] = {name: sha256(directory / name) for name in ("best.pt", "last.pt", "config.json", "epochs.json")}
        save_json(directory / "result.json", result)
        return result
    finally:
        if monitor:
            monitor.terminate()
            monitor.wait(timeout=5)


def eval_checkpoint(args):
    path = args.checkpoint.resolve()
    output = args.output or path.parent / f"{args.split}_evaluation.json"
    if output.exists():
        raise FileExistsError(output)
    started = time.perf_counter()
    saved = torch.load(path, map_location="cpu", weights_only=True)
    config = saved["config"]
    expected_hashes = config["manifest_sha256"]
    if args.root:
        config["root"] = str(args.root.resolve())
    if args.device:
        config["device"] = args.device
        if args.device == "cpu":
            config["amp"] = False
    device = torch.device(config["device"])
    set_seed(config["seed"], config["deterministic"], config["cpu_threads"])
    manifests, hashes = inspect_dataset(Path(config["root"]))
    if hashes != expected_hashes:
        raise ValueError("Evaluation manifest hashes differ from training")
    if config.get("clip_weights"):
        for name, digest in config["clip_weights"]["input_sha256"].items():
            if sha256(Path(config["clip_weights"]["path"]) / name) != digest:
                raise ValueError(f"CLIP evaluation input changed: {name}")
    model = build_model(config, pretrained=False).to(device)
    model.load_state_dict(saved["model"])
    del saved
    evaluate_to_file(model, config, args.split, manifests, hashes, output, args.examples, started,
                     {"checkpoint": str(path), "checkpoint_sha256": sha256(path)})


def evaluate_to_file(model, config, split, manifests, hashes, output, with_examples, started, provenance):
    device = torch.device(config["device"])
    data = RetrievalData(config, split, manifests, hashes)
    loader = build_gallery_loader(data, config, device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    metrics, examples = evaluate(model, data, loader, config, device, with_examples)
    result = {"split": split, **provenance, "parameter_counts": parameter_counts(model),
              "protocol": protocol(config), "metrics": metrics, "peak_vram": peak_memory(device),
              "wall_seconds_including_setup": time.perf_counter() - started, "config": config}
    output.parent.mkdir(parents=True, exist_ok=True)
    if with_examples:
        examples_path = output.with_name(output.stem + "_ranks.json")
        save_json(examples_path, examples)
        result["examples_path"] = examples_path.name
    save_json(output, result)
    print(json.dumps(metrics, indent=2), flush=True)


def training_options(parser, defaults=None):
    parser.add_argument("--root", type=Path, default=DATA)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--experiment", default="custom")
    parser.add_argument("--model", choices=TASKS, default="multimodal")
    parser.add_argument("--mode", choices=MODES, default="full")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--frames", type=int, choices=(8, 16), default=8)
    parser.add_argument("--image-size", type=int, choices=(112, 160, 224), default=224,
                        help="ResNet center crop size; resize ratio and ImageNet normalization stay fixed")
    parser.add_argument("--captions", type=int, default=4, help="Captions per clip per epoch; 0 uses all")
    parser.add_argument("--projection", choices=("linear", "mlp"), default="mlp")
    parser.add_argument("--embedding-dim", type=int, choices=(256, 512, 1024), default=256)
    parser.add_argument("--hidden-dim", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--attention", choices=("learned", "uniform"), default="learned")
    parser.add_argument("--video-encoder", choices=VIDEO_ENCODERS, default="resnet18")
    parser.add_argument("--text-encoder", choices=TEXT_ENCODERS, default="minilm")
    parser.add_argument("--cnn-blocks", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--text-layers", type=int, choices=range(1, 7), default=2)
    parser.add_argument("--progressive", type=int, nargs=2, metavar=("FROZEN_EPOCHS", "PARTIAL_EPOCHS"))
    parser.add_argument("--init-frozen-projections", type=Path, help="Warm-start from a frozen B0 text-only or multimodal checkpoint")
    parser.add_argument("--extend-from", type=Path, help="Continue a completed run with a fresh LR schedule")
    parser.add_argument("--clip-weights", type=Path, help="Use the verified local OpenAI CLIP snapshot")
    parser.add_argument("--clip-backbone", choices=("b32", "b16"), default="b32")
    parser.add_argument("--clip-init", type=Path, help="Initialize both encoders from a mean CLIP checkpoint")
    parser.add_argument("--clip-fusion", choices=("mean", "learned"), default="mean")
    parser.add_argument("--clip-fusion-lr", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--min-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--accumulation", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--eval-video-batch", type=int, default=12)
    parser.add_argument("--eval-query-batch", type=int, default=128)
    parser.add_argument("--gallery-chunk", type=int, default=128)
    parser.add_argument("--cnn-lr", type=float, default=1e-5)
    parser.add_argument("--text-lr", type=float, default=1e-5)
    parser.add_argument("--projection-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--clip-grad", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--learnable-temperature", action="store_true")
    parser.add_argument("--multi-positive-infonce", action="store_true", help="Sum the positive softmax mass")
    parser.add_argument("--exclude-bias-norm-decay", action="store_true")
    parser.add_argument("--optimizer-diagnostics", action="store_true")
    parser.add_argument("--warmup-fraction", type=float, default=0.05)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--schedule", choices=("cosine", "constant"), default="cosine")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp-dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--amp-cnn", action=argparse.BooleanOptionalAction, default=False,
                        help="Include the CNN in FP16 autocast; FP32 CNN is the default for GTX 1660 stability")
    parser.add_argument("--checkpointing", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--freeze-bn-stats", action="store_true",
                        help="Keep pretrained BatchNorm running statistics while training affine parameters")
    parser.add_argument("--cnn-frame-chunk", type=int, default=0,
                        help="Frames per CNN call within a physical batch; 0 makes one call")
    parser.add_argument("--cached-features", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--frame-cache", type=Path)
    parser.add_argument("--max-text-length", type=int, default=TEXT_LIMIT)
    parser.add_argument("--stratified-train-frames", action="store_true")
    parser.add_argument("--clip-augmentation", action="store_true")
    parser.add_argument("--save-every", type=int, default=250, help="Checkpoint interval in optimizer updates; 0 is epoch-only")
    parser.add_argument("--save-epoch-checkpoints", action="store_true")
    parser.add_argument("--canonical-counts-toward-limit", action="store_true",
                        help="Include the canonical text-only gallery caption in the per-video training limit")
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True)
    parser.set_defaults(**(defaults or {}))


def prepare_config(args):
    config = vars(args).copy()
    for key in ("command", "resume", "init_frozen_projections", "extend_from", "clip_weights",
                "clip_init", "clip_fusion", "clip_fusion_lr", "amp_dtype", "clip_backbone"):
        config.pop(key, None)
    config["root"] = str(args.root.resolve())
    if args.output_root is None:
        args.output_root = args.root / "e2e"
    config["output_root"] = str(args.output_root.resolve())
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.experiment):
        raise ValueError("Experiment name must be a single alphanumeric directory name")
    b16 = args.clip_backbone == "b16"
    if (args.experiment == "CLIP-B32-FULL" or b16) and args.clip_weights is None:
        raise ValueError("CLIP requires --clip-weights")
    if (args.clip_init or args.clip_fusion == "learned") and not args.clip_weights:
        raise ValueError("CLIP initialization and learned fusion require --clip-weights")
    if args.clip_weights:
        if (args.model != "multimodal" or args.mode != "full" or (not b16 and args.frames != 8) or args.image_size != 224
                or args.progressive or args.cached_features or args.init_frozen_projections or args.extend_from
                or args.stratified_train_frames or args.clip_augmentation or not args.multi_positive_infonce
                or not args.save_epoch_checkpoints or args.max_text_length != CLIP_TEXT_LIMIT):
            raise ValueError("CLIP requires full multimodal training, uniform RGB frames, 77 tokens, "
                             "multi-positive InfoNCE and epoch snapshots")
        path = args.clip_weights.resolve()
        digest = sha256(path / "pytorch_model.bin")
        model, revision, expected = ((CLIP_B16_MODEL, CLIP_B16_REVISION, CLIP_B16_WEIGHTS_SHA256) if b16
                                     else (CLIP_MODEL, CLIP_REVISION, CLIP_WEIGHTS_SHA256))
        if digest != expected:
            raise ValueError("CLIP weight hash differs from the validation probe")
        inputs = ("config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json",
                  "special_tokens_map.json", "vocab.json", "merges.txt")
        config["clip_weights"] = {"path": str(path), "model": model, "revision": revision,
                                  "sha256": digest, "input_sha256": {name: sha256(path / name) for name in inputs}}
        config["eval_amp"] = False
        config["training_frame_cache"] = str(Path(config["output_root"]) / "train_rgb")
        if b16:
            config["patch_size"] = 16
            config["train_tf32"] = True
            config["compact_clip_snapshots"] = True
        if args.clip_init:
            source = args.clip_init.resolve(strict=True)
            config["clip_init"] = {"path": str(source), "sha256": sha256(source)}
        if args.clip_fusion == "learned":
            if not math.isfinite(args.clip_fusion_lr) or args.clip_fusion_lr <= 0:
                raise ValueError("CLIP fusion learning rate must be positive and finite")
            config["clip_fusion"] = args.clip_fusion
            config["clip_fusion_lr"] = args.clip_fusion_lr
    if args.cached_features and (args.mode != "frozen" or args.frames != 8 or args.image_size != 224 or args.progressive):
        raise ValueError("The B0 embedding cache requires frozen mode, eight frames and a 224px crop")
    if args.cached_features and (args.stratified_train_frames or args.clip_augmentation or args.max_text_length != TEXT_LIMIT):
        raise ValueError("Cached features cannot use different frame, crop or token sampling")
    if args.multi_positive_infonce and args.model != "multimodal":
        raise ValueError("The summed-positive InfoNCE option requires the multimodal model")
    if args.learnable_temperature and (not args.multi_positive_infonce or args.temperature < 0.01):
        raise ValueError("Learnable temperature requires InfoNCE and a starting temperature of at least 0.01")
    if args.optimizer_diagnostics and not args.clip_grad:
        raise ValueError("Optimizer diagnostics require gradient clipping to measure the global norm")
    if args.progressive and (args.mode != "full" or min(args.progressive) < 0 or sum(args.progressive) >= args.epochs):
        raise ValueError("Progressive training needs nonnegative stage lengths and at least one full epoch")
    if args.init_frozen_projections:
        if (args.model not in {"multimodal", "text-only"} or args.mode not in {"full", "frozen"}
                or args.cached_features or args.progressive or (args.model == "text-only" and args.projection != "linear")):
            raise ValueError("Projection initialization needs raw inputs, a compatible head, and no stage changes")
        path = args.init_frozen_projections.resolve()
        config["init_frozen_projections"] = {"path": str(path), "sha256": sha256(path)}
    if args.extend_from:
        source = args.extend_from.resolve()
        result = json.loads((source / "result.json").read_text(encoding="utf-8"))
        completed = result["epochs_completed"]
        if result["status"] != "complete" or not 0 < completed < args.epochs or not args.save_epoch_checkpoints:
            raise ValueError("An extension needs a completed source, epoch snapshots, and a higher epoch limit")
        snapshot = source / "checkpoints" / f"epoch_{completed:02d}.pt"
        if not snapshot.samefile(source / "last.pt"):
            raise ValueError("The final source checkpoint must point to the final epoch snapshot")
        config["extension"] = {"path": str(source), "completed_epochs": completed,
                               "last_sha256": result["sha256"]["last.pt"]}
    if not 1 <= args.min_epochs <= args.epochs:
        raise ValueError("Minimum epochs must be between one and the epoch limit")
    if args.model == "text-only" and args.canonical_counts_toward_limit and args.captions == 1:
        raise ValueError("Text-only retrieval needs both the canonical caption and a query caption")
    if args.cnn_frame_chunk and not args.clip_weights and args.mode != "frozen" and not (args.freeze_bn_stats or args.checkpointing):
        raise ValueError("Chunked CNN training requires fixed BatchNorm statistics")
    if (min(args.captions, args.patience, args.workers, args.save_every, args.seed) < 0 or args.batch_size < 2
            or args.cnn_frame_chunk < 0
            or min(args.epochs, args.accumulation, args.cpu_threads, args.eval_video_batch, args.eval_query_batch,
                   args.gallery_chunk, args.hidden_dim) < 1
            or not 0 <= args.dropout < 1 or not 0 <= args.warmup_fraction <= 1 or args.temperature <= 0
            or not 0 < args.min_lr_ratio <= 1
            or not 2 <= args.max_text_length <= (CLIP_TEXT_LIMIT if args.clip_weights else TEXT_LIMIT)
            or min(args.cnn_lr, args.text_lr, args.projection_lr) <= 0 or min(args.weight_decay, args.clip_grad) < 0):
        raise ValueError("Invalid training hyperparameters")
    if args.device == "auto":
        config["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    if config["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    config["amp"] = args.amp and config["device"] == "cuda"
    if args.amp_dtype == "bfloat16":
        if not args.clip_weights or not config["amp"] or not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ValueError("BF16 requires CLIP training with a native BF16 CUDA device")
        config["amp_dtype"] = args.amp_dtype
    config["amp_cnn"] = config["amp"] and args.amp_cnn
    config["feature_cache"] = str((args.root / "feature_cache/full").resolve()) if args.cached_features else None
    config["token_cache"] = str(args.output_root.resolve() / "inputs")
    config["frame_cache"] = str(args.frame_cache.resolve()) if args.frame_cache else None
    config["pretraining"] = {
        "visual": None if args.mode == "scratch" or args.model == "text-only" else "torchvision/resnet18:IMAGENET1K_V1",
        "text": None if args.mode == "scratch" or args.model == "video-only" else {"model": TEXT_MODEL, "revision": TEXT_REVISION},
    }
    if args.clip_weights:
        config["pretraining"] = {"joint": dict(config["clip_weights"])}
        config["embedding_dim"] = 512
        config["projection"] = "pretrained CLIP linear projections"
    config["runtime"] = {"python": platform.python_version(), "torch": str(torch.__version__),
                         "numpy": np.__version__, "cuda": torch.version.cuda,
                         "gpu": torch.cuda.get_device_name() if config["device"] == "cuda" else None}
    from importlib.metadata import PackageNotFoundError, version

    for package in ("torchvision", "transformers", "av"):
        try:
            config["runtime"][package] = version(package)
        except PackageNotFoundError:
            config["runtime"][package] = None
    config["selection_rule"] = "Maximum full-gallery validation Recall@1; earliest epoch wins ties"
    config["optimizer"] = "AdamW"
    config["scheduler"] = "LambdaLR"
    config["contrastive_negatives"] = "Within each physical batch; gradient accumulation does not add negatives"
    config["cnn_batchnorm"] = ("Fixed running statistics, affine parameters follow the training stage"
                               if args.checkpointing or args.freeze_bn_stats else "Stage-dependent")
    config["source_sha256"] = {name: sha256(Path(__file__).with_name(name)) for name in (
        "train_msrvtt_e2e.py", "msrvtt_e2e.py", "msrvtt_e2e_data.py", "msrvtt_e2e_eval.py",
        "msrvtt_baselines.py")}
    if args.clip_weights:
        config["source_sha256"]["msrvtt_clip.py"] = sha256(Path(__file__).with_name("msrvtt_clip.py"))
    return config


def main():
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    preset_parser = argparse.ArgumentParser(add_help=False)
    preset_parser.add_argument("--experiment", default="custom")
    defaults = PRESETS.get(preset_parser.parse_known_args(sys.argv[2:])[0].experiment, {})
    training = sub.add_parser("train")
    training_options(training, defaults)
    training.add_argument("--resume", action="store_true")
    evaluation = sub.add_parser("evaluate")
    evaluation.add_argument("--checkpoint", type=Path, required=True)
    evaluation.add_argument("--split", choices=("val", "test"), required=True)
    evaluation.add_argument("--root", type=Path)
    evaluation.add_argument("--output", type=Path)
    evaluation.add_argument("--device", choices=("cuda", "cpu"))
    evaluation.add_argument("--examples", action="store_true")
    zero = sub.add_parser("zero-shot-clip")
    training_options(zero, CLIP_B16_PRESET)
    zero.add_argument("--output", type=Path, required=True)
    zero.add_argument("--examples", action="store_true")
    args = parser.parse_args()
    if args.command == "evaluate":
        eval_checkpoint(args)
        return
    output = args.output if args.command == "zero-shot-clip" else None
    if output is not None:
        if output.exists():
            raise FileExistsError(output)
        if args.clip_fusion != "mean" or args.clip_init:
            parser.error("Zero-shot evaluation uses native pretrained weights with mean pooling")
        started = time.perf_counter()
        with_examples = args.examples
        del args.output, args.examples
    config = prepare_config(args)
    set_seed(config["seed"], config["deterministic"], config["cpu_threads"])
    manifests, hashes = inspect_dataset(Path(config["root"]))
    config["manifest_sha256"] = hashes
    if output is not None:
        device = torch.device(config["device"])
        model = build_model(config).to(device)
        evaluate_to_file(model, config, "test", manifests, hashes, output, with_examples, started,
                         {"checkpoint": None, "checkpoint_sha256": config["clip_weights"]["sha256"]})
        return
    if config["feature_cache"]:
        config["feature_cache_report_sha256"] = check_feature_report(config["feature_cache"], hashes)
    directory = Path(config["output_root"]) / args.experiment / f"seed_{args.seed}" / args.mode
    train(config, directory, manifests, hashes, args.resume)


if __name__ == "__main__":
    main()
