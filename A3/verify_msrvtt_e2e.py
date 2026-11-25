"""Verify raw-input gradients, optimizer updates, and hardware on real MSR-VTT clips."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .extract_msrvtt_features import load_features, sha256
from .msrvtt_baselines import positive_ranks
from .msrvtt_e2e import RetrievalModel
from .msrvtt_e2e_data import RetrievalData, inspect_dataset
from .msrvtt_e2e_eval import recall_metrics, synchronize
from .train_msrvtt_baselines import peak_memory, save_json
from .train_msrvtt_e2e import (
    PhaseTimes,
    build_optimizer,
    forward_batch,
    parameter_counts,
    prepare_config,
    probe_before,
    probe_changes,
    probe_gradients,
    set_seed,
    training_options,
)


def verify_inventory(root):
    inventory = root / "e2e/b0_sha256.json"
    if not inventory.exists():
        return None
    records = json.loads(inventory.read_text(encoding="utf-8-sig"))
    for record in records:
        path = root / record["path"]
        if sha256(path) != record["sha256"].lower():
            raise ValueError(f"B0 or a manifest changed: {path}")
    return len(records)


def describe_batch(model, batch, config, device):
    model.eval()
    with torch.no_grad():
        scores, mask, loss = forward_batch(model, batch, device, config, PhaseTimes(device))
        positives = mask.int().argmax(0)
        ranks = positive_ranks(scores.T, positives).cpu()
        matching = scores[mask].mean().item()
        other = scores[~mask].mean().item()
    return {"loss": loss.item(), "matching_similarity": matching, "nonmatching_similarity": other,
            "similarity_gap": matching - other, **recall_metrics(ranks, scores.shape[0])}


def probe(config, data, device, steps, check_overfit, profile):
    size = config["batch_size"]
    chosen = np.random.default_rng(config["seed"]).choice(len(data), size, replace=False)
    started = time.perf_counter()
    items = [data[(int(row), 0)] for row in chosen]
    batch = data.collate(items)
    load_seconds = time.perf_counter() - started
    if data.task != "text-only":
        cached = load_features(Path(config["root"]) / "feature_cache/full", "train")
        if config["frames"] == 8:
            np.testing.assert_array_equal([data.indices[row] for row in chosen], cached["frame_indices"][chosen])
        assert batch["video"].dtype == torch.uint8
        for row in chosen:
            ids = data.indices[row]
            assert list(ids) == sorted(set(ids)) and ids[-1] == int(data.clips[row]["frames"]) - 1
    for caption in batch["caption_rows"].tolist():
        assert data.captions[caption]["video_id"] == data.clip_ids[data.caption_clips[caption]]
    if "input_ids" in batch:
        from transformers import AutoTokenizer

        from .extract_msrvtt_features import TEXT_LIMIT, TEXT_MODEL, TEXT_REVISION

        tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL, revision=TEXT_REVISION)
        sentences = [data.captions[row]["caption"] for row in batch["caption_rows"].tolist()]
        reference = tokenizer(sentences, padding=True, truncation=True, max_length=TEXT_LIMIT, return_tensors="pt")
        torch.testing.assert_close(batch["input_ids"], reference["input_ids"])
        torch.testing.assert_close(batch["attention_mask"], reference["attention_mask"].bool())
    model = RetrievalModel(config).to(device)
    optimizer, scheduler = build_optimizer(model, {**config, "epochs": steps}, 1)
    scaler = torch.amp.GradScaler(device.type, enabled=config["amp"], init_scale=1024)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    initial = describe_batch(model, batch, config, device) if check_overfit else None
    timings = PhaseTimes(device)
    updates, skipped, per_step, gradient_checks = 0, 0, [], None
    watch = probe_before(model)
    for step in range(steps):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        start = time.perf_counter()
        _, _, loss = forward_batch(model, batch, device, config, timings)
        with timings.phase("backward_seconds"):
            scaler.scale(loss).backward()
        with timings.phase("optimizer_seconds"):
            scaler.unscale_(optimizer)
            evidence = probe_gradients(model) if gradient_checks is None else None
            if config["clip_grad"]:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config["clip_grad"], error_if_nonfinite=not config["amp"])
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale:
                scheduler.step()
                updates += 1
                if gradient_checks is None:
                    gradient_checks = probe_changes(model, watch, evidence)
            else:
                skipped += 1
        synchronize(device)
        per_step.append({"seconds": time.perf_counter() - start, "loss": float(loss.detach())})
    if not updates:
        raise RuntimeError(f"No successful optimizer updates; last unscaled probes: {evidence}; "
                           f"last steps: {per_step[-3:]}; final scaler={scaler.get_scale()}")
    final = describe_batch(model, batch, config, device) if check_overfit else None
    if check_overfit:
        assert final["loss"] < initial["loss"] and final["matching_similarity"] > initial["matching_similarity"]
        assert final["similarity_gap"] > initial["similarity_gap"] and final["recall@1"] > initial["recall@1"]
    return {"status": "pass", "profile": profile, "parameter_counts": parameter_counts(model),
            "optimizer_updates": updates, "amp_skipped_updates": skipped, "gradients_and_weight_changes": gradient_checks,
            "videos": [data.clip_ids[row] for row in chosen],
            "sentence_ids": data.sentence_ids[batch["caption_rows"].numpy()].tolist(),
            "token_count": int(batch["attention_mask"].sum()) if "attention_mask" in batch else 0,
            "processed_frame_indices": [data.indices[row] for row in chosen] if data.indices else [],
            "loss_and_recall_before": initial, "loss_and_recall_after": final,
            "data_loading_seconds": load_seconds, "decode_seconds": batch["decode_worker_seconds"],
            "collate_seconds": batch["collate_worker_seconds"], "timings": timings.flush(),
            "peak_vram": peak_memory(device), "steps": per_step}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    training_options(parser, {"batch_size": 8, "workers": 0})
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--overfit", action="store_true")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if args.report.exists() or args.steps < 1:
        parser.error("Choose a new report path and positive step count")
    config = prepare_config(args)
    config["report"] = str(args.report.resolve())
    set_seed(config["seed"], config["deterministic"], config["cpu_threads"])
    device = torch.device(config["device"])
    root = Path(config["root"])
    manifests, hashes = inspect_dataset(root)
    config["manifest_sha256"] = hashes
    inventory_count = verify_inventory(root) if not args.profile else None
    data = RetrievalData(config, "train", manifests, hashes)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    try:
        report = probe(config, data, device, args.steps, args.overfit, args.profile)
    except torch.OutOfMemoryError as error:
        save_json(args.report, {"status": "out_of_memory", "config": config, "error": str(error),
                                "peak_vram": peak_memory(device)})
        raise
    except (RuntimeError, AssertionError) as error:
        save_json(args.report, {"status": "failed", "config": config, "error": str(error),
                                "peak_vram": peak_memory(device)})
        raise
    report["config"] = config
    report["b0_and_manifest_files_verified"] = inventory_count
    report["dataset"] = {split: {"videos": len(clips), "captions": len(captions)}
                         for split, (clips, captions) in manifests.items()}
    report["token_cache"] = data.token_info
    save_json(args.report, report)
    print(f"{config['mode']} {config['batch_size']} videos {config['frames']} frames: "
          f"{report['status']}, {report['optimizer_updates']} updates, VRAM={report['peak_vram']}", flush=True)


if __name__ == "__main__":
    main()
