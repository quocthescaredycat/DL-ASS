"""Train and evaluate the three frozen-feature MSR-VTT baselines for each seed."""

import argparse
import json
import math
import os
import tempfile
import time
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

from .extract_msrvtt_features import sha256
from .msrvtt_baselines import (
    BASELINES,
    EMBEDDING_DIM,
    RECALL_CUTOFFS,
    TEMPERATURE,
    PairedFeatures,
    RetrievalHead,
    positive_ranks,
    retrieval_metrics,
)

DATA = Path(__file__).resolve().parents[1] / "output/a3/msrvtt"
SEEDS = (42, 43, 44)
EPOCHS = 20
BATCH_SIZE = 128
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
RANK_BATCH_SIZE = 512
PROTOCOLS = {
    "video-only": "First four frames to last four frames, one query and one gallery item per clip",
    "text-only": "All captions except the lowest sentence ID to the lowest-ID caption per clip",
    "multimodal": "All captions to eight-frame mean-pooled video, one gallery item per clip",
}


class RetrievalSplit:
    """Build the full fixed gallery and retain the annotated clip for each query."""

    def __init__(self, cache, split, baseline):
        dataset = PairedFeatures(cache, split, baseline)
        paired = dataset.batch(np.arange(len(dataset.clip_ids)))
        self.gallery = paired.gallery
        if baseline == "video-only":
            self.queries = paired.query
            self.positive_columns = torch.from_numpy(paired.video_rows)
        else:
            eligible = np.ones(len(dataset.features["sentence_ids"]), dtype=bool)
            if baseline == "text-only":
                eligible[paired.gallery_caption_rows] = False
            self.queries = torch.from_numpy(dataset.features["caption_features"][eligible])
            self.positive_columns = torch.from_numpy(dataset.features["caption_clip_indices"][eligible])

    @torch.inference_mode()
    def evaluate(self, model, device):
        model.eval()
        gallery = model.encode_gallery(self.gallery.to(device))
        ranks = []
        for start in range(0, len(self.queries), RANK_BATCH_SIZE):
            rows = slice(start, start + RANK_BATCH_SIZE)
            query = model.encode_query(self.queries[rows].to(device))
            scores = query @ gallery.T
            targets = self.positive_columns[rows].to(device)
            ranks.append(positive_ranks(scores, targets).cpu())
        return retrieval_metrics(torch.cat(ranks).numpy(), len(self.gallery))


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def reset_peak_memory(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def peak_memory(device):
    if device.type == "cpu":
        return None
    return {
        "allocated_bytes": torch.cuda.max_memory_allocated(device),
        "reserved_bytes": torch.cuda.max_memory_reserved(device),
    }


def train_run(cache, device, config, output):
    baseline, seed = config["baseline"], config["seed"]
    train = PairedFeatures(cache, "train", baseline)
    validation = RetrievalSplit(cache, "val", baseline)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    reset_peak_memory(device)
    started = time.perf_counter()
    model = RetrievalHead(baseline).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    history = []
    best_hits = -1
    checkpoint = output / "best.pt"
    for epoch in range(1, EPOCHS + 1):
        model.train()
        loss_total = torch.zeros((), device=device)
        examples = 0
        updates = 0
        for batch in train.training_batches(BATCH_SIZE, rng):
            query, gallery = batch.query.to(device), batch.gallery.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(query, gallery)
            loss.backward()
            optimizer.step()
            examples += len(query)
            updates += 1
            loss_total += loss.detach() * len(query)
        epoch_loss = loss_total.item() / examples
        if not math.isfinite(epoch_loss):
            raise RuntimeError(f"Nonfinite loss in {baseline}, seed {seed}, epoch {epoch}")
        metrics = validation.evaluate(model, device)
        history.append({"epoch": epoch, "train_loss": epoch_loss, "train_pairs": examples,
                        "optimizer_updates": updates, "validation": metrics})
        hits = metrics["top_k_hits"]["1"]
        if hits > best_hits:
            best_epoch, best_hits = epoch, hits
            model.save_checkpoint(checkpoint.with_suffix(".tmp"))
            checkpoint.with_suffix(".tmp").replace(checkpoint)
        save_json(output / "epochs.json", history)
        print(f"{baseline} seed {seed} epoch {epoch:02}/{EPOCHS}: "
              f"loss={epoch_loss:.5f}, val R@1={metrics['recall@1']:.3f}%, best={best_epoch}", flush=True)

    training_seconds = time.perf_counter() - started
    training_peak = peak_memory(device)
    del optimizer, model, loss, loss_total, query, gallery
    model = RetrievalHead.load_checkpoint(checkpoint).to(device)
    selected_validation = validation.evaluate(model, device)
    if selected_validation != history[best_epoch - 1]["validation"]:
        raise RuntimeError(f"Validation changed after reloading {checkpoint}")

    test = RetrievalSplit(cache, "test", baseline)
    reset_peak_memory(device)
    started = time.perf_counter()
    test_metrics = test.evaluate(model, device)
    test_seconds = time.perf_counter() - started
    test_peak = peak_memory(device)
    return {
        "baseline": baseline,
        "seed": seed,
        "best_epoch": best_epoch,
        "validation": selected_validation,
        "test": test_metrics,
        "training_seconds": training_seconds,
        "training_peak_vram": training_peak,
        "test_seconds": test_seconds,
        "test_peak_vram": test_peak,
        "sha256": {name: sha256(output / name) for name in ("config.json", "epochs.json", "best.pt")},
    }


def run_or_load(cache, device, config, output):
    if output.exists():
        result = json.loads((output / "result.json").read_text(encoding="utf-8"))
        saved_config = json.loads((output / "config.json").read_text(encoding="utf-8"))
        hashes = {name: sha256(output / name) for name in ("config.json", "epochs.json", "best.pt")}
        if saved_config != config or hashes != result["sha256"]:
            raise ValueError(f"Config or artifact checksum differs in {output}")
        return result

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=output.parent, prefix=f".{output.name}-partial-"))
    save_json(staging / "config.json", config)
    try:
        result = train_run(cache, device, config, staging)
        save_json(staging / "result.json", result)
        staging.rename(output)
    except Exception:
        print(f"Partial run artifacts: {staging}", flush=True)
        raise
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DATA / "feature_cache/full")
    parser.add_argument("--output", type=Path, default=DATA / "baseline_full")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment")
    device = torch.device(args.device)
    torch.set_num_threads(1)
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    cache_report = args.cache / "report.json"
    if json.loads(cache_report.read_text(encoding="utf-8"))["stage"] != "full":
        parser.error("Full training requires a full feature cache")
    common_config = {
        "cache": str(args.cache.resolve()),
        "cache_report_sha256": sha256(cache_report),
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "rank_batch_size": RANK_BATCH_SIZE,
        "embedding_dim": EMBEDDING_DIM,
        "temperature": TEMPERATURE,
        "checkpoint_selection": "Maximum validation Recall@1, earliest epoch on a tie",
        "ranking_ties": "Gallery order from the feature cache",
        "training_seconds_include": "Model and optimizer setup, training updates, epoch validation and artifact writes",
        "device": device.type,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cuda_version": torch.version.cuda,
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "deterministic_algorithms": True,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
    runs = []
    for seed in SEEDS:
        for baseline in BASELINES:
            config = {**common_config, "seed": seed, "baseline": baseline, "protocol": PROTOCOLS[baseline]}
            directory = args.output / f"seed_{seed}" / baseline
            result = run_or_load(args.cache, device, config, directory)
            runs.append(result)
            print(f"{baseline} seed {seed} complete: checkpoint epoch {result['best_epoch']}, "
                  f"test R@1={result['test']['recall@1']:.3f}%", flush=True)
        print(f"Seed {seed}: all three training runs and test evaluations complete", flush=True)

    test_aggregate = {}
    for baseline in BASELINES:
        results = [run["test"] for run in runs if run["baseline"] == baseline]
        metrics = ("recall@1", "recall@5", "recall@10", "median_rank")
        test_aggregate[baseline] = {
            metric: {"mean": mean(row[metric] for row in results),
                     "sample_std": stdev(row[metric] for row in results)}
            for metric in metrics
        }
    gallery_size = runs[0]["test"]["gallery_size"]
    save_json(args.output / "summary.json", {
        "seeds_completed": list(SEEDS),
        "runs": runs,
        "test_aggregate": test_aggregate,
        "random_ranking_test": {
            "gallery_size": gallery_size,
            **{f"recall@{k}": 100 * min(k, gallery_size) / gallery_size for k in RECALL_CUTOFFS},
            "median_rank": (gallery_size + 1) / 2,
        },
    })


if __name__ == "__main__":
    main()
