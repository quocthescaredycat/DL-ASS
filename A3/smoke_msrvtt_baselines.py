"""Overfit one cached MSR-VTT training batch per baseline and verify retrieval."""

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from .extract_msrvtt_features import SEED, sha256
from .msrvtt_baselines import (
    BASELINES,
    EMBEDDING_DIM,
    TEMPERATURE,
    PairedFeatures,
    RetrievalHead,
    positive_ranks,
)

DATA = Path(__file__).resolve().parents[1] / "output/a3/msrvtt"
BATCH_SIZE = 16
MAX_STEPS = 200
LEARNING_RATE = 0.003
LOSS_TARGET = 0.05


def check_pairs(dataset, batch):
    features = dataset.features
    rows = batch.video_rows
    if dataset.baseline != "video-only":
        np.testing.assert_array_equal(features["caption_clip_indices"][batch.query_caption_rows], rows)
        np.testing.assert_array_equal(batch.query.numpy(), features["caption_features"][batch.query_caption_rows])

    if dataset.baseline == "text-only":
        gallery_rows = batch.gallery_caption_rows
        np.testing.assert_array_equal(features["caption_clip_indices"][gallery_rows], rows)
        np.testing.assert_array_equal(batch.gallery.numpy(), features["caption_features"][gallery_rows])
        if np.any(batch.query_caption_rows == gallery_rows):
            raise AssertionError("Text query duplicates its gallery caption")
        for video, gallery in zip(rows, gallery_rows):
            sentence_ids = features["sentence_ids"][features["caption_clip_indices"] == video]
            if features["sentence_ids"][gallery] != sentence_ids.min():
                raise AssertionError("Expected lowest sentence ID for the fixed gallery")
        for rng in (None, np.random.default_rng(SEED + 1)):
            np.testing.assert_array_equal(dataset.batch(rows, rng).gallery_caption_rows, gallery_rows)
    else:
        frames = features["video_features"][rows]
        gallery_frames = frames
        if dataset.baseline == "video-only":
            np.testing.assert_array_equal(batch.query.numpy(), frames[:, :4].mean(axis=1))
            gallery_frames = frames[:, 4:]
        np.testing.assert_array_equal(batch.gallery.numpy(), gallery_frames.mean(axis=1))


@torch.no_grad()
def check_ranking(model, query, gallery, gallery_order, positive_columns):
    query_embeddings = model.encode_query(query)
    gallery_embeddings = model.encode_gallery(gallery[gallery_order])
    for embeddings in (query_embeddings, gallery_embeddings):
        if embeddings.shape[1] != EMBEDDING_DIM:
            raise AssertionError(f"Unexpected embedding shape: {embeddings.shape}")
        torch.testing.assert_close(embeddings.norm(dim=1), torch.ones_like(embeddings[:, 0]))
    scores = model(query, gallery[gallery_order])
    direct_cosines = torch.nn.functional.cosine_similarity(query_embeddings[:, None], gallery_embeddings[None], dim=-1)
    torch.testing.assert_close(scores, direct_cosines)
    ranks = {"query_to_gallery": positive_ranks(scores, positive_columns).tolist()}
    if model.baseline == "multimodal":
        ranks["gallery_to_query"] = positive_ranks(scores.T, gallery_order).tolist()
    return scores, ranks


def smoke_baseline(cache, baseline, device, folder):
    start = time.perf_counter()
    dataset = PairedFeatures(cache, "train", baseline)
    epoch = list(dataset.training_rows(64, np.random.default_rng(SEED)))
    np.testing.assert_array_equal(np.sort(np.concatenate(epoch)), np.arange(len(dataset.clip_ids)))
    if any(not 2 <= len(rows) <= 64 for rows in epoch):
        raise AssertionError("Invalid training batch size")
    batch = next(dataset.training_batches(BATCH_SIZE, np.random.default_rng(SEED)))
    check_pairs(dataset, batch)
    query, gallery = batch.query.to(device), batch.gallery.to(device)
    clip_ids = dataset.clip_ids[batch.video_rows]

    # Resolve the shuffled gallery's positives from the clip IDs.
    order = np.random.default_rng(SEED + 1).permutation(BATCH_SIZE)
    gallery_ids = clip_ids[order]
    column_by_id = {clip_id: column for column, clip_id in enumerate(gallery_ids)}
    positive_columns = torch.tensor([column_by_id[clip_id] for clip_id in clip_ids], device=device)
    gallery_order = torch.as_tensor(order, device=device)

    torch.manual_seed(SEED)
    model = RetrievalHead(baseline).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    with torch.no_grad():
        initial_loss = model.loss(query, gallery).item()
        logits = model(query, gallery) / TEMPERATURE
        positive_logits = logits.diag()
        expected = (logits.logsumexp(dim=1) - positive_logits).mean()
        if baseline == "multimodal":
            expected = (expected + (logits.logsumexp(dim=0) - positive_logits).mean()) / 2
        torch.testing.assert_close(model.loss(query, gallery), expected, atol=1e-6, rtol=1e-5)
    _, initial_ranks = check_ranking(model, query, gallery, gallery_order, positive_columns)

    for step in range(1, MAX_STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = model.loss(query, gallery)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            final_loss = model.loss(query, gallery).item()
        if not np.isfinite(final_loss):
            raise AssertionError(f"{baseline} produced nonfinite loss at step {step}")
        if final_loss <= LOSS_TARGET and final_loss <= initial_loss / 2:
            break
    else:
        raise AssertionError(f"{baseline} did not overfit in {MAX_STEPS} steps ({initial_loss:.6f} -> {final_loss:.6f})")

    scores, ranks = check_ranking(model.eval(), query, gallery, gallery_order, positive_columns)
    if any(rank != 1 for direction in ranks.values() for rank in direction):
        raise AssertionError(f"{baseline} has a known match outside rank 1: {ranks}")

    checkpoint = folder / f"{baseline}.pt"
    model.save_checkpoint(checkpoint)
    reloaded = RetrievalHead.load_checkpoint(checkpoint).to(device)
    reloaded_scores, reloaded_ranks = check_ranking(reloaded, query, gallery, gallery_order, positive_columns)
    torch.testing.assert_close(scores, reloaded_scores, atol=0, rtol=0)
    if ranks != reloaded_ranks:
        raise AssertionError(f"{baseline} ranks changed after checkpoint reload")

    report = {
        "steps": step,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "initial_ranks": initial_ranks,
        "final_ranks": ranks,
        "query_video_ids": clip_ids.tolist(),
        "gallery_video_ids": gallery_ids.tolist(),
        "training_epoch_unique_videos": len(dataset.clip_ids),
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": sha256(checkpoint),
        "checkpoint_reload_max_abs_score_difference": (scores - reloaded_scores).abs().max().item(),
        "seconds": time.perf_counter() - start,
    }
    sentence_ids = dataset.features["sentence_ids"]
    if batch.query_caption_rows is not None:
        report["query_sentence_ids"] = sentence_ids[batch.query_caption_rows].tolist()
    if batch.gallery_caption_rows is not None:
        report["gallery_sentence_ids"] = sentence_ids[batch.gallery_caption_rows[order]].tolist()
    print(f"{baseline}: {initial_loss:.6f} -> {final_loss:.6f} in {step} steps, all matches rank 1, reload passed", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DATA / "feature_cache/full")
    parser.add_argument("--output", type=Path, default=DATA / "baseline_smoke")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}. Choose a new --output for a repeat run.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(1)

    # Cover ties and non-first positives as well as the all-first trained case.
    scores = torch.tensor([[0.9, 0.4, 0.1], [0.7, 0.7, 0.2], [0.1, 0.6, 0.5]])
    torch.testing.assert_close(positive_ranks(scores, torch.tensor([0, 1, 0])), torch.tensor([1, 2, 3]))

    report = {
        "cache_report_sha256": sha256(args.cache / "report.json"),
        "split": "train",
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "embedding_dim": EMBEDDING_DIM,
        "learning_rate": LEARNING_RATE,
        "temperature": TEMPERATURE,
        "max_steps": MAX_STEPS,
        "loss_target": LOSS_TARGET,
        "device": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent, prefix=".baseline-smoke-") as temporary:
        staged = Path(temporary) / "run"
        staged.mkdir()
        report["baselines"] = {name: smoke_baseline(args.cache, name, device, staged) for name in BASELINES}
        (staged / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        staged.rename(args.output)
    print(f"Published smoke report and checkpoints to {args.output}")


if __name__ == "__main__":
    main()
