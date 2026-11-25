"""Trainable retrieval heads and paired batches for the frozen MSR-VTT cache."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .extract_msrvtt_features import FRAMES, TEXT_DIM, VIDEO_DIM, load_features

BASELINES = ("video-only", "text-only", "multimodal")
EMBEDDING_DIM = 256
TEMPERATURE = 0.07
RECALL_CUTOFFS = (1, 5, 10)


@dataclass
class PairBatch:
    video_rows: np.ndarray
    query: torch.Tensor
    gallery: torch.Tensor
    query_caption_rows: np.ndarray | None = None
    gallery_caption_rows: np.ndarray | None = None


class PairedFeatures:
    """Gather one pair per distinct video from a memory-mapped cache split."""

    def __init__(self, cache, split, baseline):
        if baseline not in BASELINES:
            raise ValueError(f"Unknown baseline: {baseline}")
        self.baseline = baseline
        self.features = load_features(cache, split)
        self.clip_ids = self.features["clip_ids"]
        if len(np.unique(self.clip_ids)) != len(self.clip_ids):
            raise ValueError(f"Duplicate video IDs in {split}")

        if baseline != "video-only":
            caption_clips = self.features["caption_clip_indices"]
            if np.any((caption_clips < 0) | (caption_clips >= len(self.clip_ids))):
                raise ValueError(f"Caption points outside {split}")
            self.caption_rows = np.lexsort((self.features["sentence_ids"], caption_clips))
            self.caption_counts = np.bincount(caption_clips, minlength=len(self.clip_ids))
            self.caption_starts = np.cumsum(self.caption_counts) - self.caption_counts
            minimum = 2 if baseline == "text-only" else 1
            if np.any(self.caption_counts < minimum):
                raise ValueError(f"{baseline} requires at least {minimum} captions per video in {split}")

    def training_rows(self, batch_size, rng):
        """Shuffle videos once per epoch and drop a singleton without negatives."""
        if batch_size < 2 or len(self.clip_ids) < 2:
            raise ValueError("Contrastive training requires at least two videos per batch")
        order = rng.permutation(len(self.clip_ids))
        for start in range(0, len(order), batch_size):
            rows = order[start:start + batch_size]
            if len(rows) >= 2:
                yield rows

    def training_batches(self, batch_size, rng):
        for rows in self.training_rows(batch_size, rng):
            yield self.batch(rows, rng)

    def batch(self, video_rows, rng=None):
        """Use a fixed query without an RNG and sample a caption query with one."""
        rows = np.asarray(video_rows)
        if (rows.ndim != 1 or not np.issubdtype(rows.dtype, np.integer) or not len(rows)
                or np.any((rows < 0) | (rows >= len(self.clip_ids)))
                or len(np.unique(rows)) != len(rows)):
            raise ValueError("Expected distinct video row indices within the split")

        if self.baseline == "video-only":
            frames = self.features["video_features"][rows]
            midpoint = FRAMES // 2
            query = torch.from_numpy(frames[:, :midpoint].mean(axis=1))
            gallery = torch.from_numpy(frames[:, midpoint:].mean(axis=1))
            return PairBatch(rows, query, gallery)

        starts = self.caption_starts[rows]
        captions = self.features["caption_features"]
        first_query = 1 if self.baseline == "text-only" else 0
        offsets = first_query if rng is None else rng.integers(first_query, self.caption_counts[rows])
        query_rows = self.caption_rows[starts + offsets]
        query = torch.from_numpy(captions[query_rows])

        if self.baseline == "text-only":
            gallery_rows = self.caption_rows[starts]
            return PairBatch(rows, query, torch.from_numpy(captions[gallery_rows]), query_rows, gallery_rows)

        gallery = torch.from_numpy(self.features["video_features"][rows].mean(axis=1))
        return PairBatch(rows, query, gallery, query_rows)


class RetrievalHead(nn.Module):
    """Share a linear projection within a modality and normalize each embedding."""

    def __init__(self, baseline):
        super().__init__()
        if baseline not in BASELINES:
            raise ValueError(f"Unknown baseline: {baseline}")
        self.baseline = baseline
        query_dim = VIDEO_DIM if baseline == "video-only" else TEXT_DIM
        self.query_projection = nn.Linear(query_dim, EMBEDDING_DIM)
        self.video_projection = nn.Linear(VIDEO_DIM, EMBEDDING_DIM) if baseline == "multimodal" else None

    def encode_query(self, features):
        return F.normalize(self.query_projection(features), dim=-1)

    def encode_gallery(self, features):
        if self.video_projection is None:
            return self.encode_query(features)
        return F.normalize(self.video_projection(features), dim=-1)

    def forward(self, query, gallery):
        """Return cosine similarities with queries on rows and gallery items on columns."""
        return self.encode_query(query) @ self.encode_gallery(gallery).T

    def loss(self, query, gallery):
        """Use the diagonal as positives for an aligned batch of distinct clips."""
        if len(query) != len(gallery) or len(query) < 2:
            raise ValueError("Contrastive loss requires aligned pairs and in-batch negatives")
        logits = self(query, gallery) / TEMPERATURE
        targets = torch.arange(len(query), device=query.device)
        query_loss = F.cross_entropy(logits, targets)
        if self.baseline == "multimodal":
            gallery_loss = F.cross_entropy(logits.T, targets)
            return (query_loss + gallery_loss) / 2
        return query_loss

    def save_checkpoint(self, path):
        torch.save({"baseline": self.baseline, "state_dict": self.state_dict()}, path)

    @classmethod
    def load_checkpoint(cls, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(checkpoint["baseline"])
        model.load_state_dict(checkpoint["state_dict"])
        return model.eval()


def positive_ranks(scores, positive_columns):
    """Compute 1-based ranks, breaking exact ties by gallery order."""
    positives = scores.gather(1, positive_columns[:, None])
    columns = torch.arange(scores.shape[1], device=scores.device)
    ahead = (scores > positives) | ((scores == positives) & (columns < positive_columns[:, None]))
    return 1 + ahead.sum(dim=1)


def retrieval_metrics(ranks, gallery_size):
    """Summarize one-based ranks for a complete retrieval gallery."""
    ranks = np.asarray(ranks)
    hits = {str(k): int(np.count_nonzero(ranks <= k)) for k in RECALL_CUTOFFS}
    return {
        "queries": len(ranks),
        "gallery_size": gallery_size,
        "top_k_hits": hits,
        **{f"recall@{k}": 100 * count / len(ranks) for k, count in hits.items()},
        "median_rank": float(np.median(ranks)),
    }
