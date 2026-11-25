"""Cleaned MSR-VTT manifests, deterministic sampling, and raw-input batches."""

import hashlib
import json
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .extract_msrvtt_features import (
    TEXT_LIMIT,
    TEXT_MODEL,
    TEXT_REVISION,
    load_features,
    load_manifests,
    sha256,
)


def inspect_dataset(root):
    manifests, hashes = load_manifests(root, "full")
    source_splits = {}
    for split, (clips, captions) in manifests.items():
        unique_text = set()
        for row in captions:
            normalized = " ".join(row["caption"].split()).casefold()
            key = (row["video_id"], normalized)
            if not normalized or key in unique_text:
                raise ValueError(f"Empty or duplicate caption: {row['sen_id']}")
            unique_text.add(key)
        for clip in clips:
            source = clip["source_id"]
            if source and source_splits.setdefault(source, split) != split:
                raise ValueError(f"Source video crosses splits: {source}")
            if not (root / clip["video_path"]).is_file():
                raise FileNotFoundError(root / clip["video_path"])
            if clip["average_frame_rate"] != "3/1":
                raise ValueError(f"Unexpected frame rate for {clip['video_id']}")
    return manifests, hashes


def sample_frames(total, count, segments=False):
    if total < count or count < 2 or (segments and count % 2):
        raise ValueError(f"Cannot sample {count} distinct frames from {total}")
    return tuple(np.rint(np.linspace(0, total - 1, count)).astype(int).tolist())


def decode_frames(path, indices, expected):
    import av

    frames = []
    targets = set(indices)
    decoded = 0
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if container.streams.audio or (stream.width, stream.height) != (298, 224):
            raise ValueError(f"Unexpected video format: {path}")
        stream.codec_context.thread_count = 1
        stream.codec_context.options = {"err_detect": "explode"}
        for index, frame in enumerate(container.decode(stream)):
            decoded += 1
            if frame.is_corrupt:
                raise ValueError(f"Corrupt frame {index} in {path}")
            if index in targets:
                frames.append(frame.to_ndarray(format="rgb24"))
    if decoded != expected or len(frames) != len(indices):
        raise ValueError(f"{path}: decoded {decoded}/{expected}, sampled {len(frames)}/{len(indices)}")
    return np.stack(frames)


def atomic_numpy(path, write, *args, **kwargs):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            write(stream, *args, **kwargs)
            stream.close()
            temporary.replace(path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def token_cache(folder, caption_hash, captions, text_limit=TEXT_LIMIT, clip_source=None):
    from transformers import AutoTokenizer

    model_key = TEXT_MODEL + ":" + TEXT_REVISION
    if clip_source:
        model_key = "clip:" + json.dumps(clip_source["input_sha256"], sort_keys=True)
    key = hashlib.sha256(f"{model_key}:{text_limit}:{caption_hash}".encode()).hexdigest()
    path = folder / f"tokens-{key}.npz"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        tokenizer = (AutoTokenizer.from_pretrained(clip_source["path"], local_files_only=True) if clip_source else
                     AutoTokenizer.from_pretrained(TEXT_MODEL, revision=TEXT_REVISION))
        tokens = []
        for start in range(0, len(captions), 2048):
            text = [row["caption"] for row in captions[start:start + 2048]]
            tokens.extend(tokenizer(text, truncation=False, verbose=False)["input_ids"])
        lengths = np.array([min(len(ids), text_limit) for ids in tokens], dtype=np.int16)
        ids = np.full((len(tokens), lengths.max()), tokenizer.pad_token_id, dtype=np.int32)
        for index, (sequence, length) in enumerate(zip(tokens, lengths)):
            ids[index, :length] = sequence[:length]
            if len(sequence) > text_limit:
                ids[index, length - 1] = tokenizer.eos_token_id if clip_source else tokenizer.sep_token_id
        atomic_numpy(path, np.savez_compressed, ids=ids, lengths=lengths,
                     truncated=sum(len(sequence) > text_limit for sequence in tokens),
                     sentence_ids=np.array([int(row["sen_id"]) for row in captions], dtype=np.int64))
    with np.load(path, allow_pickle=False) as cache:
        if not np.array_equal(cache["sentence_ids"], [int(row["sen_id"]) for row in captions]):
            raise ValueError(f"Caption IDs differ in {path}")
        return cache["ids"], cache["lengths"], {"sha256": sha256(path), "truncated": int(cache["truncated"])}


def cycle_caption_rows(rows, epoch, count):
    if count == 0 or count >= len(rows):
        return rows
    start = (epoch * count) % len(rows)
    return [rows[(start + offset) % len(rows)] for offset in range(count)]


def stratified_frames(total, count, rng):
    edges = np.linspace(0, total, count + 1, dtype=int)
    return tuple(rng.integers(edges[:-1], edges[1:]).tolist())


def augment_clip(video, image_size, rng):
    from torchvision.transforms import functional as image_ops

    frames = torch.from_numpy(video).permute(0, 3, 1, 2)
    height, width = video.shape[1:3]
    # Keep the source aspect ratio in the crop and share every sampled parameter across frames.
    ratio = rng.uniform(0.8, 1.0) ** 0.5
    crop_h, crop_w = round(height * ratio), round(width * ratio)
    top, left = rng.integers(0, [height - crop_h + 1, width - crop_w + 1]).tolist()
    frames = image_ops.resized_crop(frames, top, left, crop_h, crop_w, [image_size, image_size], antialias=True)
    for adjust in (image_ops.adjust_brightness, image_ops.adjust_contrast, image_ops.adjust_saturation):
        frames = adjust(frames, float(rng.uniform(0.9, 1.1)))
    return frames.permute(0, 2, 3, 1).numpy()


class ClipBatches:
    """Shuffle distinct video IDs and rebalance the last pair if needed."""

    def __init__(self, rows, batch_size, seed, gallery=False):
        self.rows, self.batch_size, self.seed, self.gallery = np.asarray(rows), batch_size, seed, gallery
        self.epoch = 0
        self.start_batch = 0
        if not gallery and (len(rows) < 2 or batch_size < 2 or (batch_size == 2 and len(rows) % 2)):
            raise ValueError("A training batch needs at least two distinct videos and no singleton tail")

    def __len__(self):
        return (len(self.rows) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        rows = self.rows
        if not self.gallery:
            rows = np.random.default_rng([self.seed, self.epoch]).permutation(rows)
        start = 0
        batch_index = 0
        while start < len(rows):
            end = min(start + self.batch_size, len(rows))
            if not self.gallery and len(rows) - end == 1:
                end -= 1
            if batch_index >= self.start_batch:
                yield [(int(row), -1 if self.gallery else self.epoch) for row in rows[start:end]]
            start = end
            batch_index += 1


class RetrievalData(Dataset):
    def __init__(self, config, split, manifests, hashes):
        self.root = Path(config["root"])
        self.clips, self.captions = manifests[split]
        self.frames = config["frames"]
        self.task, self.per_video = config["model"], config["captions"]
        self.seed = config["seed"]
        self.image_size = config.get("image_size", 224)
        self.stratified = config.get("stratified_train_frames", False)
        self.augment = config.get("clip_augmentation", False)
        self.canonical_counts_toward_limit = config.get("canonical_counts_toward_limit", False)
        self.frame_folder = None
        cache_root = config.get("training_frame_cache", config["frame_cache"]) if split == "train" else config["frame_cache"]
        if cache_root and self.task != "text-only":
            media_hash = sha256(self.root / "media_audit.json")
            self.frame_folder = Path(cache_root) / f"rgb24-{self.frames}-{media_hash[:16]}"
            self.frame_folder.mkdir(parents=True, exist_ok=True)
        self.cached = config["feature_cache"]
        self.features = None
        self.clip_ids = [row["video_id"] for row in self.clips]
        index_by_id = {clip: index for index, clip in enumerate(self.clip_ids)}
        self.caption_clips = np.array([index_by_id[row["video_id"]] for row in self.captions], dtype=np.int64)
        self.sentence_ids = np.array([int(row["sen_id"]) for row in self.captions], dtype=np.int64)
        grouped = defaultdict(list)
        for index in np.argsort(self.sentence_ids):
            grouped[self.caption_clips[index]].append(int(index))
        self.grouped = [grouped[index] for index in range(len(self.clips))]
        self.canonical = np.array([group[0] for group in self.grouped])
        if self.task == "text-only" and min(map(len, self.grouped)) < 2:
            raise ValueError(f"{split} has a clip with fewer than two captions")
        self.indices = [sample_frames(int(row["frames"]), self.frames, self.task == "video-only")
                        for row in self.clips] if self.task != "text-only" else []
        self.split = split
        self.tokens = self.lengths = self.token_info = None
        if not self.cached and self.task != "video-only":
            self.tokens, self.lengths, self.token_info = token_cache(
                Path(config["token_cache"]), hashes[f"{split}_captions.csv"], self.captions,
                config.get("max_text_length", TEXT_LIMIT), config.get("clip_weights"))

    def get_features(self):
        if self.features is None:
            self.features = load_features(self.cached, self.split)
            for name, expected in (("clip_ids", self.clip_ids), ("sentence_ids", self.sentence_ids),
                                   ("caption_clip_indices", self.caption_clips)):
                if not np.array_equal(self.features[name], expected):
                    raise ValueError(f"Feature cache disagrees with the {self.split} manifest: {name}")
            if self.indices and not np.array_equal(self.features["frame_indices"], self.indices):
                raise ValueError(f"Feature cache frame sampling differs for {self.split}")
        return self.features

    def text_batch(self, rows):
        if self.cached:
            return {"text_features": torch.from_numpy(self.get_features()["caption_features"][rows])}
        lengths = self.lengths[rows]
        width = int(lengths.max())
        return {"input_ids": torch.from_numpy(self.tokens[rows, :width].astype(np.int64)),
                "attention_mask": torch.from_numpy(np.arange(width) < lengths[:, None])}

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, item):
        row, epoch = item
        begin = time.perf_counter()
        video = None
        if self.task != "text-only":
            clip = self.clips[row]
            if self.cached:
                video = self.get_features()["video_features"][row]
            else:
                rng = np.random.default_rng([self.seed, epoch, row]) if epoch >= 0 and (self.stratified or self.augment) else None
                total = int(clip["frames"])
                path = self.frame_folder / f"{clip['video_id']}.npy" if self.frame_folder else None
                if self.stratified and epoch >= 0:
                    video = decode_frames(self.root / clip["video_path"], stratified_frames(total, self.frames, rng), total)
                elif path is not None and path.exists():
                    video = np.load(path, allow_pickle=False)
                    if video.shape != (self.frames, 224, 298, 3) or video.dtype != np.uint8:
                        raise ValueError(f"Unexpected cached RGB data in {path}")
                else:
                    video = decode_frames(self.root / clip["video_path"], self.indices[row], total)
                    if path is not None:
                        atomic_numpy(path, np.save, video, allow_pickle=False)
                if self.augment and epoch >= 0:
                    video = augment_clip(video, self.image_size, rng)
        captions = []
        if self.task == "text-only":
            captions = [int(self.canonical[row])]
            if epoch >= 0:
                count = self.per_video - 1 if self.per_video and self.canonical_counts_toward_limit else self.per_video
                captions += cycle_caption_rows(self.grouped[row][1:], epoch, count)
        elif self.task != "video-only" and epoch >= 0:
            captions = cycle_caption_rows(self.grouped[row], epoch, self.per_video)
        return row, video, captions, time.perf_counter() - begin

    def collate(self, items):
        start = time.perf_counter()
        rows, videos, groups, times = zip(*items)
        caption_rows = np.array([index for group in groups for index in group], dtype=np.int64)
        batch = {"video_rows": torch.tensor(rows), "caption_rows": torch.from_numpy(caption_rows),
                 "decode_worker_seconds": sum(times)}
        if videos[0] is not None:
            batch["video"] = torch.from_numpy(np.stack(videos))
        if len(caption_rows):
            batch.update(self.text_batch(caption_rows))
            batch["caption_clips"] = torch.from_numpy(self.caption_clips[caption_rows])
            batch["canonical"] = torch.from_numpy(np.isin(caption_rows, self.canonical[list(rows)]))
        batch["collate_worker_seconds"] = time.perf_counter() - start
        return batch

    def query_rows(self):
        rows = np.arange(len(self.captions))
        if self.task == "text-only":
            rows = rows[~np.isin(rows, self.canonical)]
        return rows


def make_loader(data, sampler, workers, pin):
    generator = torch.Generator().manual_seed(sampler.seed)
    if workers:
        return DataLoader(data, batch_sampler=sampler, collate_fn=data.collate, num_workers=workers,
                          pin_memory=pin, persistent_workers=True, prefetch_factor=2, generator=generator)
    return DataLoader(data, batch_sampler=sampler, collate_fn=data.collate, pin_memory=pin, generator=generator)


def check_feature_report(path, hashes):
    from .extract_msrvtt_features import RECIPE

    path = Path(path) / "report.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    if (report["stage"], report["recipe"], report["source_csv_sha256"]) != ("full", RECIPE, hashes):
        raise ValueError(f"Incompatible frozen feature cache: {path}")
    return sha256(path)
