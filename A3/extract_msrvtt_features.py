"""Build and verify the shared frozen MSR-VTT feature cache."""

import argparse
import csv
import hashlib
import json
import platform
import random
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")
SEED = 42
PILOT_SIZE = 500
FRAMES = 8
VIDEO_DIM = 512
TEXT_DIM = 384
VIDEO_BATCH = 8  # clips, or 64 frames
TEXT_BATCH = 128
TEXT_LIMIT = 256
TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TEXT_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
RECIPE = {
    "video_model": "torchvision/resnet18:IMAGENET1K_V1",
    "frame_sampling": "8 nearest integer indices from linspace(0, decoded_frames - 1, 8)",
    "video_output": "average-pool output before the ImageNet classifier",
    "text_model": TEXT_MODEL,
    "text_revision": TEXT_REVISION,
    "text_output": "attention-mask mean-pooled, L2-normalized embeddings",
    "text_max_tokens": TEXT_LIMIT,
    "feature_dtype": "float32",
}
ARRAYS = (
    "clip_ids", "sentence_ids", "caption_clip_indices", "frame_indices",
    "video_features", "caption_features",
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def frame_indices(frame_count):
    if frame_count < FRAMES:
        raise ValueError(f"Expected at least {FRAMES} frames, found {frame_count}")
    return np.rint(np.linspace(0, frame_count - 1, FRAMES)).astype(np.int32)


def load_manifests(root, stage):
    manifests = {}
    source_hashes = {}
    for split in ("train",) if stage == "pilot" else SPLITS:
        clip_file = root / f"{split}_clips.csv"
        caption_file = root / f"{split}_captions.csv"
        source_hashes.update({path.name: sha256(path) for path in (clip_file, caption_file)})
        clips, captions = read_csv(clip_file), read_csv(caption_file)
        clip_ids = {row["video_id"] for row in clips}
        if len(clip_ids) != len(clips) or any(row["split"] != split for row in clips):
            raise ValueError(f"Duplicate or wrong-split clip in {clip_file}")
        if {row["video_id"] for row in captions} != clip_ids:
            raise ValueError(f"Missing clip or caption join in {caption_file}")
        if stage == "pilot":
            selected = sorted(random.Random(SEED).sample(range(len(clips)), PILOT_SIZE))
            clips = [clips[index] for index in selected]
            selected_ids = {row["video_id"] for row in clips}
            captions = [row for row in captions if row["video_id"] in selected_ids]
        manifests[split] = clips, captions

    video_ids = [row["video_id"] for clips, _ in manifests.values() for row in clips]
    sentence_ids = [int(row["sen_id"]) for _, captions in manifests.values() for row in captions]
    if len(set(video_ids)) != len(video_ids) or len(set(sentence_ids)) != len(sentence_ids):
        raise ValueError("Video and sentence IDs must each be unique across the cache")
    return manifests, source_hashes


def manifest_arrays(clips, captions):
    clip_ids = np.array([row["video_id"] for row in clips], dtype=str)
    clip_lookup = {clip_id: index for index, clip_id in enumerate(clip_ids)}
    return {
        "clip_ids": clip_ids,
        "sentence_ids": np.array([int(row["sen_id"]) for row in captions], dtype=np.int64),
        "caption_clip_indices": np.array([clip_lookup[row["video_id"]] for row in captions], dtype=np.int32),
        "frame_indices": np.stack([frame_indices(int(row["frames"])) for row in clips]),
    }


def load_features(cache, split):
    """Memory-map a published split. Caption rows point to video rows via caption_clip_indices."""
    folder = Path(cache) / split
    return {name: np.load(folder / f"{name}.npy", mmap_mode="r", allow_pickle=False) for name in ARRAYS}


def verify_cache(cache, stage, manifests, source_hashes):
    report = json.loads((cache / "report.json").read_text(encoding="utf-8"))
    if (report["stage"], report["recipe"], report["source_csv_sha256"]) != (stage, RECIPE, source_hashes):
        raise ValueError(f"Cache recipe or source CSVs changed: {cache}")
    if stage == "pilot" and report.get("selection_seed") != SEED:
        raise ValueError(f"Cache selection seed changed: {cache}")

    for split, (clips, captions) in manifests.items():
        arrays = load_features(cache, split)
        for name, expected in manifest_arrays(clips, captions).items():
            if not np.array_equal(arrays[name], expected):
                raise ValueError(f"{split}/{name}: IDs or sampled frame indices differ from the CSVs")
        for name, shape in (("video_features", (len(clips), FRAMES, VIDEO_DIM)),
                            ("caption_features", (len(captions), TEXT_DIM))):
            values = arrays[name]
            if values.shape != shape or values.dtype != np.float32:
                raise ValueError(f"{split}/{name}: expected float32 {shape}, found {values.dtype} {values.shape}")
            for start in range(0, len(values), 4096):
                chunk = values[start:start + 4096]
                if not np.isfinite(chunk).all():
                    raise ValueError(f"{split}/{name}: non-finite features")
                if name == "caption_features" and not np.allclose(np.linalg.norm(chunk, axis=1), 1, atol=1e-5):
                    raise ValueError(f"{split}/{name}: caption embeddings must have unit norm")
        for name in ARRAYS:
            if sha256(cache / split / f"{name}.npy") != report["splits"][split]["array_sha256"][name]:
                raise ValueError(f"{split}/{name}: file checksum did not match")
    return report


def decode_clip(path, indices, frame_count):
    import av

    samples = []
    targets = set(indices)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        stream.codec_context.options = {"err_detect": "explode"}
        decoded = 0
        for index, frame in enumerate(container.decode(stream)):
            decoded += 1
            if frame.is_corrupt:
                raise ValueError(f"Corrupt frame {index} in {path}")
            if index in targets:
                samples.append(frame.to_ndarray(format="rgb24"))
    if decoded != frame_count or len(samples) != FRAMES:
        raise ValueError(f"{path}: decoded {decoded}/{frame_count} frames and sampled {len(samples)}/{FRAMES}")
    return np.stack(samples)


def batches(indices, size):
    for start in range(0, len(indices), size):
        yield indices[start:start + size]


def copy_pilot_rows(target, ids, pilot, feature_name, id_name):
    if pilot is None:
        return np.arange(len(ids))
    lookup = {value: index for index, value in enumerate(ids)}
    selected = np.array([lookup[value] for value in pilot[id_name]])
    target[selected] = pilot[feature_name]
    if not np.array_equal(target[selected], pilot[feature_name]):
        raise ValueError(f"Copied pilot rows differ for {feature_name}")
    needs_encoding = np.ones(len(ids), dtype=bool)
    needs_encoding[selected] = False
    return np.flatnonzero(needs_encoding)


def extract_split(folder, root, clips, captions, encoders, executor, pilot):
    import torch
    import torch.nn.functional as F

    video_model, preprocess, text_model, tokenizer = encoders
    folder.mkdir(parents=True)
    arrays = manifest_arrays(clips, captions)
    for name, values in arrays.items():
        np.save(folder / f"{name}.npy", values, allow_pickle=False)

    video = np.lib.format.open_memmap(folder / "video_features.npy", mode="w+", dtype=np.float32,
                                      shape=(len(clips), FRAMES, VIDEO_DIM))
    text = np.lib.format.open_memmap(folder / "caption_features.npy", mode="w+", dtype=np.float32,
                                     shape=(len(captions), TEXT_DIM))
    video_rows = copy_pilot_rows(video, arrays["clip_ids"], pilot, "video_features", "clip_ids")
    text_rows = copy_pilot_rows(text, arrays["sentence_ids"], pilot, "caption_features", "sentence_ids")

    def decode(index):
        clip = clips[index]
        return decode_clip(root / clip["video_path"], arrays["frame_indices"][index], int(clip["frames"]))

    start = time.perf_counter()
    with torch.inference_mode():
        for done, rows in enumerate(batches(video_rows, VIDEO_BATCH), 1):
            decoded = list(executor.map(decode, rows))
            pixels = torch.from_numpy(np.concatenate(decoded)).to("cuda").permute(0, 3, 1, 2)
            inputs = preprocess(pixels).contiguous(memory_format=torch.channels_last)
            video[rows] = video_model(inputs).cpu().numpy().reshape(len(rows), FRAMES, VIDEO_DIM)
            if done % 125 == 0 or done * VIDEO_BATCH >= len(video_rows):
                print(f"{folder.name} video: {min(done * VIDEO_BATCH, len(video_rows)):,}/{len(video_rows):,} encoded", flush=True)
    video.flush()
    video_seconds = time.perf_counter() - start
    del video

    start = time.perf_counter()
    truncated = 0
    max_length = 0
    with torch.inference_mode():
        for done, rows in enumerate(batches(text_rows, TEXT_BATCH), 1):
            sentences = [captions[index]["caption"] for index in rows]
            tokens = tokenizer(sentences, truncation=False, verbose=False)
            lengths = [len(ids) for ids in tokens["input_ids"]]
            max_length = max(max_length, max(lengths))
            truncated += sum(length > TEXT_LIMIT for length in lengths)
            if max(lengths) > TEXT_LIMIT:
                tokens = tokenizer(sentences, truncation=True, max_length=TEXT_LIMIT)
            inputs = tokenizer.pad(tokens, padding=True, return_tensors="pt").to("cuda")
            hidden = text_model(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            text[rows] = F.normalize(pooled, dim=1).cpu().numpy()
            if done % 125 == 0 or done * TEXT_BATCH >= len(text_rows):
                print(f"{folder.name} text: {min(done * TEXT_BATCH, len(text_rows)):,}/{len(text_rows):,} encoded", flush=True)
    text.flush()
    text_seconds = time.perf_counter() - start
    del text

    return {
        "clips": len(clips), "captions": len(captions),
        "video_shape": [len(clips), FRAMES, VIDEO_DIM], "caption_shape": [len(captions), TEXT_DIM],
        "clips_encoded": len(video_rows), "captions_encoded": len(text_rows),
        "video_seconds": video_seconds, "text_seconds": text_seconds,
        "new_captions_truncated": truncated, "new_captions_max_tokens": max_length,
        "array_sha256": {name: sha256(folder / f"{name}.npy") for name in ARRAYS},
    }


def build_cache(root, cache, stage, manifests, source_hashes, workers):
    pilot = pilot_report = None
    if stage == "full":
        pilot_path = cache.parent / "pilot"
        pilot_report = verify_cache(pilot_path, "pilot", *load_manifests(root, "pilot"))
        pilot = load_features(pilot_path, "train")

    start = time.perf_counter()
    import av
    import torch
    import torchvision
    import transformers
    from torchvision.models import ResNet18_Weights, resnet18
    from transformers import AutoModel, AutoTokenizer

    torch.cuda.reset_peak_memory_stats()
    av.logging.set_level(av.logging.ERROR)
    weights = ResNet18_Weights.IMAGENET1K_V1
    video_model = resnet18(weights=weights)
    video_model.fc = torch.nn.Identity()
    video_model = video_model.requires_grad_(False).eval().to("cuda", memory_format=torch.channels_last)
    text_model = AutoModel.from_pretrained(TEXT_MODEL, revision=TEXT_REVISION, use_safetensors=True)
    text_model = text_model.requires_grad_(False).eval().to("cuda")
    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL, revision=TEXT_REVISION)
    encoders = video_model, weights.transforms(), text_model, tokenizer
    report = {
        "stage": stage, "recipe": RECIPE, "source_csv_sha256": source_hashes,
        "setup_seconds": time.perf_counter() - start,
        "gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda,
        "video_batch_clips": VIDEO_BATCH, "text_batch_captions": TEXT_BATCH, "decode_workers": workers,
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__,
                     "transformers": transformers.__version__, "pyav": av.__version__, "numpy": np.__version__},
        "splits": {},
    }
    if stage == "pilot":
        report["selection_seed"] = SEED
    else:
        report["reused_pilot_report_sha256"] = sha256(cache.parent / "pilot" / "report.json")
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache.parent, prefix=f".{stage}-") as temporary:
        staged = Path(temporary) / stage
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for split, (clips, captions) in manifests.items():
                stats = extract_split(staged / split, root, clips, captions, encoders, executor,
                                      pilot if split == "train" else None)
                pilot_stats = pilot_report["splits"][split] if pilot_report and split == "train" else {}
                stats["captions_truncated"] = stats["new_captions_truncated"] + pilot_stats.get("captions_truncated", 0)
                stats["captions_max_tokens"] = max(stats["new_captions_max_tokens"], pilot_stats.get("captions_max_tokens", 0))
                report["splits"][split] = stats
        torch.cuda.synchronize()
        report["peak_gpu_allocated_bytes"] = torch.cuda.max_memory_allocated()
        report["peak_gpu_reserved_bytes"] = torch.cuda.max_memory_reserved()
        report["seconds_through_feature_write_and_hash"] = time.perf_counter() - start
        report_file = staged / "report.json"
        report_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        verify_cache(staged, stage, manifests, source_hashes)
        report["wall_seconds_through_validation"] = time.perf_counter() - start
        report_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        staged.rename(cache)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "full"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "output/a3/msrvtt")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    cache = args.root / "feature_cache" / args.stage
    manifests, source_hashes = load_manifests(args.root, args.stage)
    if args.verify_only or cache.exists():
        report = verify_cache(cache, args.stage, manifests, source_hashes)
        print(f"Verified existing {args.stage} cache at {cache}")
    else:
        report = build_cache(args.root, cache, args.stage, manifests, source_hashes, args.workers)
        print(f"Published verified {args.stage} cache at {cache}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
