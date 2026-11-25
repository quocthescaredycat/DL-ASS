"""Prepare local MSR-VTT clip and caption manifests without running training."""

import argparse
import csv
import hashlib
import io
import json
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from zipfile import ZipFile

VIDEO_SHA256 = "be4935000f7f9470ff9852d833b2ec808fcfaeb5beb3b2c08d25894b59352196"
ANNOTATION_SHA256 = {
    "train_val_videodatainfo.json": "542997a95196eb7983c16860ad416c7b32c6c07236bcf189cbfae904ea2e8335",
    "test_videodatainfo.json.zip": "0871bbe19dc9c13edeef4af5d7be39600a2e2b7d967e0206bb5911d633af24a0",
}
SPLIT_COUNTS = {"train": 6513, "val": 497, "test": 2990}
SPLIT_PRIORITY = {split: index for index, split in enumerate(SPLIT_COUNTS)}


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def source_id(url):
    parsed = urlsplit(url)
    ids = parse_qs(parsed.query).get("v", [])
    if parsed.hostname != "www.youtube.com" or len(ids) != 1 or not re.fullmatch(r"[\w-]{11}", ids[0]):
        raise ValueError(f"Unrecognized source URL: {url}")
    return ids[0]


def load_annotations(root):
    for name, expected in ANNOTATION_SHA256.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected annotation SHA-256: {name}")
    training = read_json(root / "train_val_videodatainfo.json")
    with ZipFile(root / "test_videodatainfo.json.zip") as bundle:
        testing = json.loads(bundle.read("test_videodatainfo.json"))
    videos = training["videos"] + testing["videos"]
    captions = training["sentences"] + testing["sentences"]
    for video in videos:
        if video["split"] == "validate":
            video["split"] = "val"
    if Counter(row["split"] for row in videos) != SPLIT_COUNTS:
        raise ValueError("Original split counts do not match")
    if len({row["video_id"] for row in videos}) != len(videos):
        raise ValueError("Found duplicate clip IDs in the original split")
    if len({row["sen_id"] for row in captions}) != len(captions):
        raise ValueError("Found duplicate sentence IDs in the original annotations")
    return videos, captions


def audit_media(root, workers):
    import av

    av.logging.set_level(av.logging.ERROR)
    archive = root / "MSRVTT_Videos.zip"
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != VIDEO_SHA256:
        raise ValueError(f"Unexpected video archive SHA-256: {digest}")

    with ZipFile(archive) as bundle:
        media_paths = defaultdict(list)
        for member in bundle.infolist():
            if member.is_dir():
                continue
            if not re.fullmatch(r"video/video\d+\.mp4", member.filename):
                raise ValueError(f"Unexpected archive member: {member.filename}")
            media_paths[Path(member.filename).stem].append(member)

        def decode(entry):
            clip_id, members = entry
            row = {"video_id": clip_id, "status": "ok"}
            if len(members) != 1:
                return {**row, "status": "duplicate_member", "entries": len(members)}
            name = members[0].filename
            payload = bundle.read(members[0])
            row.update(path=name, sha256=hashlib.sha256(payload).hexdigest())
            frames = 0
            pixels = hashlib.sha256()
            try:
                with av.open(io.BytesIO(payload), mode="r") as container:
                    if not container.streams.video:
                        return {**row, "status": "no_video_stream"}
                    stream = container.streams.video[0]
                    stream.codec_context.thread_count = 1
                    stream.codec_context.options = {"err_detect": "explode"}
                    row.update(
                        width=stream.width, height=stream.height,
                        expected_frames=stream.frames, average_frame_rate=str(stream.average_rate),
                    )
                    for frame in container.decode(stream):
                        frames += 1
                        if frame.is_corrupt:
                            return {**row, "status": "corrupt_frame", "decoded_frames": frames}
                        pixels.update(frame.to_ndarray(format="yuv420p"))
            except av.FFmpegError as error:
                return {**row, "status": "decode_error", "decoded_frames": frames, "error": str(error)}
            row["decoded_frames"] = frames
            if not frames:
                row["status"] = "no_frames"
            elif row["expected_frames"] and frames != row["expected_frames"]:
                row["status"] = "frame_count_mismatch"
            row["decoded_sha256"] = pixels.hexdigest()
            destination = root / name
            destination.write_bytes(payload)
            return row

        (root / "video").mkdir(exist_ok=True)
        rows = []
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for index, row in enumerate(executor.map(decode, media_paths.items()), 1):
                rows.append(row)
                if index % 500 == 0:
                    print(f"Audited {index:,}/{len(media_paths):,} clips", flush=True)
    write_json(root / "media_audit.json", {"archive_sha256": digest, "pyav": av.__version__, "clips": rows})
    print(dict(Counter(row["status"] for row in rows)), flush=True)


def create_manifests(root):
    videos, captions = load_annotations(root)
    audit = read_json(root / "media_audit.json")
    if audit["archive_sha256"] != VIDEO_SHA256:
        raise ValueError("The media audit was generated from a different archive")
    media = {row["video_id"]: row for row in audit["clips"]}
    clips = {}
    groups = defaultdict(set)
    for row in videos:
        clip_id = row["video_id"]
        source = source_id(row["url"])
        clips[clip_id] = {
            "video_id": clip_id,
            "split": row["split"],
            "source_id": source,
            "category": row["category"],
            "start_sec": row["start time"],
            "end_sec": row["end time"],
        }
        groups[source].add(row["split"])

    excluded_clips = {}
    media_ready = []
    for clip in clips.values():
        clip_id = clip["video_id"]
        stats = media.get(clip_id, {"status": "missing"})
        if stats["status"] != "ok":
            excluded_clips[clip_id] = (stats["status"], "")
            continue
        if not (root / stats["path"]).is_file():
            raise FileNotFoundError(root / stats["path"])
        assigned_split = max(groups[clip["source_id"]], key=SPLIT_PRIORITY.__getitem__)
        if assigned_split != clip["split"]:
            excluded_clips[clip_id] = ("source_crosses_split", assigned_split)
            continue
        clip.update(
            video_path=stats["path"], frames=stats["decoded_frames"],
            average_frame_rate=stats["average_frame_rate"],
        )
        media_ready.append(clip)

    retained = {}
    seen = {}
    duplicate_matches = []
    ordered = sorted(
        media_ready,
        key=lambda row: (-SPLIT_PRIORITY[row["split"]], int(row["video_id"][5:])),
    )
    for clip in ordered:
        clip_id = clip["video_id"]
        stats = media[clip_id]
        keys = {
            "duplicate_file": stats["sha256"],
            "duplicate_decoded_frames": (stats["width"], stats["height"], stats["decoded_sha256"]),
            "duplicate_source_interval": (clip["source_id"], clip["start_sec"], clip["end_sec"]),
        }
        matches = {kind: seen[kind, value] for kind, value in keys.items() if (kind, value) in seen}
        if matches:
            kind, retained_id = next(iter(matches.items()))
            excluded_clips[clip_id] = (kind, retained_id)
            duplicate_matches.append({"excluded_video_id": clip_id, **matches})
            continue
        for kind, value in keys.items():
            seen[kind, value] = clip_id
        retained[clip_id] = clip

    clip_fields = ("video_id", "split", "source_id", "category", "start_sec", "end_sec",
                   "video_path", "frames", "average_frame_rate")
    caption_fields = ("video_id", "sen_id", "caption")
    raw_pairs = Counter()
    eligible_captions = defaultdict(list)
    excluded_captions = []
    seen_captions = {}
    for caption in sorted(captions, key=lambda row: row["sen_id"]):
        clip_id = caption["video_id"]
        sentence_id = caption["sen_id"]
        text = " ".join(caption["caption"].split())
        split = clips.get(clip_id, {}).get("split", "unmatched")
        raw_pairs[split] += 1
        key = (clip_id, text.casefold())
        if split == "unmatched":
            reason, retained_id = "unknown_video_id", ""
        elif not text:
            reason, retained_id = "empty_caption", ""
        elif clip_id in excluded_clips:
            reason, retained_id = "excluded_clip", ""
        elif key in seen_captions:
            reason, retained_id = "duplicate_caption", seen_captions[key]
        else:
            seen_captions[key] = sentence_id
            eligible_captions[clip_id].append({**caption, "caption": text})
            continue
        excluded_captions.append({
            "video_id": clip_id, "sen_id": sentence_id, "split": split,
            "reason": reason, "retained_sen_id": retained_id,
        })

    for clip_id in list(retained):
        if not eligible_captions[clip_id]:
            excluded_clips[clip_id] = ("no_eligible_captions", "")
            del retained[clip_id]

    summary = {
        "archive_sha256": VIDEO_SHA256,
        "annotation_sha256": ANNOTATION_SHA256,
        "media_status": dict(Counter(row["status"] for row in media.values())),
        "unannotated_media": sorted(media.keys() - clips.keys()),
        "decoded_frames": sum(row.get("decoded_frames", 0) for row in media.values()),
        "media_formats": [
            {"width": width, "height": height, "average_frame_rate": rate, "count": count}
            for (width, height, rate), count in Counter(
                (row["width"], row["height"], row["average_frame_rate"])
                for row in media.values() if row["status"] == "ok"
            ).items()
        ],
        "unique_sources": len(groups),
        "cross_split_sources": {source: sorted(splits) for source, splits in groups.items() if len(splits) > 1},
        "duplicate_clip_matches": duplicate_matches,
        "unmatched_captions": raw_pairs["unmatched"],
        "empty_captions": sum(not row["caption"].strip() for row in captions),
        "splits": {},
    }
    write_csv(root / "excluded_clips.csv", ("video_id", "split", "reason", "reference"), (
        {"video_id": clip_id, "split": clips[clip_id]["split"], "reason": reason, "reference": reference}
        for clip_id, (reason, reference) in excluded_clips.items()
    ))
    write_csv(
        root / "excluded_captions.csv",
        ("video_id", "sen_id", "split", "reason", "retained_sen_id"),
        excluded_captions,
    )
    rng = random.Random(42)
    review = []
    for split, raw_clips in SPLIT_COUNTS.items():
        split_clips = sorted(
            (clip for clip in retained.values() if clip["split"] == split),
            key=lambda row: int(row["video_id"][5:]),
        )
        pairs = [caption for clip in split_clips for caption in eligible_captions[clip["video_id"]]]
        write_csv(root / f"{split}_clips.csv", clip_fields, split_clips)
        write_csv(root / f"{split}_captions.csv", caption_fields, pairs)
        summary["splits"][split] = {
            "raw_clips": raw_clips, "raw_captions": raw_pairs[split],
            "retained_clips": len(split_clips), "retained_captions": len(pairs),
            "excluded_clips": dict(Counter(
                reason for clip_id, (reason, _) in excluded_clips.items() if clips[clip_id]["split"] == split
            )),
            "excluded_captions": dict(Counter(
                row["reason"] for row in excluded_captions if row["split"] == split
            )),
        }
        by_category = defaultdict(list)
        for clip in split_clips:
            by_category[clip["category"]].append(clip)
        for category in sorted(by_category):
            for clip in rng.sample(by_category[category], 1 if split == "val" else 2):
                caption = rng.choice(eligible_captions[clip["video_id"]])
                review.append({
                    **caption, "split": split, "category": category, "video_path": clip["video_path"],
                })
    write_csv(root / "pair_review_sample.csv", ("split", "category", "video_path", *caption_fields), review)
    write_json(root / "dataset_audit.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("output/a3/msrvtt"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--stage", choices=("media", "manifest", "all"), default="all")
    args = parser.parse_args()
    if args.stage in ("media", "all"):
        audit_media(args.root, args.workers)
    if args.stage in ("manifest", "all"):
        create_manifests(args.root)


if __name__ == "__main__":
    main()
