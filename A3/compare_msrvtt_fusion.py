"""Check the original manifests and summarize the matched M3 CLIP experiment."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

MANIFEST_HASHES = {
    "train_clips.csv": "82852f51956fc8c0cbc6cf6a5a5a2e237438f71debc4eacfe683fb868493084e",
    "train_captions.csv": "b5679147d42887589a671dbba8c36d47e28cd2712990fbca24480707871912dc",
    "val_clips.csv": "d0a2c9109f10d8d1a656346b73673052e63f1ed15c224ef734119348ef5a7a5f",
    "val_captions.csv": "b48ce64b8a164d14796ae85f9f1d5e1616538e3a3a6aa0e5da211a76f1f962db",
    "test_clips.csv": "2663f2d9b3d005e968917b590169c54b7f1101e295d70ce38a95ea8b61f9d5da",
    "test_captions.csv": "14e15879e058f38cfe9d6c81879b521955651396424fc44c61f8da5e2c1c8726",
}
CUTOFFS = (1, 5, 10)
HIT_OUTCOMES = {(False, False): "both_miss", (True, False): "mean_only",
                (False, True): "learned_only", (True, True): "both_hit"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_data(root):
    for name, expected in MANIFEST_HASHES.items():
        if digest(root / name) != expected:
            raise ValueError(f"Manifest differs from the original A3 split: {name}")
        if name.endswith("_clips.csv"):
            for row in read_csv(root / name):
                if not (root / row["video_path"]).is_file():
                    raise FileNotFoundError(root / row["video_path"])


def load_run(folder, clips, captions):
    evaluation = json.loads((folder / "test_evaluation.json").read_bytes())
    training = json.loads((folder / "result.json").read_bytes())
    rows = json.loads((folder / evaluation["examples_path"]).read_bytes())
    ranks = {row["sentence_id"]: row for row in rows}
    metrics = evaluation["metrics"]
    if (evaluation["split"] != "test" or evaluation["config"]["manifest_sha256"] != MANIFEST_HASHES
            or evaluation["checkpoint_sha256"] != training["sha256"]["best.pt"]
            or evaluation["checkpoint_sha256"] != digest(folder / "best.pt")
            or len(rows) != len(ranks) or ranks.keys() != captions.keys()
            or metrics["queries"] != len(captions) or metrics["gallery_size"] != len(clips)):
        raise ValueError(f"Checkpoint, manifests or rank coverage disagree for {folder.name}")
    for sid, row in ranks.items():
        caption = captions[sid]
        if (row["video_id"] != caption["video_id"] or row["caption"] != caption["caption"]
                or not isinstance(row["rank"], int) or not 1 <= row["rank"] <= len(clips)
                or len(row["top_five"]) != 5 or any(hit["video_id"] not in clips for hit in row["top_five"])):
            raise ValueError(f"Invalid test rank for caption {sid}")
    for k in CUTOFFS:
        hits = sum(row["rank"] <= k for row in rows)
        if hits != metrics["top_k_hits"][str(k)] or abs(100 * hits / len(rows) - metrics[f"recall@{k}"]) > 1e-8:
            raise ValueError(f"Recall@{k} does not match the saved ranks")
    if median(row["rank"] for row in rows) != metrics["median_rank"]:
        raise ValueError("Median rank does not match the saved ranks")
    return ranks, evaluation, {"checkpoint_sha256": evaluation["checkpoint_sha256"],
                               "selected_epoch": training["selected_epoch"],
                               "validation_at_selection": training["selected_validation"],
                               "test": metrics, "training_seconds": training["wall_seconds"],
                               "training_peak_vram": training["peak_vram"], "test_peak_vram": evaluation["peak_vram"]}


def summarize(runs):
    root = runs.parent
    clips = {row["video_id"]: row for row in read_csv(root / "test_clips.csv")}
    captions = {int(row["sen_id"]): row for row in read_csv(root / "test_captions.csv")}
    if (len(clips), len(captions)) != (2990, 55544):
        raise ValueError("Expected 2,990 test clips and 55,544 test captions")
    mean, mean_eval, mean_summary = load_run(runs / "M3-CLIP-mean/seed_42/full", clips, captions)
    learned, learned_eval, learned_summary = load_run(runs / "M3-CLIP-learned/seed_42/full", clips, captions)
    mean_config, learned_config = mean_eval["config"], learned_eval["config"]
    permitted = {"experiment", "clip_fusion", "clip_fusion_lr"}
    if (learned_config.get("clip_fusion") != "learned" or "clip_init" not in mean_config
            or any(mean_config.get(key) != learned_config.get(key)
                   for key in (mean_config.keys() | learned_config.keys()) - permitted)):
        raise ValueError("Test evaluations are not the matched CLIP fusion arms")

    joint = {k: dict.fromkeys(("both_hit", "mean_only", "learned_only", "both_miss"), 0) for k in CUTOFFS}
    movement = dict.fromkeys(("learned_better", "mean_better", "tie"), 0)
    csv_path = runs / "paired_ranks.csv"
    temporary = csv_path.with_suffix(".part")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("sentence_id", "target_clip", "category", "mean_rank", "learned_rank", "rank_gain",
                         "mean_top1", "learned_top1"))
        for sid, row in mean.items():
            other = learned[sid]
            mean_rank, learned_rank = row["rank"], other["rank"]
            gain = mean_rank - learned_rank
            movement["learned_better" if gain > 0 else "mean_better" if gain < 0 else "tie"] += 1
            for k, counts in joint.items():
                outcome = HIT_OUTCOMES[mean_rank <= k, learned_rank <= k]
                counts[outcome] += 1
            clip = row["video_id"]
            writer.writerow((sid, clip, clips[clip]["category"], mean_rank, learned_rank, gain,
                             row["top_five"][0]["video_id"], other["top_five"][0]["video_id"]))
    temporary.replace(csv_path)
    differences = {f"recall@{k}": learned_summary["test"][f"recall@{k}"] - mean_summary["test"][f"recall@{k}"]
                   for k in CUTOFFS}
    summary = {"mean": mean_summary, "learned": learned_summary, "learned_minus_mean_recall_pp": differences,
               "learned_minus_mean_median_rank": learned_summary["test"]["median_rank"] - mean_summary["test"]["median_rank"],
               "paired_hits": joint, "rank_movement": movement}
    target = runs / "ablation_summary.json"
    temporary = target.with_suffix(".part")
    temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(target)
    print(f"Test Recall@1 (learned minus mean): {differences['recall@1']:+.3f} pp")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify-data", "summarize"))
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.action == "verify-data":
        verify_data(args.folder)
    else:
        summarize(args.folder)


if __name__ == "__main__":
    main()
