"""Create inspectable retrieval examples from saved full-gallery ranks."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from .extract_msrvtt_features import read_csv
from .msrvtt_e2e_data import decode_frames, sample_frames
from .train_msrvtt_baselines import DATA, save_json

MOTION = re.compile(r"\b(jumps?|jumping|falls?|falling|throws?|throwing|catches|catching|spins?|spinning|dives?|diving)\b", re.IGNORECASE)
AUDIO = re.compile(r"\b(sings?|singing|speaks? (in )?(spanish|english|french)|saying|voiceover|lyrics|background music|narrat\w+)\b", re.IGNORECASE)
COMMON = {
    "a", "an", "the", "this", "that", "many", "some", "on", "it", "in", "of", "to",
    "and", "is", "are", "who", "for", "by", "his", "her", "as", "with", "two", "man",
    "woman", "men", "people", "video", "person",
}


def words(text):
    return set(re.findall(r"[a-z]{3,}", text.lower())) - COMMON


def overlap(query, other):
    tokens = words(other)
    return len(query & tokens) / max(len(query | tokens), 1)


def closest_caption(row, captions):
    predicted = row["top_five"][0]["video_id"]
    query = words(row["caption"])
    candidates = captions[predicted]
    most_similar = max(candidates, key=lambda item: overlap(query, item["caption"]))
    return most_similar, overlap(query, most_similar["caption"])


def select_examples(rows, captions, reference=None):
    ordered = sorted(rows, key=lambda row: row["sentence_id"])
    selected, used = [], set()

    def add(label, candidates, count=2):
        added = 0
        for row in candidates:
            sid = row["sentence_id"]
            if sid in used:
                continue
            used.add(sid)
            matched_caption, similarity = closest_caption(row, captions)
            entry = {**row, "case": label, "retrieved_caption": matched_caption["caption"],
                     "retrieved_caption_id": int(matched_caption["sen_id"]), "caption_word_overlap": similarity}
            if reference:
                entry["comparison_rank"] = reference[sid]["rank"]
                entry["comparison_top_1"] = reference[sid]["top_five"][0]["video_id"]
                entry["comparison_frame_weights"] = reference[sid].get("target_frame_weights")
            selected.append(entry)
            added += 1
            if added == count:
                break

    if reference:
        gain = lambda row: reference[row["sentence_id"]]["rank"] - row["rank"]
        add("Top-1 gain over the comparison model", sorted(
            (row for row in ordered if row["rank"] == 1 and gain(row) > 0), key=gain, reverse=True))
        add("Top-1 loss against the comparison model", sorted(
            (row for row in ordered if reference[row["sentence_id"]]["rank"] == 1 and gain(row) < 0), key=gain))
    add("Correct top-1 retrieval", (row for row in ordered if row["rank"] == 1))
    errors = [row for row in ordered if row["rank"] > 1]
    add("Motion-dependent wording", (row for row in errors if MOTION.search(row["caption"])))
    add("Potentially sound-dependent wording", (row for row in errors if AUDIO.search(row["caption"])))
    add("Incorrect clip with similar annotated wording", sorted(
        errors, key=lambda row: closest_caption(row, captions)[1], reverse=True))
    add("Other incorrect retrieval", errors)
    return selected


def render_examples(rows, clips, root, frames, output):
    from PIL import Image, ImageDraw

    for index, row in enumerate(rows, 1):
        target = row["video_id"]
        retrieved = row["top_five"][0]["video_id"]
        sources = [("Annotated", target), ("Retrieved", retrieved)]
        if row.get("comparison_top_1") not in (None, target, retrieved):
            sources.append(("Comparison", row["comparison_top_1"]))
        canvas = Image.new("RGB", (frames * 128, len(sources) * 118 + 26), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text((4, 6), f"{row['case']} | sentence {row['sentence_id']} | rank {row['rank']}", fill="black")
        for line, (label, clip_id) in enumerate(sources):
            info = clips[clip_id]
            count = int(info["frames"])
            indices = sample_frames(count, frames)
            pictures = decode_frames(root / info["video_path"], indices, count)
            y = 26 + line * 118
            draw.text((4, y), f"{label} {clip_id}", fill="black")
            weights = row.get("target_frame_weights") if label == "Annotated" else None
            for column, (frame, pixels) in enumerate(zip(indices, pictures)):
                x = column * 128
                canvas.paste(Image.fromarray(pixels).resize((126, 94)), (x, y + 15))
                annotation = f"{frame / 3:.1f}s"
                if weights:
                    annotation += f" | weight {weights[column]:.2f}"
                draw.text((x + 3, y + 105), annotation, fill="black")
        name = f"example_{index:02}.png"
        canvas.save(output / name)
        row["contact_sheet"] = name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("--comparison", type=Path)
    parser.add_argument("--root", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    def from_evaluation(path):
        evaluation = json.loads(path.read_text(encoding="utf-8"))
        examples = json.loads(path.with_name(evaluation["examples_path"]).read_text(encoding="utf-8"))
        return evaluation, examples

    evaluation, rows = from_evaluation(args.evaluation)
    reference = None
    if args.comparison:
        comparison, comparison_rows = from_evaluation(args.comparison)
        if evaluation["split"] != comparison["split"] or evaluation["config"]["manifest_sha256"] != comparison["config"]["manifest_sha256"]:
            raise ValueError("Example comparisons require the same dataset and split")
        reference = {row["sentence_id"]: row for row in comparison_rows}
        if set(reference) != {row["sentence_id"] for row in rows} or any(
                row["video_id"] != reference[row["sentence_id"]]["video_id"] for row in rows):
            raise ValueError("Example comparisons require the same query alignment")
    if not rows or evaluation["config"]["model"] not in {"multimodal", "attention"}:
        raise ValueError("Use a multimodal evaluation run with --examples")
    split = evaluation["split"]
    captions = defaultdict(list)
    for row in read_csv(args.root / f"{split}_captions.csv"):
        captions[row["video_id"]].append(row)
    clips = {row["video_id"]: row for row in read_csv(args.root / f"{split}_clips.csv")}
    examples = select_examples(rows, captions, reference)
    args.output.mkdir(parents=True)
    render_examples(examples, clips, args.root, evaluation["config"]["frames"], args.output)
    save_json(args.output / "examples.json", {"split": split, "checkpoint_sha256": evaluation["checkpoint_sha256"],
                                             "comparison": str(args.comparison) if args.comparison else None,
                                             "examples": examples})
    lines = [f"# {split.title()} retrieval examples", "",
             "Motion and sound categories are selected from caption wording. Inspect the RGB contact sheets for each clip.", ""]
    for entry in examples:
        lines += [f"## {entry['case']}", "", f"**Query {entry['sentence_id']}**. {entry['caption']}", "",
                  (f"The annotated clip is `{entry['video_id']}` at rank {entry['rank']}. "
                   f"The first result is `{entry['top_five'][0]['video_id']}`. Its closest retained caption reads "
                   f"“{entry['retrieved_caption']}”."), ""]
        if reference:
            lines += [f"The matched comparison ranked the annotated clip {entry['comparison_rank']}.", ""]
        lines += [f"[RGB frames]({entry['contact_sheet']})", ""]
    (args.output / "examples.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {len(examples)} retrieval examples under {args.output}", flush=True)


if __name__ == "__main__":
    main()
