"""Generate report charts and table rows from the archived A3 evidence."""

import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPORT = Path(__file__).resolve().parent
DATA = REPORT.parents[1] / "output/a3/msrvtt"
EVIDENCE = DATA / "m3_analysis/b16_evidence"
FIGURES = REPORT / "figures"
COLORS = ("#155677", "#5794a4", "#9b3d2a")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def save_chart(figure, name):
    figure.savefig(FIGURES / name)
    plt.close(figure)


def caption_lengths():
    figure, ax = plt.subplots(figsize=(8.5, 2.9), layout="constrained")
    for split, label, color in zip(("train", "val", "test"),
                                   ("Train", "Validation", "Test"), COLORS):
        rows = read_csv(DATA / f"{split}_captions.csv")
        lengths = np.array([len(row["caption"].split()) for row in rows])
        assert lengths.min() >= 2
        print(split, "one to five:", int((lengths <= 5).sum()),
              "twenty or more:", int((lengths >= 20).sum()))
        counts = np.bincount(np.minimum(lengths, 25), minlength=26)
        ax.step(np.arange(1, 26), 100 * counts[1:] / len(rows), where="mid",
                label=label, color=color, linewidth=1.65)
    ax.set(xlabel="Words per caption (25 includes all longer captions)",
           ylabel="Captions (%)", xticks=[1, 5, 10, 15, 20, 25])
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    save_chart(figure, "caption_lengths.pdf")


def rank_distributions(rows):
    figure, ax = plt.subplots(figsize=(8.5, 3.1), layout="constrained")
    cutoffs = (1, 2, 3, 5, 10, 20, 50, 100, 500, 2990)
    mean = np.array([int(row["mean_rank"]) for row in rows])
    learned = np.array([int(row["learned_rank"]) for row in rows])
    assert len(rows) == 55544 and len({row["sentence_id"] for row in rows}) == len(rows)
    for ranks, label, color, style in ((mean, "Mean", COLORS[0], "-"),
                                       (learned, "Learned", COLORS[2], "--")):
        counts = np.bincount(ranks, minlength=2991)
        x = np.arange(1, 2991)
        ax.plot(x, 100 * np.cumsum(counts)[1:] / len(ranks), style,
                linewidth=1.6, color=color, label=label)
        print(label, "cumulative counts:", [int((ranks <= cap).sum()) for cap in cutoffs])
    ax.set(xscale="log", xlabel="Target rank cutoff (log scale)", ylabel="Queries within cutoff (%)",
           xticks=[1, 5, 10, 50, 100, 500, 2990], ylim=(24, 101))
    ax.set_xticklabels(["1", "5", "10", "50", "100", "500", "2,990"])
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="y", alpha=0.25)
    save_chart(figure, "rank_cdf.pdf")


def write_rows(path, rows):
    path.write_text("".join(" & ".join(str(value) for value in row) + r" \\" + "\n"
                            for row in rows), encoding="utf-8")


def category_counts(rows):
    split_counts = []
    for split in ("train", "val", "test"):
        split_counts.append(Counter(int(row["category"])
                                    for row in read_csv(DATA / f"{split}_clips.csv")))
    by_category = {category: [0, 0, 0] for category in range(20)}
    for row in rows:
        values = by_category[int(row["category"])]
        mean_hit = int(row["mean_rank"]) == 1
        learned_hit = int(row["learned_rank"]) == 1
        values[0] += 1
        values[1] += mean_hit and not learned_hit
        values[2] += learned_hit and not mean_hit
    inventory, paired = [], []
    for category, (total, mean_only, learned_only) in by_category.items():
        inventory.append([category, *(f"{split[category]:,}" for split in split_counts),
                          f"{total:,}"])
        paired.append([category, f"{total:,}", mean_only, learned_only,
                       f"{100 * (learned_only - mean_only) / total:+.3f}"])
    write_rows(FIGURES / "split_category_rows.tex", inventory)
    write_rows(FIGURES / "paired_category_rows.tex", paired)
    signed = sorted(((100 * (learned - mean) / total, category)
                     for category, (total, mean, learned) in by_category.items()))
    figure, ax = plt.subplots(figsize=(8.5, 3.0), layout="constrained")
    values = [delta for delta, _ in signed]
    ax.bar(range(len(signed)), values,
           color=[COLORS[0] if delta > 0 else COLORS[2] for delta in values])
    ax.axhline(0, color="#222222", linewidth=0.8)
    ax.set(xlabel="Category ID, ordered by observed change", ylabel="Learned minus mean R@1 (pp)",
           xticks=range(len(signed)))
    ax.set_xticklabels([str(category) for _, category in signed])
    save_chart(figure, "category_effects.pdf")


def epoch_rows():
    histories = [
        json.loads((EVIDENCE / f"CLIP-B16-{arm}/seed_42/full/epochs.json").read_text())
        for arm in ("mean", "learned")
    ]
    table = []
    for mean, learned in zip(*histories, strict=True):
        assert mean["epoch"] == learned["epoch"]
        values = [mean["epoch"]]
        for record in (mean, learned):
            values.extend((f"{record['train_loss']:.4f}",
                           f"{record['validation']['loss']:.4f}",
                           f"{record['validation']['recall@1']:.3f}"))
        table.append(values)
    write_rows(FIGURES / "epoch_rows.tex", table)


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    paired_rows = read_csv(EVIDENCE / "paired_ranks.csv")
    caption_lengths()
    rank_distributions(paired_rows)
    category_counts(paired_rows)
    epoch_rows()
