"""Run and audit the seed-42 MSR-VTT retraining campaign in priority order."""

import argparse
import ctypes
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .extract_msrvtt_features import sha256
from .train_msrvtt_baselines import DATA, save_json

OUTPUT = DATA / "retrain_seed42_30ep"
REPO = DATA.parents[2]
LOG = REPO / "experiment_log.md"
B6 = DATA / "e2e/B6/seed_42/full/config.json"
BASELINES = (
    ("M2-VIDEO", "video-only", "learned", 497, 2990),
    ("M2-TEXT", "text-only", "learned", 8713, 52554),
    ("M2-MULTIMODAL", "multimodal", "learned", 9210, 55544),
)
ATTENTION = (
    ("B8", "attention", "learned", 9210, 55544),
    ("B9", "attention", "uniform", 9210, 55544),
)
TRAIN_ARGS = (
    "--seed", "42", "--epochs", "30", "--patience", "5", "--min-epochs", "10", "--mode", "full",
    "--frames", "8", "--image-size", "224", "--captions", "4", "--batch-size", "32", "--workers", "3",
    "--video-encoder", "resnet18", "--text-encoder", "minilm", "--projection", "mlp",
    "--embedding-dim", "256", "--hidden-dim", "1024", "--cnn-frame-chunk", "64",
    "--device", "cuda", "--amp", "--no-amp-cnn", "--checkpointing", "--deterministic",
    "--cnn-lr", "1e-5", "--text-lr", "1e-5", "--projection-lr", "1e-3", "--weight-decay", "1e-4",
    "--warmup-fraction", "0.05", "--schedule", "cosine", "--save-every", "32", "--save-epoch-checkpoints",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def relative(path):
    return path.relative_to(REPO).as_posix()


def run_directory(name):
    return OUTPUT / name / "seed_42/full"


def log_once(message):
    if message not in LOG.read_text(encoding="utf-8"):
        with LOG.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write("\n" + message + "\n")


def recalls(metrics):
    return " / ".join(f"{metrics[f'recall@{k}']:.3f}%" for k in (1, 5, 10))


def mib(peak):
    return "/".join(f"{peak[key] / 2**20:.1f}" for key in ("allocated_bytes", "reserved_bytes"))


def log_epochs(name, count):
    path = run_directory(name) / "epochs.json"
    if not path.exists():
        return count
    try:
        records = read_json(path)[count:]
    except PermissionError:
        # Windows may briefly lock the file during atomic replacement.
        return count
    for record in records:
        val = record["validation"]
        gpu = record["gpu_utilization"]
        rates = ", ".join(
            f"{role} {start:.3e} to {record['last_update_learning_rates'][role]:.3e}"
            for role, start in record["first_update_learning_rates"].items()
        )
        coverage = record["caption_coverage"]
        caption_note = (f", captions {coverage['unique_captions']:,}/{coverage['retained_train_captions']:,}"
                        if coverage["caption_exposures"] else "")
        log_once(
            f"- {name} seed 42 epoch {record['epoch']:02d} · train loss {record['train_loss']:.5f}, "
            f"val R@1/5/10 {recalls(val)}, median rank {val['median_rank']:g}, "
            f"train {record['train_wall_seconds']:.1f} s, validation {val['wall_seconds']:.1f} s, "
            f"GPU utilization mean/max {gpu['mean_percent']:.1f}%/{gpu['max_percent']}% "
            f"({gpu['samples']} samples), peak allocated/reserved VRAM {mib(record['peak_vram'])} MiB, "
            f"LR {rates}, cumulative AdamW updates {record['cumulative_optimizer_updates']}{caption_note}. "
            f"[Epoch data]({relative(path)})"
        )
    return count + len(records)


def run_step(name, step, args):
    console = OUTPUT / f"{name}_{step}.log"
    save_json(OUTPUT / "status.json", {"status": "running", "experiment": name, "stage": step})
    print(f"{name} {step}", flush=True)
    with console.open("ab", buffering=0) as stream:
        command = [sys.executable, "-u", "-m", "A3.train_msrvtt_e2e", *args]
        stream.write(("\n" + subprocess.list2cmdline(command) + "\n").encode())
        process = subprocess.Popen(command, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT)
        count = 0
        try:
            while process.poll() is None:
                if step == "train":
                    count = log_epochs(name, count)
                time.sleep(3)
            if step == "train":
                log_epochs(name, count)
            if process.returncode:
                raise RuntimeError(f"{name} {step} exited with code {process.returncode}; see {relative(console)}")
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()


def train_and_select(spec, reference):
    name, task, attention, val_queries, _ = spec
    directory = run_directory(name)
    result_path = directory / "result.json"
    if not result_path.exists():
        args = ["train", "--root", str(DATA), "--output-root", str(OUTPUT), "--experiment", name,
                "--model", task, "--attention", attention, *TRAIN_ARGS]
        if task == "text-only":
            args.append("--canonical-counts-toward-limit")
        if (directory / "config.json").exists():
            args.append("--resume")
        run_step(name, "train", args)
    log_epochs(name, 0)
    config = read_json(directory / "config.json")
    changed_options = {"output_root", "experiment", "model", "attention", "epochs", "patience",
                       "token_cache", "pretraining", "source_sha256"}
    assert all(value == config[key] for key, value in reference.items() if key not in changed_options), name
    assert (config["epochs"], config["min_epochs"], config["patience"]) == (30, 10, 5), name
    result = read_json(result_path)
    records = read_json(directory / "epochs.json")
    assert 10 <= len(records) == result["epochs_completed"] <= 30, name
    selected = max(records, key=lambda row: row["validation"]["top_k_hits"]["1"])
    assert selected["epoch"] == result["selected_epoch"], name
    assert len(records) == 30 or len(records) - selected["epoch"] >= 5, name
    assert all(row["validation"]["queries"] == val_queries and row["validation"]["gallery_size"] == 497
               for row in records), name
    assert all(row["batches"] == 204 and row["gpu_utilization"]["samples"] and row["peak_vram"] for row in records), name
    coverage = result["caption_coverage"]
    assert coverage["unique_videos"] == coverage["retained_train_videos"] == 6512, name
    if task != "video-only":
        assert coverage["unique_captions"] == coverage["retained_train_captions"] == 120583, name
    assert result["training_batches"] == result["optimizer_updates"] + result["amp_skipped_updates"], name
    assert result["parameter_counts_at_end"]["total"] == result["parameter_counts_at_end"]["trainable"], name
    for probe in result["encoder_update_checks"]["full"].values():
        assert probe["gradient_finite"] and probe["gradient_norm"] > 0 and probe["max_abs_weight_change"] > 0, name
    for group in result["optimizer_parameter_checks"].values():
        assert group["optimizer_tensors"] == group["tensors_with_gradients"] == group["tensors_with_adamw_step"], name
    for index in range(1, len(records) + 1):
        assert (directory / "checkpoints" / f"epoch_{index:02d}.pt").stat().st_size > 0, name
    best = directory / "best.pt"
    assert best.samefile(directory / "checkpoints" / f"epoch_{selected['epoch']:02d}.pt"), name
    assert (directory / "last.pt").samefile(directory / "checkpoints" / f"epoch_{len(records):02d}.pt"), name
    assert sha256(best) == result["sha256"]["best.pt"], name
    details = "caption coverage does not apply" if task == "video-only" else "120,583/120,583 captions covered"
    log_once(
        f"- {name} seed 42 selected epoch {selected['epoch']} of {len(records)} by validation Recall@1. "
        f"Validation R@1/5/10 {recalls(selected['validation'])}, median rank {selected['validation']['median_rank']:g}. "
        f"Verified all 6,512 training videos, {details}, finite nonzero encoder probe gradients and weight changes, "
        f"and first-step AdamW state for every trainable tensor. {result['optimizer_updates']:,} optimizer updates, "
        f"{result['amp_skipped_updates']} AMP skips, {result['wall_seconds'] / 60:.1f} minutes total. "
        f"[Training result]({relative(result_path)})"
    )
    return {"epoch": selected["epoch"], "validation": selected["validation"], "checkpoint": str(best),
            "checkpoint_sha256": result["sha256"]["best.pt"]}


def evaluate_selected(spec, selected):
    name, _, _, validation_queries, test_queries = spec
    directory = run_directory(name)
    for split, queries, gallery in (("val", validation_queries, 497), ("test", test_queries, 2990)):
        path = directory / f"{split}_evaluation.json"
        if not path.exists():
            run_step(name, split, ["evaluate", "--checkpoint", selected["checkpoint"], "--split", split])
        result = read_json(path)
        metrics = result["metrics"]
        assert result["checkpoint_sha256"] == selected["checkpoint_sha256"], name
        assert (metrics["queries"], metrics["gallery_size"]) == (queries, gallery), name
        if split == "val":
            for key in ("top_k_hits", "median_rank"):
                assert metrics[key] == selected["validation"][key], (name, key)
        else:
            log_once(
                f"- {name} seed 42 held-out epoch {selected['epoch']} · {queries:,} queries, {gallery:,} gallery items, "
                f"R@1/5/10 {recalls(metrics)}, median rank {metrics['median_rank']:g}, "
                f"inference {metrics['wall_seconds']:.1f} s, peak allocated/reserved VRAM {mib(result['peak_vram'])} MiB. "
                f"[Held-out result]({relative(path)})"
            )
    return result


def campaign(m2_only):
    reference = read_json(B6)
    for source in Path(reference["token_cache"]).glob("tokens-*.npz"):
        target = OUTPUT / "inputs" / source.name
        if not target.exists():
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(source, target)
    info = {
        "seed": 42,
        "previous_run": str(B6),
        "ai_usage_sha256": sha256(REPO / "AI_USAGE.md"),
        "required_order": [spec[0] for spec in (*BASELINES, *ATTENTION)],
    }
    manifest = OUTPUT / "campaign.json"
    if manifest.exists():
        assert read_json(manifest) == info
    else:
        save_json(manifest, info)
    date = datetime.now(timezone(timedelta(hours=7))).date()
    log_once(
        f"## {date} — Seed-42 MSR-VTT retraining\n\n"
        "Started fresh pretrained full fine-tuning using B6's ResNet-18 and MiniLM-L6-v2, eight sampled frames, "
        "physical batch 32, 256-dimensional MLP projections, FP32 CNN, FP16 autocast elsewhere, and activation "
        "checkpointing. AdamW uses encoder/projection peak LRs of 1e-5/1e-3, weight decay 1e-4, 5% warm-up "
        "and cosine decay over the new 30-epoch budget. Validation Recall@1 selects the earliest tied checkpoint. "
        "Patience is five epochs with a minimum of ten. Each epoch has a resumable snapshot. Video-only uses "
        "first-to-last segment pairs. Text-only uses the canonical caption and three rotating query captions. "
        "Multimodal uses four rotating captions. The unimodal objectives use their own segment or caption pairs. "
        "GPU utilization covers the whole GPU and is sampled every two seconds during training and validation. "
        f"[Run manifest]({relative(manifest)})"
    )
    baselines = {spec[0]: train_and_select(spec, reference) for spec in BASELINES}
    save_json(OUTPUT / "m2_selection.json", baselines)
    results = {spec[0]: evaluate_selected(spec, baselines[spec[0]]) for spec in BASELINES}
    if m2_only:
        assert sha256(REPO / "AI_USAGE.md") == info["ai_usage_sha256"]
        save_json(OUTPUT / "m2_results.json", results)
        save_json(OUTPUT / "status.json", {"status": "complete", "scope": "M2"})
        log_once("- Verified the selected seed-42 video-only, text-only and ResNet-18 + MiniLM "
                 "checkpoints and their full held-out evaluations. "
                 f"[M2 results]({relative(OUTPUT / 'm2_results.json')})")
        return
    attention = {spec[0]: train_and_select(spec, reference) for spec in ATTENTION}
    save_json(OUTPUT / "attention_selection.json", attention)
    results.update({spec[0]: evaluate_selected(spec, attention[spec[0]]) for spec in ATTENTION})
    assert sha256(REPO / "AI_USAGE.md") == info["ai_usage_sha256"]
    save_json(OUTPUT / "results.json", results)
    save_json(OUTPUT / "status.json", {"status": "complete"})
    log_once(f"Completed all five seed-42 runs and verified the selected checkpoints on validation and their "
             f"full held-out galleries. The initial and final AI_USAGE.md hashes match. "
             f"[Campaign results]({relative(OUTPUT / 'results.json')})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m2-only", action="store_true")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        import msvcrt

        with (OUTPUT / "worker.lock").open("ab") as lock:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            # Keep this workstation awake while the GPU job is active.
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
            try:
                monitored_campaign(args.m2_only)
            finally:
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
    else:
        monitored_campaign(args.m2_only)


def monitored_campaign(m2_only):
    try:
        campaign(m2_only)
    except Exception as error:
        previous = OUTPUT / "status.json"
        status = read_json(previous) if previous.exists() else {}
        save_json(previous, {**status, "status": "failed", "error": str(error)})
        log_once(f"- Seed-42 campaign stopped before completion. {error!s}")
        raise


if __name__ == "__main__":
    main()
