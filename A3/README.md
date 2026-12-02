# Assignment 3 · MSR-VTT video–text retrieval

[Assignment page](https://quocthescaredycat.github.io/DL-ASS/assignment3.html) ·
[Final report](G09_A3_Report.pdf) · [Milestone 2 results](../assignment3.html#m2) ·
[Experiment log](../experiment_log.md)

## M2 submission

The draft reports three seed-42 models on the official test split. Each gallery has 2,990 candidates. Recall@1/5/10 and median rank are computed over the queries in that row.

| Model | Query → target | Test queries |
| --- | --- | ---: |
| Video-only ResNet-18 | First four sampled frames → last four frames of the same clip | 2,990 |
| Text-only MiniLM | Alternate caption → lowest-ID caption for the same clip | 52,554 |
| Simple fusion with CLIP ViT-B/32 | Caption → video represented by the mean of eight normalized frame embeddings | 55,544 |

The ResNet-18 + MiniLM reference and zero-shot CLIP use the same caption-to-video task as fine-tuned CLIP. The page gives the measured results and explains which comparisons share the same queries.

## Run the ViT-B/32 fusion comparisons on Linux

From the repository root, run:

```bash
bash A3/run_a6000.sh
```

The runner selects physical GPU 1 by UUID and checks native CUDA BF16. The Linux VM needs an NVIDIA driver compatible with PyTorch's CUDA 12.6 wheel, Bash, Git, curl, `flock`, internet access, and about 65 GiB free in the checkout filesystem. It reuses previously downloaded assets. A fresh checkout downloads about 7.5 GB of pinned dataset and model assets in addition to the Python/CUDA dependencies. All generated files stay under `output/a3/`.

The runner recreates the M2 mean-pooled CLIP initialization from pinned OpenAI weights, then fine-tunes two branches for three matched epochs from the validation-selected checkpoint. Both use eight frames and seed 42. The learned branch adds a caption-conditioned frame score to the original mean-pooled score. Its initial score matches the control. The two branches select checkpoints on validation Recall@1 before the runner evaluates the full test gallery. If you have copied the original M2 `best.pt` to the VM, set `A3_INIT_CHECKPOINT=/absolute/path/to/best.pt` before the command to use it and skip reconstruction. The checkpoint must match the split and pretrained input hashes.

The A6000 profile uses the same ViT-B/32 backbone, input frames and pinned weights. It probes physical batch sizes from 8 to 256 in BF16 with and without activation checkpointing. It prefers a larger batch among configurations within 85% of the fastest measured model throughput while reserving GPU memory headroom. Mean and learned pooling use the same measured batch, so their in-batch contrastive negatives are comparable. The saved test evaluation still uses FP32. Compare results against the older batch-24 run as a different training recipe.

Rerun the same command with the same settings to resume after interruption. Check `output/a3/msrvtt/m3_clip_a6000_tuned/runner.log` for progress and `gpu_probe.json` for the selected batch, checkpointing, throughput and peak reserved VRAM. After completion, `ablation_summary.json` reports recall, median rank, paired outcomes and timing. `paired_ranks.csv` gives the rank and top retrieval per caption for both methods. The previous runner's results are in `m3_clip_a6000/`. Let any active job using the earlier code finish or stop it before updating the checkout.

## Reproduce M2

Run the commands from the repository root. The recorded environment used Python 3.12.10, PyTorch 2.9.1+cu128, Torchvision 0.24.1+cu128, Transformers 4.57.6, PyAV 19.0.2, NumPy 2.5.5, safetensors and Pillow. Point `TORCH_HOME` and `HF_HOME` at your model caches if needed.

Data, pretrained weights and run artifacts live under the Git-ignored `output/` tree on the experiment machine. For a fresh dataset, place `MSRVTT_Videos.zip`, `train_val_videodatainfo.json` and `test_videodatainfo.json.zip` in `output/a3/msrvtt`. The audit command verifies the sources and builds the retained manifests. The download locations and filtering decisions are in the [dataset preparation log](../experiment_log.md#2026-11-24--msr-vtt-dataset-preparation).

```powershell
python -B -m A3.audit_msrvtt --stage all
python -B -m unittest A3.test_msrvtt_e2e
```

To evaluate the three existing submission checkpoints, use a fresh directory for the repeat reports. Each evaluation checks the six manifest hashes against its checkpoint.

```powershell
$data = 'output/a3/msrvtt'
$reports = "$data/m2_repeat_eval"
$baseline = "$data/retrain_seed42_30ep"
$clip = "$data/clip_full_seed42/CLIP-B32-FULL/seed_42/full"
python -B -m A3.train_msrvtt_e2e evaluate --checkpoint "$baseline/M2-VIDEO/seed_42/full/best.pt" --split test --output "$reports/video.json"
python -B -m A3.train_msrvtt_e2e evaluate --checkpoint "$baseline/M2-TEXT/seed_42/full/best.pt" --split test --output "$reports/text.json"
python -B -m A3.train_msrvtt_e2e evaluate --checkpoint "$clip/best.pt" --split test --output "$reports/clip.json"
```

For independent training runs, choose a fresh output root. The two unimodal models share the saved 30-epoch schedule. Text-only training counts the canonical caption toward its four-caption limit. For CLIP, point `$weights` to the local `openai/clip-vit-base-patch32` snapshot at revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`, including `pytorch_model.bin`, tokenizer files and preprocessing configuration.

```powershell
$data = 'output/a3/msrvtt'
$repeat = "$data/m2_repeat_train"
$weights = "$data/clip_validation_probe/weights"
$baselineArgs = @('--output-root', $repeat, '--device', 'cuda', '--seed', '42',
    '--epochs', '30', '--min-epochs', '10', '--patience', '5', '--batch-size', '32',
    '--workers', '3', '--checkpointing', '--cnn-frame-chunk', '64', '--save-every', '32',
    '--save-epoch-checkpoints')
python -B -m A3.train_msrvtt_e2e train --experiment M2-VIDEO @baselineArgs
python -B -m A3.train_msrvtt_e2e train --experiment M2-TEXT --canonical-counts-toward-limit @baselineArgs
python -B -m A3.train_msrvtt_e2e train --experiment CLIP-B32-FULL --output-root $repeat --clip-weights $weights --device cuda
```

Each run saves `best.pt` and `last.pt` under `<output-root>/<experiment>/seed_42/full/`. Validation Recall@1 selects the best checkpoint, with ties going to the earliest epoch. CLIP includes its zero-shot checkpoint at epoch 0. To resume an interrupted run, use its original code, arguments and `--resume`.

## ViT-B/16 on GPU 1

Use the source revision recorded in the report in a separate checkout.

```bash
git clone https://github.com/quocthescaredycat/DL-ASS.git DL-ASS-B16
cd DL-ASS-B16
git checkout --detach a6c7760ccfadf9fd69aa7fffbf8de17a436cf20d
bash A3/run_a6000_b16.sh
```

The default physical GPU index is 1. On the same GPU, run after the existing B/32 job has freed its VRAM. The runner verifies the six existing MSR-VTT manifests and uses the pinned native OpenAI ViT-B/16 snapshot. It profiles physical batches of 32, 64 and 128 with 8 and 16 frames, does 50 optimizer steps per viable pilot after a two-step screen, and benchmarks the cached RGB loader. It prefers a viable 16-frame recipe and enables activation checkpointing if the 16-frame candidates require it. It maintains full video coverage through the final training batch.

The runner evaluates eight-frame zero-shot B/16 for the backbone comparison and a second zero-shot configuration if training uses 16 frames. Mean and residual fusion both start from native pretrained B/16 weights and use the same profiled recipe. Both have a 15-epoch cap, five-epoch minimum and four-epoch validation patience. Actual stopping epochs can differ. All tests use the full 55,544-caption, 2,990-clip gallery. Cross-generation fine-tuned comparisons measure the combined system changes.

Allow about 60 GB free for the sources, runtime, RGB caches and checkpoints in a fresh checkout. Rerun `bash A3/run_a6000_b16.sh` from that checkout with the original settings to resume. Optional overrides include `A3_B16_WORKERS=8`, `A3_B16_PROFILE_STEPS=100` and `A3_B16_SEED=43`. Worker count remains subject to available CPU and shared memory. Results are saved under `output/a3/msrvtt/m3_clip_a6000_b16/seed_42/` by default. Read `hardware_profile.json`, `ablation_summary.json`, `paired_ranks.csv` and each arm's checkpoint and epoch logs.

## Earlier experiments and attention ablations

The frozen-feature experiments, B-series controls and attention analysis are recorded in the [experiment log](../experiment_log.md). B0 uses `extract_msrvtt_features.py` and `train_msrvtt_baselines.py`. The B1–B9 runs use `train_msrvtt_e2e.py`. To reproduce the paired B8/B9 qualitative analysis, evaluate both checkpoints with `--split val --examples` and pass their evaluation JSONs to `python -m A3.analyze_msrvtt_e2e` using its `--comparison` option.

| Preset | Seed-42 comparison |
| --- | --- |
| B0 | Original frozen experiments in `baseline_full`. |
| B1 | Frozen linear heads with deterministic rotation of one caption per clip. |
| B2 | B1 with four captions per clip and ID-aligned multi-positive targets. |
| B3 | B2 with nonlinear MLP heads. |
| B4 | B3 with a longer training horizon and the same constant LR. |
| FROZEN-MATCH | Frozen encoders on raw inputs with the B6 architecture and schedule. Match B6 runtime flags for a controlled comparison. |
| B5 / B6 | Partial / full fine-tuning using raw video and caption tokens. Match batch size, head, schedule, preprocessing and precision. |
| B7 | B6 with sixteen frames. Match the smaller feasible batch size in an eight-frame control if memory requires it. |
| B8 / B9 | Learned caption-conditioned attention / uniform weighting. Use the same frames, precision and training budget. |

Use `--captions 1` for one rotating caption per clip or `--captions 0` for all
captions in each epoch. `--progressive 1 2` freezes the encoders in epoch one,
fine-tunes selected blocks in the next two epochs and fully unfreezes afterward.
`--checkpointing` recomputes activations during backpropagation and fixes CNN
BatchNorm running statistics for that run. `--cnn-frame-chunk` bounds the frames
passed to the CNN at once while keeping the full physical batch in the loss.
With AMP enabled, the default uses FP32 CNN arithmetic and FP16 autocast in the
Transformer and heads. The full-FP16 CNN path produced nonfinite outputs on this
GTX 1660 SUPER. `--frame-cache` stores sampled RGB frames as uint8 arrays.
`--cached-features` is available in frozen mode. Accumulation combines optimizer
gradients across physical batches. Negatives are drawn within each physical batch.

## Archived PairDX proposal

The earlier PairDX proposal explored six-class medical image–caption classification. Its PDF is archived here. To rebuild it on Windows with Arial installed, use the linked source revision and run the following commands from its repository root. [Proposal source](https://github.com/quocthescaredycat/DL-ASS/blob/5c3761dd5e4c4e1abd7e3c2d12770e89296c0446/A3/proposal.md) · [Proposal PDF](G09_A3_M1_Proposal.pdf)

```powershell
python -m pip install reportlab
python A3/build_proposal.py
```
