# Experiment log

## 2026-11-24 · MSR-VTT dataset preparation

The dataset audit is in `output/a3/msrvtt/dataset_audit.json`. The audit used the [video mirror](https://huggingface.co/datasets/friedrichor/MSR-VTT/tree/c1af215a96934854f42683c19c51391aaee6f962) and the [split annotation mirror](https://huggingface.co/datasets/AlexZigma/msr-vtt/tree/07e51da7557bc01590bb841e6ea3fb5526efabdf/data). All 10,000 clips decoded. The audit dropped training clip `video3161` as a duplicate source interval of `video2851` and removed 14,643 duplicate captions within clips and the 20 captions attached to the excluded clip. The final train, validation and test splits contain 6,512, 497 and 2,990 clips.

## 2026-11-25 · Local training artifact cleanup

Removed 46 files, including 31 intermediate epoch checkpoints from four earlier runs. Removed six folders containing scratch smoke-test outputs or failed launch attempts. Free space on C: increased by 9,614,565,376 bytes (8.95 GiB). The inventory counted NTFS hard links shared by the original and extended seed-42 runs only where all links were removed.

Paths below are relative to `output/a3/msrvtt/`. Each run in the table retains its selected and final epoch snapshots, `best.pt`, `last.pt`, configuration, epoch metrics and evaluation records where available. The interrupted seed-44 multimodal run retains its resumable checkpoints.

| Earlier run | Removed checkpoint epochs |
| --- | --- |
| `finetune_b4_seed42/B4-WARM-FULL/seed_42/full` | 01, 02, 03 |
| `finetune_b4_seed42_30ep/B4-WARM-FULL-30/seed_42/full` | 01, 02, 03, 05, 06, 07, 08, 09 |
| `finetune_seed44_30ep/B0-TEXT-WARM-FULL-30/seed_44/full` | 01, 02, 03, 04, 05, 06, 07, 08, 10, 11, 12, 13 |
| `full_finetune_v1/B4-FT-B/seed_42/full` | 01, 02, 03, 05, 06, 07, 08, 09 |

Removed folders

- `baseline_smoke/`
- `baseline_smoke_cpu/`
- `finetune_b4_seed42/B4-WARM-FULL-launch1/`
- `finetune_b4_seed42/B4-WARM-FULL-launch2/`
- `finetune_seed44_30ep/B4-WARM-FULL-30/seed_44/failed_launch/`
- `finetune_seed44_30ep/B0-TEXT-WARM-FULL-30/seed_44/failed_launch/`

The historical `e2e/b0_sha256.json` inventory predates this cleanup and includes eight entries for the two removed smoke-test folders. For a fresh smoke test, run `python -B -m A3.smoke_msrvtt_baselines` with an appropriate `--device` and a fresh `--output` directory. The historical run metrics and submission files remain available at their documented paths.

### M2 checkpoints and saved results

The cleanup preserved both M2 run directories, the original B0 baseline, and the dataset, model weights and preprocessing caches used to reproduce the M2 results. CLIP uses the evaluation frame cache at `full_finetune_v1/uniform_eval_rgb/` and the pretrained weights and tokenizer at `clip_validation_probe/weights/`.

| Checkpoint | Test queries | Saved Recall@1 | SHA-256 |
| --- | ---: | ---: | --- |
| `retrain_seed42_30ep/M2-MULTIMODAL/seed_42/full/best.pt` | 55,544 | 4.433% | `9cb7dccc6495d18fafd94e60c9d7bd23fe7640b6fadd599c968fc8be81353f72` |
| `retrain_seed42_30ep/M2-TEXT/seed_42/full/best.pt` | 52,554 | 15.466% | `82b90a4412e5795ec02ac304e72444e1f3d76695d85ae99cd523e7f6479e6833` |
| `retrain_seed42_30ep/M2-VIDEO/seed_42/full/best.pt` | 2,990 | 60.635% | `bf4fd700ec417f038b9154892e390205ce32a4f77d34e63f3d32caa621b976f9` |
| `clip_full_seed42/CLIP-B32-FULL/seed_42/full/best.pt` | 55,544 | 28.617% | `d9575d8c285fab26cbebbc898bfca6eea154ea8c65c10333d48d6d2f1c1c15d7` |
| `clip_full_seed42/CLIP-B32-FULL/seed_42/full/checkpoints/epoch_00.pt` | 55,544 | 21.052% | `be177bc63fa0e6e452589c0447c756c5d5873b564c9451f4f353136ed216ac08` |

### Split manifests

| Manifest | SHA-256 |
| --- | --- |
| `train_clips.csv` | `82852f51956fc8c0cbc6cf6a5a5a2e237438f71debc4eacfe683fb868493084e` |
| `train_captions.csv` | `b5679147d42887589a671dbba8c36d47e28cd2712990fbca24480707871912dc` |
| `val_clips.csv` | `d0a2c9109f10d8d1a656346b73673052e63f1ed15c224ef734119348ef5a7a5f` |
| `val_captions.csv` | `b48ce64b8a164d14796ae85f9f1d5e1616538e3a3a6aa0e5da211a76f1f962db` |
| `test_clips.csv` | `2663f2d9b3d005e968917b590169c54b7f1101e295d70ce38a95ea8b61f9d5da` |
| `test_captions.csv` | `14e15879e058f38cfe9d6c81879b521955651396424fc44c61f8da5e2c1c8726` |

### Verification

All five M2 checkpoints matched their saved SHA-256 hashes and loaded with strict model state checks. All six split manifests and CLIP preprocessing inputs matched their recorded hashes. The saved repeat evaluations in `m2_cleanup_audit/` matched the reported video-only, text-only and fine-tuned CLIP metrics. Full test inference was not rerun during cleanup.

All 75 retained entries in the historical B0 inventory matched their recorded hashes. The six checkpoints in `e2e/held_out_selection.json` also matched. The nine tests in `A3.test_msrvtt_e2e` passed. The assignment pages, A1–A3 tracked contents and `AI_USAGE.md` were verified unchanged.

## 2026-12-01 · Assignment 3 completion plan

Scope: audit and plan for the MSR-VTT video–text retrieval project. Requirements checked against the September 14 revision of `handbook-ene-v2.pdf`, §§2–5, 7.1–7.2, 7.6 and 24–32. M3 Final is worth **60% of A3** and the handbook deadline is **2 December 2026 at 23:59 ICT (GMT+7)**. The LMS redirected to sign-in, so any milestone-specific changes and submission records still need checking there.

### Work already in place

- [x] **M1 proposal.** The MSR-VTT proposal is on the assignment page. The public page still says approval is pending and requests confirmation of the unimodal protocols. The handbook requires approval before main experiments.
- [x] **M2 draft results.** The public Assignment 3 page shows video-only ResNet-18 (60.635% test R@1 on segment matching), text-only MiniLM (15.466% on alternate-caption matching) and uniformly pooled, fine-tuned CLIP ViT-B/32 (28.617% on caption-to-video). All three report R@1/5/10 and median rank. The two diagnostic tasks use different query/target definitions, so the scores answer different questions. Zero-shot CLIP and the ResNet-18 + MiniLM reference share CLIP's caption-to-video protocol.
- [x] **Dataset and saved artifacts.** The audit records 9,999 retained clips and 185,337 pairs after filtering, with no unmatched or empty captions and no source overlap across splits. The M2 README has setup and rerun commands. The three saved repeat evaluations are present in `output/a3/msrvtt/m2_cleanup_audit/`. Final assets and signed-in milestone receipts remain to be checked.
- [x] **Improved fusion design and partial ablation evidence.** B8 implements caption-conditioned frame weighting, with B9 retrained using uniform weights. Their saved configs differ only in experiment name and attention setting. Both checkpoint hashes match their saved validation evaluations. On 9,210 validation queries, B8/B9 R@1 is 12.302%/12.410% (1,133/1,143 hits); both have median rank 11. B9 has a saved full-test evaluation (3.714% R@1). The B8 directory has validation evidence and a checkpoint, but no held-out test evaluation was found there. Existing contact sheets in `e2e/held_out_qualitative/` can be reviewed for provenance and reused where applicable.

### Work still to do, in order

1. [ ] **Resolve proposal and submission status (§§4, 7 and 27).** Ask the group representative to check and record the approval decision and date for the MSR-VTT proposal, any conditions, whether the instructor accepted the two unimodal diagnostics, and the M1/M2 milestone records. Confirm the M3 deadline, submission instructions, and exact GroupRegistration name for the filename. Document original video and annotation usage terms or the instructor's guidance on the unresolved license before choosing public figures.
   **Done when:** The final package accurately reflects the documented approval and accepted protocol, plus any outstanding conditions. The registered group name, landing-page URL and LMS requirements are confirmed.

2. [ ] **Close the controlled fusion experiment (§§29–30).** Reuse B8 and B9 as the first path. Test whether learned caption-conditioned weights improve R@1 overall and help for brief actions. Hold encoder, data manifests, frame sampling, loss, budget, seed and validation checkpoint rule fixed. Verify provenance and use `A3.train_msrvtt_e2e evaluate --checkpoint … --split test --output … --examples` with fresh output paths. Use the saved B9 test run if it contains equivalent evidence, or repeat B9 to get matching ranks, examples and timings. Evaluate both with the same 55,544 caption queries and 2,990 test clips. Report R@1/5/10, median rank, signed changes and counts of top-1 gains/losses, including the result if learned weights hurt. Keep uniform CLIP as the rubric's simple-fusion baseline and strongest published M2 retrieval result. Use B8/B9 to isolate the pooling effect within the ResNet-18 + MiniLM family. Compare other model families descriptively on the common protocol. Repeat across seeds if feasible and label single-seed results.
   **Done when:** A matched held-out table, paired ranks, configs, checkpoint and manifest hashes, and an evidence-based conclusion are saved. A measured gain is not required by the handbook.

3. [ ] **Complete EDA, qualitative analysis and cost (§§3, 28, 30–31).** Derive retained pair and category counts by split, missing-modality rates, caption-length distributions and tokenizer truncation from the audited inputs. Review the sampled pairs and tally match, ambiguous and mismatch verdicts with denominators. For the held-out runs, align ranks by sentence ID and validate the annotated clip and competing results against representative frames. Include examples where visual/text evidence supports a match and where it conflicts, along with brief actions, generic captions, visually similar clips and audio-dependent wording when present. State how cases were sampled and report rates with denominators. Document seed, checkpoint selection, environment, hardware, parameters, training wall time, peak VRAM, inference latency, and gallery/query/scoring times with batching and cache assumptions.
   **Done when:** Every table and example is traceable to data or a saved run, and the report distinguishes dataset ambiguity from model errors.

4. [ ] **Write and link the final package (§§2–5, 7.6 and 31).** Build the report in the handbook's three parts: Problem and Data Description, Methodology, and Implementation Results. Include a pipeline diagram, preprocessing and example batch, both encoders, alignment, pooling/scoring, loss, missing-modality handling as applicable, pretraining/fine-tuning, training curves, ablation, cost, limitations and conclusion. Extend the A3 README with versioned dependencies, exact commands/configs, checkpoint access or reconstruction, and run-to-commit references. Append M3 to `assignment3.html` after the M1 and M2 sections. Link code, checkpoint instructions, report, slides and video from the assignment/landing pages. Complete the assignment-page and report AI disclosures and check the landing-page disclosure against §5. Keep the detailed work record here in `experiment_log.md` per project instructions and verify that the disclosure locations point to the relevant evidence.
   **Done when:** The PDF is named `<GroupName>_A3_Report.pdf` using the exact registered name, and the final page and repro steps are reviewed against the handbook.

5. [ ] **Record, publish and submit (§§2.3, 4 and 7).** Prepare slides and a short presentation covering setup, results, support/conflict examples and conclusions. Every member presents or defends a portion. Publish the YouTube video as Public or Unlisted with the handbook title format (`CO3133-Semester-261 – Group [ID] – Assignment 3`). Verify the deployed GitHub Pages links and video playback without account access. The group representative uploads the final PDF to the LMS and verifies the receipt.
   **Done when:** The final public links open and the representative has confirmed the LMS submission.

Planning audit only. No training, fresh model inference, publication or submission was performed.


## 2026-12-01 · Detailed M3 fusion ablation plan

**Question.** Does caption-conditioned frame weighting improve text-to-video retrieval over uniform weighting for ResNet-18 + MiniLM? The hypothesis is higher Recall@1 overall, with a possible benefit on brief actions when at least one sampled frame shows the described event. Recall@1 on the full test set is the primary outcome. Brief-action analysis is secondary and exploratory. Test both saved seed-42 checkpoints as selected by validation Recall@1, with earliest epoch winning ties. The only experimental change is the frame-weighting design used during training and inference.

### 1. Verify inputs and freeze the comparison

- [x] Confirm that the saved B8/B9 configurations differ only in `attention` (learned/uniform) and experiment name. Both use ResNet-18 + MiniLM, the same manifest hashes, eight RGB frames at 224×224, the same projection and contrastive setup, and the same seed and two-epoch training budget. Both `best.pt` SHA-256 hashes match their saved validation records. Validation R@1 was 12.302% for B8 and 12.410% for B9.
- [x] Audit the saved B9 test evaluation and its rank file. The saved file contains all 55,544 unique sentence IDs and matches their target clip IDs and caption text in `test_captions.csv`. All six saved manifest hashes and the B9 checkpoint hash match. The ranks independently give 2,063/7,142/11,278 hits at 1/5/10, or 3.714%/12.858%/20.305%, with median rank 55.
- [ ] Before inference, activate the A3 Python 3.12 CUDA environment. Check PyTorch, Torchvision, Transformers, PyAV, NumPy and Pillow imports and CUDA availability. Record the actual versions, GPU and evaluator commit. The base `py -3.12` interpreter checked during planning lacks these dependencies. Keep the existing checkpoints and validation/test data frozen.

### 2. Evaluate both saved checkpoints on the same test protocol

- [ ] Run B8 and B9 with the current evaluator and the same CUDA device. Use B9's historical test result as a parity check. All four training-time source hashes in the saved B9 config differ from the current files, so the fresh B9 pass controls for the evaluator revision and provides timing under the same setup. If the fresh B9 ranks differ from historical B9, record how many changed and investigate the runtime or code differences. Compare fresh B8 with fresh B9 and document any unresolved discrepancy before interpreting it. Keep old outputs intact.

```powershell
Set-Location C:\data\DL-ASS
$data = 'output/a3/msrvtt'
$runs = "$data/e2e"
$out = "$data/m3_fusion_ablation_$(Get-Date -Format yyyyMMdd_HHmmss)"
python -B -c "import torch, torchvision, transformers, av, numpy, PIL; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { throw 'Activate the A3 CUDA environment first.' }
foreach ($model in 'B8', 'B9') {
    python -B -m A3.train_msrvtt_e2e evaluate --root $data --split test --device cuda --examples `
        --checkpoint "$runs/$model/seed_42/full/best.pt" --output "$out/${model}_test.json"
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed for $model." }
}
```

- [ ] Validate both output JSONs before analysis. Require 55,544 unique queries, 2,990 candidates, the same six manifest hashes, expected checkpoint hashes, and a complete join on `sentence_id` with identical target `video_id` and caption text. Check that ranks are integers between 1 and 2,990, every reported retrieved ID belongs to the test gallery, and B9 target weights are uniform. Recompute Recall@1/5/10 and median rank from each rank file and reconcile them with the evaluator JSON.

### 3. Measure gains, losses and compute cost

- [ ] Save `paired_ranks.csv` with sentence ID, target video, category, both ranks, both top-1 IDs, and `B9 rank - B8 rank`. Positive values mean B8 moved the target up. Save `ablation_summary.json` with per-model query count, gallery size, hit counts, Recall@1/5/10, and median rank. Include B8 minus B9 differences in percentage points for recall and ranks for median rank.
- [ ] For each K in 1, 5 and 10, count both hit, B8-only hit, B9-only hit, and both miss. Verify the four counts sum to 55,544 and that B8-only minus B9-only equals the hit-count difference. Across all ranks, count B8 better, B9 better, and equal. Include representative category-level counts and signed R@1 differences with each category denominator. If reporting uncertainty, resample by source video where source IDs are available, or by target clip, to keep related captions together. Any interval describes this test set and seed.
- [ ] Read the saved training logs and the new evaluation JSONs for training time, gallery encoding, caption encoding, scoring, test wall time and peak reserved VRAM. Record hardware, batch sizes, precision and cache conditions. The learned weights depend on the caption–video pair, so scoring time and end-to-end time may tell different parts of the cost comparison.

### 4. Inspect support, conflict and brief-action cases

- [ ] Generate contact sheets using the two aligned rank files. Pick at least two B8-only top-1 hits and two B9-only top-1 hits when available. Also inspect a shared miss and a shared hit. Include cases with text and frame evidence in agreement and cases with conflicting or missing visual evidence. Keep failure examples as well as successes.

```powershell
python -B -m A3.analyze_msrvtt_e2e "$out/B8_test.json" --comparison "$out/B9_test.json" `
    --root $data --output "$out/examples"
```

- [ ] For each featured case, check the query, annotated clip, both retrieved clips and target-frame weights. Label what is visible and what is inferred. If inspecting short actions, use caption cues to nominate candidates, then verify the action against the source clip and sampled frames. Record the review sample and denominator. An attention weight indicates which frame the pooling emphasized. The two rank files and the clip evidence determine whether retrieval improved.

### 5. Decide what the ablation supports

- [ ] If B8 R@1 is higher, report the positive difference and both directions of change. If it is lower, report the decrease and use the reviewed cases and timing to explain where the learned design helped or hurt. If it is equal, report the tie and any changes in Recall@5/10, median rank or compute cost. Interpret a small difference as a seed-42 observation. Keep the B8/B9 causal comparison within ResNet-18 + MiniLM, with uniform CLIP shown elsewhere as the stronger M2 reference on the same retrieval protocol.
- [ ] **Completion check.** Save both evaluation JSONs and rank files, validation and checkpoint provenance, `paired_ranks.csv`, `ablation_summary.json`, the reviewed example sheets, and a report-ready metrics/cost table. Record the results and artifact paths in this log. The handbook's method/ablation and analysis requirements are in §§29–30.

Planning only. The saved B9 artifacts were checked and its metrics recomputed from ranks. B8 test metrics and paired deltas remain pending.


## 2026-12-01 · Proposed higher-accuracy CLIP experiment

The existing mean-pooled CLIP ViT-B/32 result is a credible M2 baseline: 28.617% test R@1, 53.370% R@5, 63.758% R@10 and median rank 5 on the 2,990-clip gallery. Its zero-shot counterpart reached 21.052% R@1 on the same queries, a gain of 7.565 percentage points after fine-tuning. The B8/B9 validation comparison provides no R@1 evidence yet that learned pooling improves this project. The B8/B9 runs use ResNet-18 + MiniLM. Their test ablation can run independently of the CLIP experiment.

- [ ] Use the saved fine-tuned ViT-B/32 as the shared initialization. Train a lightweight caption-conditioned frame scorer with the eight existing frame embeddings and keep the mean CLIP score as a residual path. Start with frozen encoders and cached embeddings to bound the pilot. Frame-level text matching is motivated by the X-CLIP retrieval paper (https://arxiv.org/abs/2207.07285). This experiment is a smaller scorer with this project's own splits and metrics.
- [ ] Compare the frozen scorer against the frozen mean baseline on validation. If it earns a useful validation gain at acceptable cost, optionally fine-tune both the mean control and the learned scorer from the same starting checkpoint. Match frame count, manifests, seed, loss, caption sampling, optimizer and training budget. Any later increase in frame count or backbone size needs its own matched mean-pooling control.
- [ ] Choose the recipe and checkpoint on validation R@1, freeze the choice, and evaluate the matched pair on the 55,544 test captions and 2,990 clips. Report R@1/5/10, median rank, paired top-1 gains/losses, latency and peak VRAM. Use the published CLIP result as the practical reference and the matched mean control to attribute any gain to the scorer.

The connected workspace currently reports GTX 1660 SUPER with 6 GiB VRAM. The new PC's GPU and VRAM are unverified. This is a proposed experiment. No training started.


### RTX A6000 VM plan

The user reports access to an RTX A6000 on a VM. NVIDIA lists up to 48 GB on the physical card and smaller vGPU allocations. At execution, capture the guest's GPU name, visible VRAM and driver with `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv` and verify PyTorch CUDA. Use a short eight-frame fine-tuning pilot starting from the existing batch size of 24 to measure throughput and peak VRAM. If the frozen CLIP scorer passes validation, fine-tune the mean and learned controls with the same settings. Change frame count or backbone in a separate matched experiment after the eight-frame comparison. VM capacity and throughput are pending verification. No training run was launched.

VM GPU selection: User supplied an `nvidia-smi` snapshot showing two RTX A6000 cards. GPU 1 (PCI `00000000:41:00.0`) had 202 MiB used of 49,140 MiB. GPU 0 had 35,808 MiB used, mostly by Ollama. The user selected GPU 1 for A3 jobs. In the VM shell, use `export CUDA_VISIBLE_DEVICES=1` before launching Python. The job should then see one GPU as `cuda:0`. Keep the existing `--device cuda` argument and verify the process under GPU 1 with `nvidia-smi -i 1`. No VM job was launched from the local workspace.

## 2026-12-01 · One-command A6000 training branch

Implemented `bash A3/run_a6000.sh` for a fresh Linux clone. It pins physical GPU 1 by UUID, installs a local Python/CUDA environment, fetches the pinned data and weights, verifies the six original manifest hashes, and records the runtime and source commit. The original fine-tuned checkpoint is Git-ignored. The default rebuilds a mean-pooled starting checkpoint from the pinned OpenAI weights. `A3_INIT_CHECKPOINT` can supply the original checkpoint to skip that stage. The runner then full-fine-tunes both eight-frame fusion arms from the shared initialization for three matched epochs. The learned residual starts at zero and uses caption-conditioned frame similarities. The VM job selects the two checkpoints by validation Recall@1, evaluates them both on the full held-out gallery, and writes `ablation_summary.json` and `paired_ranks.csv`. Existing completed stages are reused and interrupted training can resume with the same command. The frozen-encoder pilot in the earlier proposal is omitted from the default VM run so the workflow produces a matched full fine-tuning comparison directly.

Verification on the development PC: all nine existing E2E tests passed. The new learned scorer matched the mean scorer at initialization, loaded the original CLIP weights, normalized its per-frame weights, and completed a CUDA backward and optimizer step. Both matched training presets resolved to eight frames, batch size 24 and three epochs. The six dataset manifest hashes and referenced clips passed. The report generator passed an alignment and metric reconciliation check over 55,544 historical rank fixtures. Bash syntax and help passed, and the three large pinned Hugging Face asset URLs responded to byte-range requests. Full bootstrap and training on the A6000 VM remain unverified. No accuracy improvement has been measured.

## 2026-12-01 · A6000 settings for the existing ViT-B/32

The user clarified that the existing CLIP ViT-B/32 model should be retained and only its hardware and training settings changed. An unpublished ViT-L/14 draft was discarded. The pushed model implementation, pinned ViT-B/32 weights, eight frames, split manifests, loss, seed, learning rates and epoch budgets are retained.

The updated GPU 1 runner uses BF16 training, unchunked vision input, and probes physical batches of 8–256 with and without activation checkpointing. Each probe measures full forward, backward, gradient clipping and AdamW steps with zero learning rate. It selects the largest batch within the memory budget and within 85% of fastest measured model throughput. Both matched arms use the selected settings. A larger physical batch changes the in-loss negative set and number of updates per epoch. The new runner saves its benchmark and training artifacts to `output/a3/msrvtt/m3_clip_a6000_tuned/`, leaving the original run directory intact. Existing BF16-free invocations retain the old FP32/FP16 behavior, and the retrieval evaluator still uses FP32 for CLIP.

Verified Bash syntax and help, all nine existing unit tests, the exact B/32 backbone and frame count in configuration, and batch selection and out-of-memory recovery with mocked GPU measurements. The local GTX 1660 SUPER does not support native BF16. The A6000 batch, throughput, peak VRAM and accuracy remain pending a VM run.

## 2026-12-01 · Separate CLIP ViT-B/16 A6000 pipeline

Implemented on `codex/a3-a6000-b16` for physical GPU 1. The B/32 reference branch remains at `0a711a87f5dcfe82f88d8e6f86fa17816f2ebec4`. The B/16 runner uses native OpenAI checkpoint revision `57c216476eefef5ab752ec549e440a49ae4ae5f3` with verified weight SHA-256 `ec89c7b09c749a60aae3c9cd910516f24b58214a7df060b48962d14c469cfbf0`. All six retained MSR-VTT manifests match the previous experiment. The shortest retained clip has 30 decoded frames.

- Pilot physical batches 32, 64 and 128 at 8 and 16 frames. Screen with two optimizer steps, then run 50 steps per viable pilot. Measure allocated and reserved VRAM and optimizer-step throughput. Prefer 16 frames and a larger physical batch within 85% of the fastest viable same-frame pilot. Activation checkpointing starts off, with fallback if needed. Profile the cached RGB loader and choose workers subject to CPU, host RAM and shared memory.
- Fine-tune both encoders and projections in BF16 with FP32 parameters and loss, training TF32, SDPA, fused AdamW, 0.01 weight decay, cosine decay, 5% warmup, gradient clipping at 1.0, and LRs of 1e-5 vision, 5e-6 text, 1e-5 projections and 1e-4 learned fusion. Both arms use the same seed and native weights. The residual gate starts at zero. Symmetric video-ID multi-positive InfoNCE permits four rotating captions per clip. Include the final rebalanced batch for full clip coverage. Cache uint8 RGB and caption tokens.
- Use up to 15 training epochs, with a five-epoch minimum and four epochs of validation patience. Select on full-gallery validation R@1. Early stopping can produce different realized epoch counts. Save best, last and epoch-zero checkpoints with resume state. Evaluate FP32 on all 55,544 test captions against all 2,990 test clips. Run eight-frame zero-shot B/16 and a second zero-shot evaluation at 16 frames if 16 is selected. Full-gallery test ranks, R@1/5/10, median rank, historical B/32 comparisons, and compute measurements are emitted under `output/a3/msrvtt/m3_clip_a6000_b16/seed_42/`. The historical B/32 references come from the saved `zero_shot_test_evaluation.json`, `test_evaluation.json`, `result.json` and `epochs.json` files in `clip_full_seed42/CLIP-B32-FULL/seed_42/full/`.

Verified launcher syntax and help, manifest hashes, the nine existing unit tests, and the actual pretrained B/16 snapshot using PyTorch 2.9.1 and Transformers 4.57.6 on CPU. The smoke test decoded 16-frame samples and used two frames per clip for optimizer steps. It verified exact initial equality of mean and residual scores and updates to both encoders, both projections and the residual gate. The learned arm has 149,620,739 trainable parameters. Mocked hardware checks covered CUDA OOM and checkpointing fallback. A report smoke test emitted 55,544 paired rows against the audited caption IDs. GPU profile, native BF16 throughput, full training and test metrics are pending the VM run.
