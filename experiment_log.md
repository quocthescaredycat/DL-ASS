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

2. [x] **Close the controlled fusion experiment (§§29–30).** Use ViT-B/16 mean versus learned pooling as the M3 ablation. Both arms used the same 55,544 caption queries and 2,990 test clips. The audited archive contains their paired ranks, configs, checkpoint and manifest hashes, and epoch histories. Keep the published uniform ViT-B/32 result as the M2 simple-fusion baseline. The two tested ViT-B/32 fusion recipes provide supplementary quantitative comparisons.
   **Done when:** A matched held-out table, paired ranks, configs, checkpoint and manifest hashes, and an evidence-based conclusion are saved. A measured gain is not required by the handbook.

   **Result:** Learned B/16 gained 0.187 pp at R@1, with a source-cluster bootstrap interval spanning zero. The older B8/B9 test comparison remains a separate experiment.

3. [x] **Complete EDA, qualitative analysis and cost (§§3, 28, 30–31).** Derive retained pair and category counts by split, missing-modality rates, caption-length distributions and tokenizer truncation from the audited inputs. Review the sampled pairs and tally match, ambiguous and mismatch verdicts with denominators. For the held-out runs, align ranks by sentence ID and validate the annotated clip and competing results against representative frames. Include examples where visual/text evidence supports a match and where it conflicts, along with brief actions, generic captions, visually similar clips and audio-dependent wording when present. State how cases were sampled and report rates with denominators. Document seed, checkpoint selection, environment, hardware, parameters, training wall time, peak VRAM, inference latency, and gallery/query/scoring times with batching and cache assumptions.
   **Done when:** Every table and example is traceable to data or a saved run, and the report distinguishes dataset ambiguity from model errors.

   **Result:** [The M3 results analysis](A3/m3_results_analysis.md) contains the dataset and 100-pair visual review, eight verified B/16 retrieval cases with RGB contact sheets, the paired ablation analysis, and the B/16 cost table.

4. [ ] **Write and link the final package (§§2–5, 7.6 and 31).** Build the report in the handbook's three parts: Problem and Data Description, Methodology, and Implementation Results. Include a pipeline diagram, preprocessing and example batch, both encoders, alignment, pooling/scoring, loss, missing-modality handling as applicable, pretraining/fine-tuning, training curves, ablation, cost, limitations and conclusion. Extend the A3 README with versioned dependencies, exact commands/configs, checkpoint access or reconstruction, and run-to-commit references. Append M3 to `assignment3.html` after the M1 and M2 sections. Link code, checkpoint instructions, report, slides and video from the assignment/landing pages. Complete the assignment-page and report AI disclosures and check the landing-page disclosure against §5. Keep the detailed work record here in `experiment_log.md` per project instructions and verify that the disclosure locations point to the relevant evidence.

   - [x] Draft, compile, and inspect the final report PDF and editable LaTeX source.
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


## 2026-12-01 · CLIP learned pooling versus the published M2 baseline

Compared the user-supplied mean and learned summaries against the published fine-tuned mean-pooled CLIP ViT-B/32 reference in `assignment3.html` and the saved metrics in `output/a3/msrvtt/clip_full_seed42/comparison.json`. Each test summary reports 55,544 caption queries and a 2,990-video gallery. The M2 video-only and text-only rows use different retrieval tasks.

| Held-out caption-to-video retrieval | R@1 | R@5 | R@10 | Median rank | Mean rank |
| --- | ---: | ---: | ---: | ---: | ---: |
| Published M2 CLIP ViT-B/32, mean pooling | 28.617% | 53.370% | 63.758% | 5 | 51.474 |
| New mean pooling | 28.763% | 53.444% | 63.839% | 4 | 51.803 |
| New learned pooling | 29.802% | 54.724% | 65.069% | 4 | 48.441 |
| New mean minus M2 | +0.146 pp | +0.074 pp | +0.081 pp | −1 | +0.329 |
| New learned minus M2 | +1.185 pp | +1.354 pp | +1.311 pp | −1 | −3.033 |
| New learned minus new mean | +1.039 pp | +1.280 pp | +1.230 pp | 0 | −3.362 |

The new learned arm added 658 net top-1 hits over M2. The new mean arm added 81. Within the new pair, learned pooling gained 1,744 top-1 hits and lost 1,167, for 577 net hits. The corresponding learned-only and mean-only counts were 1,755 and 1,044 at R@5, and 1,604 and 921 at R@10. Target rank improved for 16,343 queries, worsened for 14,774, and tied for 24,427. The paired counts sum to the reported query count at each cutoff, and their margins reproduce the reported recall.

On validation (9,210 queries, 497 videos), R@1 was 47.068% for M2, 47.090% for the new mean arm, and 48.697% for the learned arm. The new arms both selected epoch 3 and the M2 run selected epoch 4. Reported training took 527.24 s for mean and 527.62 s for learned, with approximately 3.18 GiB peak reserved VRAM in both arms. Test wall time rose from 31.27 s to 33.23 s (+6.3%). Scoring alone rose from 0.35 s to 3.15 s (9.1×), and test peak reserved VRAM rose from 1.78 to 1.87 GiB. The historical M2 run recorded 3,638.88 s of training across five epochs and 158.39 s for its selected test evaluation. Differences in run setup and training budget limit historical speed comparisons.

The new pair provides one run's evidence of a pooling gain on this split. The historical comparison measures the overall change from M2. The pasted summary is the source for the new metrics and hashes. The new checkpoints, configuration, manifest hashes and query-level ranks were unavailable for local verification, so the exact backbone, run conditions and per-category effects remain unverified. The separate B8/B9 ResNet-18 + MiniLM ablation still has its own outstanding test evidence.

- New mean checkpoint SHA-256 `fb5747e6f7f8cc4b55614bd02c967148f00fb18e173bdd543ece51e891972976`
- New learned checkpoint SHA-256 `90c625a1d20070108140f505677ac16200d97efc1cfd4c1201e4ab009ce94056`

## 2026-12-01 · Handbook check for two-stage CLIP fine-tuning

The B/32 training design fits handbook §§24 and 29–30. These sections require a documented training strategy and a controlled fusion ablation. They prescribe no number of fine-tuning stages. Use the shared-checkpoint B/32 mean versus learned comparison for the fusion result. Report the historical B/32 versus new B/16 comparison as an overall system comparison because backbone, sampling or training settings can differ. B/16 mean versus learned can also support a within-backbone ablation when both runs match on initialization, recipe and evaluation. State the actual stopping epochs.

The assignment still requires both unimodal baselines, retrieval metrics on the stated protocol, qualitative support and conflict cases, error and compute-cost analysis, and the final deliverables listed in §7.6. Section 27 requires approval before the main experiments. The public proposal labels instructor review as pending, so the actual approval status and any conditions remain unverified here.

## 2026-12-01 · Tuned A6000 ViT-B/32 versus the initial ViT-B/32 run

The user identified the first pasted summary as the full A6000 run and the second as the initial ViT-B/32 run. The initial checkpoint hashes match the previously logged pair. Both summaries report 55,544 test captions against 2,990 clips. All four checkpoints were selected at epoch 3. Reported validation R@1 was 46.960% for tuned mean and 48.306% for tuned learned, versus 47.090% and 48.697% for the initial pair.

| B/32 test configuration | R@1 | R@5 | R@10 | Median rank | Mean rank | Arm training time | Peak reserved training VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial mean | 28.763% | 53.444% | 63.839% | 4 | 51.803 | 527.24 s | 3.18 GiB |
| Initial learned | 29.802% | 54.724% | 65.069% | 4 | 48.441 | 527.62 s | 3.18 GiB |
| Tuned A6000 mean | 29.078% | 53.383% | 63.820% | 5 | 53.613 | 162.16 s | 39.19 GiB |
| Tuned A6000 learned | 29.850% | 54.449% | 64.794% | 4 | 50.770 | 162.08 s | 38.28 GiB |

Within the tuned pair, learned fusion gained 0.772, 1.066 and 0.974 percentage points at R@1/5/10 and lowered median rank from 5 to 4. It moved 1,630 captions into the top spot and 1,201 out, a net gain of 429. At R@5 the learned-only and mean-only counts were 1,633 and 1,041, and at R@10 they were 1,419 and 878. Across all ranks, 14,897 improved, 15,767 worsened and 24,880 tied. Mean rank improved by 2.842 places, so total upward movement outweighed total downward movement. Test scoring took 3.280 s with learned fusion and 0.362 s with mean pooling. End-to-end evaluation took 31.88 s and 30.29 s respectively.

Across recipes, the tuned learned arm had 27 more top-1 hits (+0.049 pp) and 153 fewer hits at both R@5 and R@10 (−0.275 pp each). Both learned arms had median rank 4. Tuned arm training took about 3.25× less time for each fusion setting, excluding the shared initialization, profiling and test. Both tuned arms peaked at about 32.37 GiB allocated, with reserved peaks shown in the table. The tuned learned arm was +1.233 pp at test R@1 versus the published M2 mean baseline. Report the cross-recipe comparison as a speed and retrieval trade-off. The reported differences describe one result per recipe.

Recomputed recalls and verified both pairs' aggregate hit counts, margins and rank-movement totals. The source is the user-pasted summaries. The tuning profile, exact runtime configuration, manifest and checkpoint files, and query-level ranks are still unavailable for verification here.

- Tuned mean checkpoint SHA-256 `3bc1cf14c2784d11514d44c4a1b3bb5ec0295cd2b1b6e2cdc3101e247ae6706e`
- Tuned learned checkpoint SHA-256 `4144d55da5d4299c0d21d0059c54e961920ef98f25dfcbd27d2eeb37cbd25bff`

## 2026-12-01 · Full CLIP ViT-B/16 fine-tuning results

The user supplied the completed seed-42 A6000 B/16 summary. The launcher starts both arms from the same native pretrained CLIP snapshot. The reported profile selected 16 frames, a physical batch of 32, four loader workers and activation checkpointing, with BF16 training and FP32 evaluation per the launcher. Both arms completed 15 epochs. Full-gallery validation R@1 selected mean pooling at epoch 15 (50.402%) and learned pooling at epoch 14 (50.565%) on 9,210 captions against 497 clips. The summary reports finite gradients and nonzero weight updates in sampled layers of both encoders and both projections. The mean arm had 149,620,737 trainable parameters and learned pooling added two.

| Model and recipe | Test R@1 | Test R@5 | Test R@10 | Median rank |
| --- | ---: | ---: | ---: | ---: |
| B/16 zero-shot, 8 frames | 23.187% | 43.322% | 52.767% | 9 |
| B/16 zero-shot, 16 frames | 23.363% | 43.688% | 53.010% | 8 |
| B/16 fine-tuned mean, 16 frames | 32.241% | 57.754% | 67.863% | 4 |
| B/16 fine-tuned learned, 16 frames | 32.428% | 57.794% | 68.004% | 4 |

All B/16 test results used 55,544 caption queries against 2,990 clips. At 16 frames, mean-pooling fine-tuning improved over zero-shot by 8.878, 14.066 and 14.853 percentage points at R@1/5/10. With eight frames and mean pooling, zero-shot B/16 improved over the historical zero-shot B/32 result by 2.135, 2.159 and 2.240 percentage points. Learned B/16 improved R@1 by 2.578 pp over tuned learned B/32, 2.627 pp over initial learned B/32, and 3.811 pp over the published M2 B/32 mean result. Those fine-tuned comparisons measure the overall system change, including backbone, frames and training recipe.

Within B/16, learned pooling gained 0.187, 0.040 and 0.140 percentage points at R@1/5/10 relative to mean pooling. Median rank stayed at 4 and mean rank improved from 45.004 to 44.244.

| Test cutoff | Learned-only hits | Mean-only hits | Net learned gain |
| --- | ---: | ---: | ---: |
| Top 1 | 1,467 | 1,363 | 104 |
| Top 5 | 1,289 | 1,267 | 22 |
| Top 10 | 1,148 | 1,070 | 78 |

Learned pooling improved the ground-truth rank for 15,274 captions, worsened it for 14,324, and tied for 25,946. The gain is small on this seed, with a smaller R@1 delta than the tuned B/32 pair (+0.772 pp) or the initial B/32 pair (+1.039 pp). Caption ranks and clip-level uncertainty remain to be reviewed.

| B/16 arm | Training time | Peak training allocated / reserved VRAM | Test scoring time | Full test time |
| --- | ---: | ---: | ---: | ---: |
| Mean | 5,236.03 s | 10.55 / 11.31 GiB | 0.379 s | 142.15 s |
| Learned | 5,252.43 s | 10.55 / 11.31 GiB | 3.107 s | 144.59 s |

The two training arms took about 2 h 55 min combined, excluding profiling and evaluation. Learned scoring took about 8.2× as long, while full evaluation took 1.7% longer because gallery encoding consumed about 129 s in both arms. The 16-frame candidates at batches 32, 64 and 128 ran out of memory without activation checkpointing. The selected checkpointed profile reached 19.80 clips/s and 11.75 GiB peak reserved. The tested 8-frame batch-32 profile without checkpointing reached 46.80 clips/s and 26.96 GiB peak reserved. The profile compared those settings for feasibility and throughput. Their fine-tuned retrieval accuracy was measured only for the selected 16-frame setting.

Recomputed recalls from hit counts and reconciled paired test outcomes and rank-movement totals. The pasted summary is the source for the new metrics and hashes. Local verification of the checkpoint bytes, arm configs, and per-caption records is pending. The expected VM directory is `output/a3/msrvtt/m3_clip_a6000_b16/seed_42/`. Retain the paired ranks and each arm's test examples and training/selection history for M3.

- B/16 mean checkpoint SHA-256 `fcca2935d62d815c8a86655e31c58303c5edfc98741564b831c6ec7cd94cc216`
- B/16 learned checkpoint SHA-256 `7700fe5f631ddcc1be1dde4b546c1d1b7cb1479e2145fb02a027d9979f1b76c1`

## 2026-12-01 · A3 submission readiness after the B/16 run

Checked handbook §§4, 7.6 and 29–31 against the local files and reported VM results. The reported B/16 mean-versus-learned pair provides the aggregate quantitative evidence for the required controlled fusion ablation. The handbook requires at least one such comparison. B8/B9 remains an unfinished supplementary comparison if CLIP is used for the final ablation, subject to any instructor conditions. The published M2 draft has both unimodal diagnostics and a simple fusion baseline. The final report should state the different protocols and confirm acceptance of the diagnostic baselines with the instructor.

The local assignment page stops at M2 and marks dataset approval pending. The local A3 folder contains the M1 proposal PDF. The final report, slides, presentation video links and VM B/16 per-caption ranks were not found in this checkout. Import the paired ranks and test examples, document support and conflict cases, finish the EDA, error and cost analysis, and record checkpoint access or reconstruction instructions. Complete and link the M3 package and check the signed-in LMS for approval conditions and the final submission receipt. Handbook deadline: 2 December 2026 at 23:59 ICT.

## 2026-12-01 · A3 dataset, retrieval error and compute analysis

Wrote [the M3 results analysis](A3/m3_results_analysis.md) for the final report, following handbook §§28–31. Independently joined the retained manifests, checked their hashes against the B/16 run record, confirmed all 185,337 captions join within their split, and inspected stream headers for all 9,999 retained clips. No RGB/text inputs are missing on the retained set and no clip has audio. Recomputed clip/pair counts for all 20 categories, caption word lengths, and B/16 token lengths. The pinned B/16 tokenizer matched the SHA-256 in the run record and no retained caption exceeds the 77-token input length. Test caption normalization found 1,464 strings shared across different clips and 5,440 affected test queries.

Reviewed the 100 seed-42 pairs with four sampled frames each and checked all decoded frames for two apparent discrepancies. The [pair review CSV](A3/m3_pair_review.csv) records 60 visually supported, 39 ambiguous and one likely mismatch. Full-frame review resolved the bus scene in `video9572` and supported the likely mismatch for the dermatology presentation `video7633`. The manifests and retrieval labels were kept fixed.

Verified the saved B4 and B9 test rank files against all 55,544 audited sentence IDs, target clips and query texts. Confirmed the saved B4 and B9 ranks and top results for all 14 examples and visually inspected six contact sheets for support, conflict, brief action, missing sampled evidence, audio ambiguity and generic wording. The older runs differ in training and pooling. Use them to illustrate task-level errors. The B/16 ablation table and timing/VRAM analysis use the supplied, internally reconciled summary. B/16 example selection and any category-level attribution are pending the VM's paired ranks and two arm rank files. The analysis includes an exact archive command for those and the epoch histories.

## 2026-12-01 · B/16 VM evidence and final-model error analysis

Imported the 11 regular files in the supplied archive into `output/a3/msrvtt/m3_analysis/b16_evidence/`. Archive SHA-256 `ef47f5dde8e534958b810b6871f5d7097f49dfc2424181099ffe11470cd7c152`. The archive summary exactly matches the earlier pasted summary. Both arm configs match their evaluation files, the six local manifest hashes and the six corresponding Git source blobs in `a6c7760ccfadf9fd69aa7fffbf8de17a436cf20d`. The config differences are experiment name, fusion mode and learned fusion learning rate. Verified all 55,544 paired rows against both rank files and the test manifest, including target clip, caption, category and predicted top clip. Recomputed all headline metrics and paired counts. Both epoch histories contain 15 epochs and 3,060 updates, cover all retained training captions and reproduce the reported validation checkpoint selection. The archive supplies checkpoint hashes and metrics; the checkpoint binaries are on the VM.

For B/16, learned gained 104 net top-1 queries (+0.187 pp). A 20,000-resample paired bootstrap grouped test queries by 2,151 source IDs and gave a 95% percentile interval of −0.056 to +0.431 pp for R@1. Learned gained in 12 category IDs and lost in eight. Reviewed 10 candidate 16-frame contact sheets and selected eight for the [M3 results analysis](A3/m3_results_analysis.md), including two learned-only top-1 hits, two mean-only top-1 hits, a shared hit, a likely caption mismatch and two shared misses with action or wording ambiguity. The analysis and controlled experiment checklist items are complete locally. Final report, page, slides, video and submission remain separate checklist items.

## 2026-12-01 · A3 M3 LaTeX report

Prepared [the report PDF](A3/G09_A3_Report.pdf) and [editable LaTeX source](A3/report/report.tex). Used the A1 final report source for the article styling and running headers and the A2 final PDF as the cover and front-matter reference. The A2 LaTeX source was unavailable in this checkout. Applied handbook §§3, 5 and 28–31 to organize the problem and data, methods, and implementation results. Included repository disclosure and checkpoint reconstruction details in the report. The PDF follows the previous reports' `G09` filename convention, pending verification against the exact GroupRegistration name.

Used the audited manifests for the category plot and both B/16 epoch histories for the learning curves. Replayed the epoch-one shuffle and caption rotation to illustrate the first training batch with cropped 16-frame RGB from `video5200`. The four held-out images are byte-identical copies of the verified B/16 contact sheets for query IDs 188401, 159812, 189370 and 175997. These show a learned gain, learned loss, shared hit, and caption–video conflict. All eight figure captions appear below their figures.

Built with Tectonic 0.17.0 and rendered all 15 pages with Poppler. Inspected the pages, checked the PDF metrics and checkpoint hashes against the run archive, and confirmed that references resolve without unresolved markers or overfull boxes. PDF SHA-256 `d7d91052ff5ab316dac3177bb4837765986f2989fe5179dfac7f14f3051eae43`. The current MSR-VTT proposal page shows approval pending. The earlier PairDX proposal PDF covers a different task. Instructor approval and any conditions on the diagnostic baselines still require verification. No training, publication or LMS submission was performed. `AI_USAGE.md` retained SHA-256 `94cc13515b8589a522f1c5c64d3332195f710a416771916e816b5a407b3fa09b`.

## 2026-12-02 · Expanded A3 report and configuration names

Expanded [the report PDF](A3/G09_A3_Report.pdf) to 29 physical pages, with 24 numbered body and appendix pages. Used A2's eight-section organization, separate front-matter lists, Roman section headings, comparison narrative, and detailed appendices while retaining the three report parts required by the handbook. Added a fuller dataset audit, encoder and loss descriptions, separate experimental design, cumulative test ranks, category-level paired outcomes, B/32 resource analysis, and the complete B/16 epoch table. Rebuilt the added charts and data rows from the audited manifests, 55,544 paired query ranks, and epoch histories using [the report evidence script](A3/report/build_evidence_figures.py).

Renamed the report configurations using the backbone, training stage, pooling rule, and A6000 batch recipe. The main result compares **B/16 Fine-Tuned Mean** with **B/16 Fine-Tuned Caption-Weighted**. The two B/32 A6000 recipes are **Standard Batch** and **Large Batch**, each with its mean and caption-weighted variant. The reproducibility section maps each display name to its run record. Actual experiment IDs, configurations, and checkpoints were preserved.

Added the real held-out contact sheets for query IDs 162472, 172272, 140461 and 140201. All eight contact sheets match their source images and the authored target ranks match the B/16 archive. Checked that all 15 figure captions are concise and below their figures. Rendered and inspected all 29 pages, and verified recall values, checkpoint hashes, figure captions, and references. The final PDF SHA-256 is `997954d0fa12b833bb6948188e7b9f6b925c45846acd0db1465f65d65db0a6e2`. No model was retrained and no training configuration was modified. `AI_USAGE.md` retained SHA-256 `94cc13515b8589a522f1c5c64d3332195f710a416771916e816b5a407b3fa09b`.

## 2026-12-02 · A3 caption placement and disclosure edit

Removed the AI Usage Disclosure section from the [report PDF](A3/G09_A3_Report.pdf) and LaTeX source at the user's request. Handbook §5.1 calls for a disclosure in each submitted report. The repository `AI_USAGE.md` remains unchanged. Moved all 18 table captions below their tables, including the side-by-side appendix tables. Kept all 15 figure captions below their visuals and reordered the query and rank strips in the eight retrieval figures so they appear after the sampled frames. The original JPEG evidence files are unchanged.

Recompiled and rendered the 29-page PDF. Checked that all table captions follow their bottom rules, verified the figure caption order, and inspected the affected pages. PDF SHA-256 `71db007eed060fb003f60cb7fdce91bbcdc61fd38e4c16096d349e535ffc4758`.

## 2026-12-02 · A3 final submission status

Checked the current package against handbook §§2, 4, 7.6 and 27–31. The local report and matched B/16 fusion ablation are complete. The public landing page links to Assignment 3, but the live assignment page still ends at Milestone 2 and shows the MSR-VTT proposal as pending instructor review. The final report URL returned HTTP 404. Checkpoint reconstruction is documented in `A3/README.md`; the final page still needs a link to the B/16 instructions, source revision, and report. The final page also needs the presentation video and slides. The report disclosure remains removed at the user's request.

The actual MSR-VTT approval decision and any conditions on the unimodal protocols, exact GroupRegistration filename prefix, and LMS submission receipt remain unverified. The revised handbook lists 2 December 2026 at 23:59 ICT as the M3 deadline. No publication, upload, or training was performed during this check.

## 2026-12-02 · A3 Milestone 3 submission page

Appended the final milestone to [assignment3.html](assignment3.html) and added top-of-page links to M1, M2, M3, and the [final report](A3/G09_A3_Report.pdf). Preserved the M1 proposal text and the M2 results. The M3 section summarizes the audited data, held-out B/16 results, matched pooling ablation and bootstrap interval, three retrieval examples, and measured compute cost. It links to the B/16 reproduction instructions and the exact source revision used for the run.

Checked all in-page anchors and relative file links, matched the B/16 table and top-1 gain against the saved run summary, and confirmed the table scrolls within its container at a 390 px viewport without overflowing the page. The table fits at 1,024 px. Verified the report SHA-256 against the final build and confirmed `AI_USAGE.md` retained SHA-256 `94cc13515b8589a522f1c5c64d3332195f710a416771916e816b5a407b3fa09b`. The submission page excludes the disclosure at the user's request. Presentation slides and recording were unavailable in the checkout. The final PDF is present locally and still untracked. No deployment or LMS submission was performed.

## 2026-12-02 · A3 report school logo

Verified that the existing cover already displayed the HCMUT logo. Added the same logo beside the university name in the running headers of the [LaTeX source](A3/report/report.tex), following the earlier assignment PDFs, and rebuilt the [Assignment 3 report](A3/G09_A3_Report.pdf) with Tectonic 0.17.0.

Rendered all 30 pages with Poppler. Compared with a clean build of the previous source and confirmed that the cover matched pixel for pixel, all 29 running headers showed the logo, and all rendered differences were confined to the headers. Extracted text, pagination, outline count, and per-page link counts matched. The updated PDF SHA-256 is `fd534d68174396897d65de0a0426685d09edb2c6c9105994e823009846fd7766`. Verified `AI_USAGE.md` against its starting SHA-256 `fcfe2ca9132e3558a0e7ba5bb9b7c987d9ff7f13d3b8f7a3ff6e15b7e837ed98`.

## 2026-12-02 · Assignment 3 HTML recheck

- **Handbook and page.** Checked §§2.2–2.3, 4–5, 7.6 and 27–31. The page includes the group and instructor, problem, dataset and EDA, methods, setup, results, comparisons, error analysis, limitations, reproduction instructions, code, report, slides, video and assignment-specific disclosure. M1 records the proposal and its pending status. M2 contains quantitative video-only, text-only and simple-fusion results under their stated protocols. M3 contains the improved fusion, matched ablation, modality interaction and compute analysis. Added an explicit conclusion, linked three held-out frame examples, clarified late fusion, and linked the rendered Assignment 3 disclosure heading on GitHub.
- **Style and evidence.** Kept M1, M2 and M3 in order. Matched Assignment 2's video player styling and verified the shared stylesheet, page widths, 16:9 player, in-page anchors and M3 table scrolling in Chrome at 390 and 1,280 CSS pixels. Checked the B/16 headline values against the report and slide 17. Recomputed top-k hits, median ranks and 1,467 gained versus 1,363 lost top-1 hits from 55,544 archived paired ranks. Verified the three linked frame files and their query outcomes.
- **Public links and submission.** GitHub Pages serves the pre-audit HTML, the 30-page report and the 32-slide deck. The public report differs from the newer local logo build. The pinned README and rendered disclosure heading were reachable, with intermittent GitHub HTTP 429 and 503 responses on repeat requests. YouTube reports that the 24:20 video is unlisted and embeddable. The recording's presenter coverage remains unverified. The LMS redirects to login. Instructor approval, any conditions on the unimodal diagnostics, the exact GroupRegistration name and the LMS receipt remain unverified. The dataset usage terms remain unverified. The final checkpoint binaries are on the training VM and the page links reconstruction instructions. No materials were deployed or submitted in this audit.
- **File scope.** This audit changed `assignment3.html` and this log. `AI_USAGE.md` retained its starting SHA-256 `b8ffb649f68b87aed5e7f5af0e3e912d81bd9e633de256f5cd5df55a7d30dcd7`.

## 2026-12-02 · Full Assignment 3 handbook audit

- **Registration and filename (§§1.2, 4.1 and 7.1).** The official workbook records `G-09` for all three members and the correct public landing page in `GroupLink`. The LMS filename must be `G-09_A3_Report.pdf`. Prepared a byte-identical local upload copy at `output/a3/submission/G-09_A3_Report.pdf`. Its SHA-256 is `fd534d68174396897d65de0a0426685d09edb2c6c9105994e823009846fd7766`.
- **M1 proposal (§§7.6 and 27–28).** The MSR-VTT proposal covers the task, modality alignment, data provenance, pair-quality plan, splits, metrics, baselines and compute. The group previously confirmed dataset approval. The public M1 record still says pending. The signed-in course and available records did not establish a written decision, approval date, or conditions on the two within-modality diagnostics. The pinned mirror and Microsoft publication do not establish the original media and annotation usage terms. The report records that limitation.
- **M2 and M3 technical work (§§7.6 and 29–32).** M2 reports video-only segment matching, text-only alternate-caption matching and simple CLIP fusion with Recall@1/5/10 and median rank. The unimodal diagnostics use different query and target units. M3 reports the final B/16 matched mean versus caption-weighted ablation, validation checkpoint selection, held-out results, paired uncertainty, modality support and conflict, error analysis and training and inference costs. The report and slides agree with the archived final results. The nine `A3.test_msrvtt_e2e` tests passed.
- **Report, site, source and disclosures (§§2, 3, 4 and 5).** GitHub Pages serves the committed HTML, the 30-page report and the 32-slide deck at `e85c859`, including the earlier HTML fixes and the report logo build. The report covers problem and data, methodology, and implementation results. Verified AI disclosure on the landing page, assignment page, report, and repository file. The checkpoint binaries are on the VM. The report's reconstruction command uses the reachable pinned commit. The older README command referenced a deleted branch. Updated the local README and assignment page with the pinned command, added direct A3 deliverable links on the local landing page, and repaired links to the archived proposal and tracked result evidence. Checked local links and launcher syntax. No full reconstruction was run during this audit.
- **Video (§2.3).** The unlisted 24:20 YouTube video played in Chrome. Its transcript covers problem and data, methods, setup, results, modality support and conflict, errors and conclusions. Verified named active presenter tiles for Quốc at 2:25, Vũ at 9:43 and Long at 19:27. Its title uses `Group G09`. For an exact registered-name match, use `CO3133-Semester-261 – Group G-09 – Assignment 3`.
- **LMS submission (§7).** The signed-in CC01 course identifies handbook v2 as current. The Assignments section lists the handbook and registration link and showed no A3 upload activity. The course forum had no topics and the grade report showed no A3 entry. No submission receipt was verified. Handbook deadline remains 2 December 2026 at 23:59 ICT. This audit made no upload, publication or video edit. `AI_USAGE.md` retained SHA-256 `b8ffb649f68b87aed5e7f5af0e3e912d81bd9e633de256f5cd5df55a7d30dcd7`.
