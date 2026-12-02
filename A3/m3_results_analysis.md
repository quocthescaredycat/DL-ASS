# Assignment 3 results analysis

CO3133 · MSR-VTT text-to-video retrieval · Seed 42

## Dataset and pair quality

We matched captions to clips by `video_id` within the original train, validation and test splits. The local media audit recorded 10,000 decodable source clips. We removed one duplicate training interval and its 20 captions, followed by 14,643 repeated captions within the same clip after normalizing case and whitespace. All six retained manifest hashes matched the run record supplied with the B/16 results. The retained splits have disjoint source IDs.

| Split | Retained clips | Retained pairs | Missing or unreadable RGB clips | Empty or unmatched retained captions | Clips with an audio stream |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 6,512 | 120,583 | 0 | 0 | 0 |
| Validation | 497 | 9,210 | 0 | 0 | 0 |
| Test | 2,990 | 55,544 | 0 | 0 | 0 |
| Total | 9,999 | 185,337 | 0 | 0 | 0 |

Both required input modalities, RGB and caption text, are present for every retained pair. The local video files are 298 × 224 at 3 FPS. An audio-stream scan confirmed that all retained clips lack audio. This limits the visual verification of lyrics, spoken topics, and narrated events. Annotated clips span 10–30 seconds (median 13 seconds), with 11–20 retained captions per clip (median 19). All 20 categories appear in every split. Category 3 has 1,108 clips (11.1%); category 15 has 159 (1.6%). The appendix provides counts by split and category.

| Split | Caption words, mean / median / P95 | CLIP B/16 tokens, mean / median / P95 / max | Captions over 77 tokens |
| --- | --- | --- | ---: |
| Train | 9.399 / 9 / 18 | 11.659 / 11 / 20 / 76 | 0 / 120,583 |
| Validation | 9.337 / 8 / 18 | 11.577 / 11 / 20 / 54 | 0 / 9,210 |
| Test | 9.442 / 9 / 18 | 11.707 / 11 / 20 / 70 | 0 / 55,544 |
| Total | 9.409 / 9 / 18 | 11.669 / 11 / 20 / 76 | 0 / 185,337 |

Words are whitespace-delimited. Token counts include CLIP's start and end tokens, before padding or truncation, using the B/16 tokenizer whose file hash matches the run's input record. P95 uses the nearest-rank percentile.

The AI-assisted visual review used the existing seed-42 sample of 100 annotated pairs, covering all 20 categories with two training, one validation, and two test pairs per category. Each review used four screen captures spread across the clip. All decoded frames were checked in two cases where the initial visual evidence appeared inconsistent with the caption. The review assigned one label per pair. **Visually supported** means the sampled RGB supports the central description. **Ambiguous** means an important detail cannot be resolved from the RGB evidence. **Likely mismatch** means the clip consistently shows an incompatible scene.

| Sample | Visually supported | Ambiguous | Likely mismatch | Reviewed |
| --- | ---: | ---: | ---: | ---: |
| Train | 22 | 18 | 0 | 40 |
| Validation | 12 | 8 | 0 | 20 |
| Test | 26 | 13 | 1 | 40 |
| Total | 60 | 39 | 1 | 100 |

These counts describe a single visual review of the category-balanced sample. They do not estimate annotation accuracy for the full dataset. For example, the woman and children on a bus in `video9572` appeared only after checking more than the four sampled frames. In contrast, all decoded frames of `video7633` show a dermatology presentation, including rosacea slides, for the caption “scene from a reality tv show” (sentence 175997). The likely mismatch remained in the fixed evaluation manifest. See the [row-level review](m3_pair_review.csv) and the local artifacts `dataset_audit.json`, `media_audit.json`, and `pair_review_sample.csv` under `output/a3/msrvtt/`.

## Retrieval and fusion ablation

The M2 benchmarks evaluate different query tasks. The video-only ResNet-18 diagnostic retrieves a matching segment for a video query (60.635% R@1). The text-only MiniLM diagnostic retrieves the canonical caption for an alternate caption (15.466% R@1). The multimodal pipeline retrieves the annotated video from text. All three use 2,990 gallery candidates, but differences in the queries and targets prevent a direct modality contribution estimate from their scores. Include the complete M2 metrics and protocol definitions in the final report.

The B/16 ablation tests whether caption-conditioned frame weighting improves text-to-video retrieval relative to uniformly pooled frames. The two archived configs match on the pretrained snapshot, split, 16-frame sampling budget, training recipe, seed and validation checkpoint selection rule. The learned arm adds the fusion parameters and their learning rate. Both arms completed 15 epochs and 3,060 optimizer updates with 100% retained training-caption coverage. Checkpoints were selected independently by maximum full-gallery validation R@1, selecting epoch 15 for mean (50.402%) and epoch 14 for learned (50.565%). The primary comparison is the test difference in R@1 on the shared gallery. R@5, R@10, median rank, paired outcomes and cost describe the trade-off.

| Text-to-video configuration | Test R@1 | R@5 | R@10 | Median rank |
| --- | ---: | ---: | ---: | ---: |
| ViT-B/32 M2 fine-tuned mean | 28.617% | 53.370% | 63.758% | 5 |
| ViT-B/32 initial mean | 28.763% | 53.444% | 63.839% | 4 |
| ViT-B/32 initial learned | 29.802% | 54.724% | 65.069% | 4 |
| ViT-B/32 tuned mean | 29.078% | 53.383% | 63.820% | 5 |
| ViT-B/32 tuned learned | 29.850% | 54.449% | 64.794% | 4 |
| ViT-B/16 zero-shot mean, 16 frames | 23.363% | 43.688% | 53.010% | 8 |
| ViT-B/16 fine-tuned mean, 16 frames | 32.241% | 57.754% | 67.863% | 4 |
| ViT-B/16 fine-tuned learned, 16 frames | 32.428% | 57.794% | 68.004% | 4 |

The B/16 ablation gained 0.187, 0.040 and 0.140 percentage points at R@1, R@5 and R@10 respectively. At rank one, learned pooling gained 1,467 queries and lost 1,363, for a net gain of 104. Both methods missed 36,169 of 55,544 queries at rank one (65.12%). Across all ranks, learned improved 15,274 queries, worsened 14,324 and tied 25,946. Median rank stayed at 4 and mean rank improved from 45.004 to 44.244.

The observed gain is small relative to test-set uncertainty. A paired bootstrap using 20,000 resamples of the 2,151 test source IDs (seed 42) gave a 95% percentile interval of **−0.056 to +0.431 pp at R@1**. Each resample holds the two methods together and keeps all clips and captions from a sampled source together. The intervals for R@5 (−0.197 to +0.276 pp) and R@10 (−0.083 to +0.361 pp) also span zero. These intervals reflect test-sample variability with the trained checkpoints fixed. Training variability across seeds is unmeasured.

At R@1, learned pooling gained in 12 of 20 category IDs and lost in eight. The largest observed gain was category 16 (+1.189 pp, 122 gains and 80 losses across 3,532 queries). The largest observed drop was category 15 (−1.364 pp, 16 gains and 28 losses across 880 queries). These are descriptive subgroup results. [Category-level paired counts](../output/a3/msrvtt/m3_analysis/b16_category_top1.csv)

Fine-tuning B/16 mean pooling added 8.878 percentage points at R@1 relative to B/16 zero-shot at 16 frames. The B/16 learned system improved R@1 by 2.578 percentage points over tuned B/32 learned. That comparison includes differences in patch size, frame count and training recipe. It measures the change between the two complete systems.

## Qualitative support, conflict and error analysis

The examples below come from the two B/16 checkpoints in the fusion ablation. Both rank files were matched to all 55,544 audited captions by sentence ID, target clip and caption text. Each contact sheet shows the 16 uniformly sampled RGB frames for the annotated clip and each distinct top-ranked clip. Cases were purposefully selected from top-1 gains, top-1 losses, shared hits and shared misses to illustrate recurring types of evidence. Frequencies come from the full paired table.

| Case and caption | Annotated clip | Mean / learned target rank | What the RGB evidence shows |
| --- | --- | ---: | --- |
| Learned gain, 188401. A soccer player in pink shorts controls the ball on grass. | `video9182` | 4 / 1 | The target shows the pink shorts, ball and pitch in a soccer game. Mean pooling ranked `video7553` first, showing a child on grass. [Frames](../output/a3/msrvtt/m3_analysis/b16_examples/query_188401.jpg) |
| Learned gain, 162472. A woman stirs orange paste into tomato sauce in a skillet. | `video9945` | 4 / 1 | The target shows a utensil mixing a pale orange ingredient into red sauce. Mean pooling chose `video8910`, where sauce is spread on a pizza. [Frames](../output/a3/msrvtt/m3_analysis/b16_examples/query_162472.jpg) |
| Mean gain, 159812. A person makes a paper airplane. | `video8688` | 1 / 4 | The target shows paper being folded. Learned pooling chose `video9937`, which shows a completed paper plane held and flown. Both match the object, while the target shows the requested action. [Frames](../output/a3/msrvtt/m3_analysis/b16_examples/query_159812.jpg) |
| Mean gain, 172272. A cartoon girl breaks out of a trap. | `video9990` | 1 / 4 | A bound character appears free in the final sampled frames. Learned pooling chose `video9563`, another cartoon with characters in danger. The key escape evidence is late in the target clip. [Frames](../output/a3/msrvtt/m3_analysis/b16_examples/query_172272.jpg) |
| Shared hit, 189370. A woman in red whips egg whites. | `video9731` | 1 / 1 | The red clothing, eggs, bowl and mixer all support the caption and provide several cues for the match. [Frames](../output/a3/msrvtt/m3_analysis/b16_examples/query_189370.jpg) |
| Caption and clip conflict, 175997. A scene from a reality TV show. | `video7633` | 1,243 / 1,456 | The annotated clip shows a dermatology presentation. Both models retrieved studio entertainment `video7736`, which visually fits the query better; the exact television genre is still unverified. The metric counts both as misses. [Frames](../output/a3/msrvtt/m3_analysis/b16_examples/query_175997.jpg) |
| Shared miss with a brief action, 140461. A man catches a snake. | `video8078` | 14 / 12 | The target shows a man and later a snake beside a tape measure. The catch is unclear in the sampled frames. Both models retrieved `video8572`, which shows visible snake handling. [Frames](../output/a3/msrvtt/m3_analysis/b16_examples/query_140461.jpg) |
| Shared miss with generic and audio-related wording, 140201. A band performs a song. | `video7960` | 23 / 27 | The target and both first results (`video8713` and `video8755`) show musical-performance cues. The caption can describe several clips and gives no song identity that could distinguish them. [Frames](../output/a3/msrvtt/m3_analysis/b16_examples/query_140201.jpg) |

In the test set, 1,464 normalized caption strings occur across different clips, covering 5,440 of 55,544 queries (9.79%). This quantifies one source of ambiguity. The fraction of retrieval errors attributable to ambiguity is unknown. The six reviewed earlier B4/B9 examples remain available as supplementary task-level evidence. [Earlier examples](../output/a3/msrvtt/e2e/held_out_qualitative/examples.md)

## Compute cost

The B/16 run used an NVIDIA RTX A6000, PyTorch 2.9.1+cu126, CUDA 12.6, Python 3.12.10 and Transformers 4.57.6. The recorded profile selected physical batch 32, 16 frames per clip, four workers and activation checkpointing. Training used BF16 with TF32 enabled and evaluation used FP32. The mean arm trained 149,620,737 parameters and the learned arm added two. The evaluation uses cached RGB inputs and still encodes the gallery for each evaluation. The reported full evaluation times cover the complete caption set and gallery, including gallery encoding, and are not single-query latency measurements.

| B/16 configuration | Training wall time | Training peak allocated / reserved | Test peak reserved | Gallery encoding | Query encoding | Scoring | Full test |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean | 5,236.03 s | 10.55 / 11.31 GiB | 1.52 GiB | 129.55 s | 11.79 s | 0.379 s | 142.15 s |
| Learned | 5,252.43 s | 10.55 / 11.31 GiB | 1.61 GiB | 129.41 s | 11.45 s | 3.107 s | 144.59 s |

Learned pooling increased scoring time by about 8.2× and full-test time by about 1.7%. Repeated queries against precomputed gallery embeddings can have a different cost balance. The two B/16 training arms took about 2 h 55 min total, excluding profiling and test. All tested 16-frame candidates without activation checkpointing ran out of memory. The successful checkpointed 16-frame batch-32 profile processed 19.80 clips/s. The 8-frame batch-32 profile without checkpointing processed 46.80 clips/s. These measurements compare the tested settings, with the 16-frame setting chosen for fine-tuning. Separate B/32 recipe costs and checkpoint hashes are recorded in the [experiment log](../experiment_log.md).

## B/16 evidence and verification

The user-supplied VM archive was imported into `output/a3/msrvtt/m3_analysis/b16_evidence/`. It contains the run summary, hardware profile, paired ranks, and both arms' configs, epoch histories, test evaluations and per-caption ranks. Both configs match the six audited manifest hashes and the six source-file hashes from Git commit `a6c7760ccfadf9fd69aa7fffbf8de17a436cf20d`. Recomputed recall, median and mean ranks, all paired hit counts, and all rank-movement counts matched the archive. The checkpoint hashes match the earlier run summary. The archive contains evaluation evidence and metadata, with checkpoint binaries retained on the VM.

## Appendix · Retained category counts

| Category ID | Train clips | Validation clips | Test clips | Train pairs | Validation pairs | Test pairs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 482 | 25 | 226 | 8,806 | 457 | 4,144 |
| 1 | 157 | 16 | 79 | 2,853 | 294 | 1,435 |
| 2 | 308 | 24 | 141 | 5,601 | 443 | 2,540 |
| 3 | 713 | 71 | 324 | 13,120 | 1,294 | 5,983 |
| 4 | 331 | 24 | 137 | 6,177 | 447 | 2,593 |
| 5 | 183 | 17 | 74 | 3,461 | 323 | 1,392 |
| 6 | 205 | 17 | 77 | 3,798 | 313 | 1,417 |
| 7 | 676 | 42 | 301 | 12,432 | 792 | 5,617 |
| 8 | 211 | 10 | 122 | 3,865 | 185 | 2,221 |
| 9 | 525 | 46 | 244 | 9,712 | 850 | 4,513 |
| 10 | 374 | 29 | 173 | 6,806 | 537 | 3,149 |
| 11 | 172 | 16 | 75 | 3,299 | 299 | 1,442 |
| 12 | 225 | 21 | 139 | 4,236 | 396 | 2,652 |
| 13 | 414 | 28 | 170 | 7,642 | 511 | 3,153 |
| 14 | 360 | 27 | 171 | 6,631 | 495 | 3,150 |
| 15 | 104 | 8 | 47 | 1,944 | 150 | 880 |
| 16 | 430 | 28 | 185 | 8,182 | 522 | 3,532 |
| 17 | 212 | 20 | 110 | 3,967 | 377 | 2,060 |
| 18 | 324 | 17 | 137 | 6,118 | 324 | 2,591 |
| 19 | 106 | 11 | 58 | 1,933 | 201 | 1,080 |
