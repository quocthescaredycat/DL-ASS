"""Full-gallery scoring on the original B0 query and gallery protocols."""

import time

import numpy as np
import torch

from .msrvtt_baselines import positive_ranks, retrieval_metrics
from .msrvtt_e2e_data import ClipBatches, make_loader


def move_inputs(batch, device):
    return {key: value.to(device, non_blocking=device.type == "cuda") if isinstance(value, torch.Tensor)
            else value for key, value in batch.items()}


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def recall_metrics(ranks, gallery_size):
    ranks = np.asarray(ranks)
    return {**retrieval_metrics(ranks, gallery_size), "mean_rank": float(ranks.mean())}


def build_gallery_loader(data, config, device):
    return make_loader(data, ClipBatches(np.arange(len(data)), config["eval_video_batch"], config["seed"], True),
                       0 if data.cached or data.task == "text-only" else config["workers"], device.type == "cuda")


@torch.inference_mode()
def evaluate(model, data, loader, config, device, examples=False):
    synchronize(device)
    started = time.perf_counter()
    model.eval()
    gallery_batches, first_segments = [], []
    amp = config.get("eval_amp", config["amp"]) and device.type == "cuda"
    for batch in loader:
        gpu = move_inputs(batch, device)
        with torch.autocast(device.type, enabled=amp, dtype=torch.float16):
            if data.task == "text-only":
                gallery_batches.append(model.encode_text(gpu))
            else:
                gpu["pixels"] = model.prepare_video(gpu)
                representations = model.encode_video(gpu)
                if data.task == "video-only":
                    first, last = representations
                    first_segments.append(first)
                    gallery_batches.append(last)
                else:
                    gallery_batches.append(representations)
    gallery = torch.cat(gallery_batches)
    segments = torch.cat(first_segments) if first_segments else None
    del gallery_batches, first_segments
    synchronize(device)
    gallery_seconds = time.perf_counter() - started

    query_rows = np.arange(len(data)) if segments is not None else data.query_rows()
    reciprocal_logsum = torch.full((len(gallery),), -torch.inf, device=device)
    use_infonce = config.get("multi_positive_infonce", False)
    matched_logsum = torch.full_like(reciprocal_logsum, -torch.inf) if use_infonce else None
    logit_scale = model.similarity_scale()
    temperature = 1 / float(logit_scale)
    match_sum = np.zeros(len(gallery), dtype=np.float64)
    match_count = np.zeros(len(gallery), dtype=np.int64)
    text_loss, query_seconds, scoring_seconds = 0.0, 0.0, 0.0
    all_ranks, ranked_rows = [], []
    for start in range(0, len(query_rows), config["eval_query_batch"]):
        begin = time.perf_counter()
        rows = query_rows[start:start + config["eval_query_batch"]]
        if segments is not None:
            queries = segments[start:start + len(rows)]
            target = rows
        else:
            with torch.autocast(device.type, enabled=amp, dtype=torch.float16):
                queries = model.encode_text(move_inputs(data.text_batch(rows), device))
            target = data.caption_clips[rows]
        synchronize(device)
        query_seconds += time.perf_counter() - begin
        begin = time.perf_counter()
        if model.attention and not model.uniform:
            scores = torch.cat([model.score(chunk, queries) for chunk in gallery.split(config["gallery_chunk"])], dim=0)
        else:
            scores = model.score(gallery, queries)
        columns = torch.from_numpy(target).to(device)
        logits = scores * logit_scale if use_infonce else scores / config["temperature"]
        matches = logits[columns, torch.arange(len(rows), device=device)]
        reciprocal_logsum = torch.logaddexp(reciprocal_logsum, logits.logsumexp(1))
        text_loss += (logits.logsumexp(0) - matches).sum().item()
        if use_infonce:
            positive = torch.arange(len(gallery), device=device)[:, None] == columns
            matched_logsum = torch.logaddexp(matched_logsum, logits.masked_fill(~positive, -torch.inf).logsumexp(1))
        else:
            np.add.at(match_sum, target, matches.cpu().numpy())
        np.add.at(match_count, target, 1)
        ranks = positive_ranks(scores.T, columns).cpu().numpy()
        all_ranks.extend(ranks.tolist())
        scoring_seconds += time.perf_counter() - begin
        if examples and segments is None:
            best_columns = torch.argsort(scores.T, dim=1, descending=True, stable=True)[:, :5].T.contiguous()
            best_scores = scores.gather(0, best_columns).T.cpu().tolist()
            weights = model.paired_frame_weights(gallery[columns], queries).cpu().tolist() if model.attention else [None] * len(rows)
            for row, rank, indices, values, match, frame_weights in zip(
                    rows, ranks, best_columns.T.cpu().tolist(), best_scores, matches.cpu().tolist(), weights):
                example = {
                    "sentence_id": int(data.sentence_ids[row]), "caption": data.captions[row]["caption"],
                    "video_id": data.clip_ids[data.caption_clips[row]], "rank": int(rank),
                    "target_score": match * temperature,
                    "top_five": [{"video_id": data.clip_ids[i], "similarity": value}
                                 for i, value in zip(indices, values)],
                }
                if frame_weights is not None:
                    example["target_frame_weights"] = frame_weights
                ranked_rows.append(example)
    if not np.all(match_count > 0):
        raise ValueError("Gallery item has no annotated query")
    if use_infonce:
        video_loss = (reciprocal_logsum - matched_logsum).mean().item()
    else:
        video_loss = (reciprocal_logsum.cpu().numpy() - match_sum / match_count).mean()
    result = recall_metrics(all_ranks, len(gallery))
    result.update({
        "loss": (float(video_loss) + text_loss / len(query_rows)) / 2,
        "video_to_query_loss": float(video_loss),
        "query_to_video_loss": text_loss / len(query_rows),
        "gallery_seconds": gallery_seconds,
        "query_encoding_seconds": query_seconds,
        "scoring_seconds": scoring_seconds,
        "wall_seconds": time.perf_counter() - started,
    })
    if use_infonce:
        result.update({"temperature": temperature, "logit_scale": float(logit_scale)})
    return result, ranked_rows
