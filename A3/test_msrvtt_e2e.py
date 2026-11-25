"""Unit checks for sampling, the multi-positive objective, and retrieval scoring."""

import math
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from .msrvtt_baselines import positive_ranks, retrieval_metrics
from .msrvtt_e2e import (
    RetrievalModel,
    multi_positive_infonce,
    multi_positive_loss,
    positive_mask,
)
from .msrvtt_e2e_data import (
    ClipBatches,
    cycle_caption_rows,
    sample_frames,
    stratified_frames,
)
from .msrvtt_e2e_eval import recall_metrics
from .train_msrvtt_e2e import build_model


class RetrievalTests(unittest.TestCase):
    def test_checkpoint_restore_skips_pretrained_video_weights(self):
        config = {"model": "video-only", "attention": "uniform", "feature_cache": None,
                  "mode": "full", "video_encoder": "resnet18", "projection": "linear",
                  "embedding_dim": 256, "cnn_blocks": 1, "text_layers": 2, "checkpointing": False}
        encoder = torch.nn.Identity()
        encoder.width = 512
        constructor = Mock(return_value=encoder)
        with patch.dict("A3.msrvtt_e2e.VIDEO_ENCODERS", resnet18=constructor):
            build_model(config, pretrained=False)
            constructor.assert_called_once_with(False, 224)
            build_model(config)
            constructor.assert_called_with(True, 224)

    def test_retrieval_metrics_at_submission_cutoffs(self):
        ranks = [1, 5, 10, 11]
        expected = {"queries": 4, "gallery_size": 11, "top_k_hits": {"1": 1, "5": 2, "10": 3},
                    "recall@1": 25.0, "recall@5": 50.0, "recall@10": 75.0, "median_rank": 7.5}
        self.assertEqual(retrieval_metrics(ranks, 11), expected)
        self.assertEqual(recall_metrics(ranks, 11), {**expected, "mean_rank": 6.75})

    def test_manually_computed_multi_positive_loss(self):
        scores = torch.tensor([[0.2, 0.1, 0.8, 0.4], [0.7, 0.9, -0.2, 0.3]], dtype=torch.float64,
                              requires_grad=True)
        video = torch.tensor([19, 7])
        text = torch.tensor([7, 7, 19, 7])
        mask = positive_mask(video, text)
        self.assertEqual(mask.tolist(), [[False, False, True, False], [True, True, False, True]])
        temperature = 0.5
        expected = []
        for logits, positives in ((scores.tolist(), mask.tolist()), (scores.T.tolist(), mask.T.tolist())):
            losses = []
            for row, matched in zip(logits, positives):
                weights = [math.exp(value / temperature) for value in row]
                losses.append(-sum(math.log(weight / sum(weights)) for weight, valid in zip(weights, matched)
                                   if valid) / sum(matched))
            expected.append(sum(losses) / len(losses))
        loss = multi_positive_loss(scores, mask, temperature)
        self.assertAlmostEqual(loss.item(), sum(expected) / 2, places=6)
        loss.backward()
        self.assertTrue(scores.grad.isfinite().all())
        column_order = [3, 1, 0, 2]
        torch.testing.assert_close(loss, multi_positive_loss(scores[:, column_order], mask[:, column_order], temperature))

    def test_single_positive_matches_bidirectional_cross_entropy(self):
        scores = torch.tensor([[0.3, -0.7], [0.9, 0.2]])
        diagonal = torch.eye(2, dtype=torch.bool)
        expected = (torch.nn.functional.cross_entropy(scores / 0.07, torch.arange(2)) +
                    torch.nn.functional.cross_entropy(scores.T / 0.07, torch.arange(2))) / 2
        torch.testing.assert_close(multi_positive_loss(scores, diagonal, 0.07), expected)

    def test_infonce_sums_positives_and_updates_temperature(self):
        scores = torch.tensor([[0.5, 0.0, 1.0], [0.5, 1.0, 0.0]], requires_grad=True)
        positive = positive_mask(torch.tensor([3, 4]), torch.tensor([3, 4, 3]))
        log_scale = torch.tensor(math.log(2), requires_grad=True)
        loss = multi_positive_infonce(scores, positive, log_scale.exp())
        prob_video = (scores.detach() * 2).softmax(1)
        prob_text = (scores.detach() * 2).softmax(0)
        expected = -0.5 * ((prob_video * positive).sum(1).log().mean() + (prob_text * positive).sum(0).log().mean())
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertTrue(scores.grad.isfinite().all())
        self.assertTrue(log_scale.grad.isfinite() and log_scale.grad != 0)

    def test_every_caption_and_clip_is_sampled(self):
        group = list(range(19))
        epochs = [cycle_caption_rows(group, epoch, 4) for epoch in range(5)]
        self.assertEqual(set().union(*epochs), set(group))
        self.assertTrue(all(len(set(rows)) == 4 for rows in epochs))
        self.assertEqual(cycle_caption_rows(group, 0, 0), group)
        sampler = ClipBatches(np.arange(17), 8, 42)
        batches = [[row for row, _ in batch] for batch in sampler]
        self.assertEqual(list(map(len, batches)), [8, 7, 2])
        self.assertEqual(set().union(*batches), set(range(17)))
        self.assertEqual(list(sampler), list(ClipBatches(np.arange(17), 8, 42)))

    def test_temporal_order_and_segments(self):
        for count in (8, 16):
            indices = sample_frames(39, count, segments=True)
            self.assertEqual(indices, tuple(sorted(set(indices))))
            self.assertEqual((indices[0], indices[-1], len(indices)), (0, 38, count))
            self.assertTrue(set(indices[:count // 2]).isdisjoint(indices[count // 2:]))

    def test_stratified_frames_are_repeatable_and_stay_in_their_segments(self):
        sample = stratified_frames(39, 8, np.random.default_rng([42, 0, 1]))
        self.assertEqual(sample, stratified_frames(39, 8, np.random.default_rng([42, 0, 1])))
        self.assertNotEqual(sample, stratified_frames(39, 8, np.random.default_rng([42, 1, 1])))
        edges = np.linspace(0, 39, 9, dtype=int)
        self.assertTrue(all(start <= frame < end for start, frame, end in zip(edges, sample, edges[1:])))

    def test_query_conditioning_uniform_ablation_and_chunking(self):
        torch.manual_seed(42)
        cfg = {"model": "attention", "attention": "learned", "feature_cache": "dummy", "mode": "frozen",
               "projection": "linear", "embedding_dim": 256, "frames": 8,
               "cnn_blocks": 1, "text_layers": 2, "checkpointing": False}
        learned = RetrievalModel(cfg)
        uniform = RetrievalModel({**cfg, "attention": "uniform"})
        gallery = torch.randn(5, 8, 256)
        queries = torch.nn.functional.normalize(torch.randn(3, 256), dim=-1)
        scores, weights = learned.score(gallery, queries, True)
        torch.testing.assert_close(weights.sum(-1), torch.ones(5, 3))
        self.assertFalse(torch.allclose(weights[:, 0], weights[:, 1]))
        torch.testing.assert_close(scores, torch.cat([learned.score(chunk, queries) for chunk in gallery.split(2)]))
        torch.testing.assert_close(weights[torch.tensor([0, 2, 4]), torch.arange(3)],
                                   learned.paired_frame_weights(gallery[[0, 2, 4]], queries))
        scores, weights = uniform.score(gallery, queries, True)
        torch.testing.assert_close(weights, torch.full((5, 3, 8), 1 / 8))
        torch.testing.assert_close(scores, torch.nn.functional.normalize(gallery.mean(1), dim=-1) @ queries.T)
        self.assertEqual(positive_ranks(torch.tensor([[0.6, 0.6, 0.1]]), torch.tensor([1])).item(), 2)


if __name__ == "__main__":
    unittest.main()
