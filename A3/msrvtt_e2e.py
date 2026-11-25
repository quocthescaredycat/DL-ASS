"""Differentiable video and text encoders and ID-aligned retrieval objectives."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .extract_msrvtt_features import TEXT_DIM, TEXT_MODEL, TEXT_REVISION, VIDEO_DIM


def positive_mask(video_ids, caption_video_ids):
    return video_ids[:, None] == caption_video_ids[None, :]


def multi_positive_loss(scores, positives, temperature):
    """Bidirectional cross-entropy with a uniform distribution over each query's positives."""
    logits = scores.float() / temperature
    matched = logits.masked_fill(~positives, 0)
    video_loss = (logits.logsumexp(1) - matched.sum(1) / positives.sum(1)).mean()
    text_loss = (logits.logsumexp(0) - matched.sum(0) / positives.sum(0)).mean()
    return (video_loss + text_loss) * 0.5


def multi_positive_infonce(scores, positives, logit_scale):
    logits = scores.float() * logit_scale
    matched = logits.masked_fill(~positives, -torch.inf)
    return ((logits.logsumexp(1) - matched.logsumexp(1)).mean()
            + (logits.logsumexp(0) - matched.logsumexp(0)).mean()) * 0.5


class ResNet18Frames(nn.Module):
    width = VIDEO_DIM

    def __init__(self, pretrained, image_size):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        weights = ResNet18_Weights.IMAGENET1K_V1
        self.net = resnet18(weights=weights if pretrained else None).to(memory_format=torch.channels_last)
        self.net.fc = nn.Identity()
        self.transforms = weights.transforms(crop_size=image_size, resize_size=round(image_size * 256 / 224))

    def prepare(self, rgb, augmented=False):
        # Torchvision's official ImageNet weights transform uses resize, center crop and normalization.
        batch, frames, height, width, channels = rgb.shape
        pixels = rgb.reshape(batch * frames, height, width, channels).permute(0, 3, 1, 2)
        if augmented:
            from torchvision.transforms import functional as image_ops

            pixels = image_ops.normalize(pixels.float().div_(255), self.transforms.mean, self.transforms.std, inplace=True)
        else:
            pixels = self.transforms(pixels)
        return pixels.contiguous(memory_format=torch.channels_last)

    def forward(self, pixels, frames, checkpointing, frame_chunk):
        chunks = pixels.split(frame_chunk) if frame_chunk else (pixels,)
        features = [checkpoint(self.net, chunk, use_reentrant=False) if checkpointing else self.net(chunk)
                    for chunk in chunks]
        return torch.cat(features, dim=0).reshape(-1, frames, self.width)

    def partial_modules(self, count):
        return [self.net.layer1, self.net.layer2, self.net.layer3, self.net.layer4][-count:]

    def probes(self):
        return {
            "cnn_stem": self.net.conv1.weight,
            "cnn_middle": self.net.layer2[0].conv1.weight,
            "cnn_final": self.net.layer4[-1].conv2.weight,
        }


class MiniLMText(nn.Module):
    def __init__(self, pretrained, checkpointing):
        super().__init__()
        from transformers import AutoConfig, AutoModel

        if pretrained:
            self.net = AutoModel.from_pretrained(TEXT_MODEL, revision=TEXT_REVISION, use_safetensors=True,
                                                 add_pooling_layer=False)
        else:
            config = AutoConfig.from_pretrained(TEXT_MODEL, revision=TEXT_REVISION)
            self.net = AutoModel.from_config(config, add_pooling_layer=False)
        self.width = self.net.config.hidden_size
        if checkpointing:
            self.net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def forward(self, ids, mask):
        hidden = self.net(input_ids=ids, attention_mask=mask).last_hidden_state.float()
        token_mask = mask.unsqueeze(-1)
        pooled = (hidden * token_mask).sum(dim=1) / token_mask.sum(dim=1).clamp_min(1)
        return F.normalize(pooled, dim=-1)

    def partial_modules(self, count):
        return list(self.net.encoder.layer)[-count:]

    def probes(self):
        return {
            "text_token_embeddings": self.net.embeddings.word_embeddings.weight,
            "text_early": self.net.encoder.layer[0].attention.self.query.weight,
            "text_final": self.net.encoder.layer[-1].output.dense.weight,
        }


VIDEO_ENCODERS = {"resnet18": ResNet18Frames}
TEXT_ENCODERS = {"minilm": MiniLMText}


def projection(width, config):
    dim = config["embedding_dim"]
    if config["projection"] == "linear":
        return nn.Linear(width, dim)
    hidden = config["hidden_dim"]
    return nn.Sequential(nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.GELU(),
                         nn.Dropout(config["dropout"]), nn.Linear(hidden, dim))


class RetrievalModel(nn.Module):
    def __init__(self, config, *, pretrained=True):
        super().__init__()
        self.config = config
        self.task = config["model"]
        self.attention = self.task == "attention"
        self.uniform = config["attention"] == "uniform"
        self.cached = bool(config["feature_cache"])
        self.video_encoder = self.text_encoder = self.visual_head = self.text_head = None
        pretrained = pretrained and config["mode"] != "scratch"
        if self.task != "text-only":
            if not self.cached:
                self.video_encoder = VIDEO_ENCODERS[config["video_encoder"]](pretrained, config.get("image_size", 224))
            self.visual_head = projection(self.video_encoder.width if self.video_encoder else VIDEO_DIM, config)
        if self.task != "video-only":
            if not self.cached:
                self.text_encoder = TEXT_ENCODERS[config["text_encoder"]](pretrained, config["checkpointing"])
            self.text_head = projection(self.text_encoder.width if self.text_encoder else TEXT_DIM, config)
        if self.attention and not self.uniform:
            dimension = config["embedding_dim"]
            attention_dim = min(dimension, 64)
            self.frame_key = nn.Linear(dimension, attention_dim, bias=False)
            self.text_key = nn.Linear(dimension, attention_dim, bias=False)
            self.temporal_position = nn.Parameter(torch.empty(config["frames"], attention_dim))
            nn.init.normal_(self.temporal_position, std=0.02)
        self.logit_scale = None
        if config.get("learnable_temperature"):
            self.logit_scale = nn.Parameter(torch.tensor(-math.log(config["temperature"]), dtype=torch.float32))
        self.stage = config["mode"]
        self.set_stage(self.stage)

    def set_stage(self, stage):
        self.stage = stage
        for encoder, count in ((self.video_encoder, self.config["cnn_blocks"]),
                               (self.text_encoder, self.config["text_layers"])):
            if encoder is not None:
                encoder.requires_grad_(stage in {"full", "scratch"})
                if stage == "partial":
                    for module in encoder.partial_modules(count):
                        module.requires_grad_(True)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if mode and self.stage in {"frozen", "partial"}:
            for encoder, count in ((self.video_encoder, self.config["cnn_blocks"]),
                                   (self.text_encoder, self.config["text_layers"])):
                if encoder is not None:
                    encoder.eval()
                    if self.stage == "partial":
                        for module in encoder.partial_modules(count):
                            module.train()
        if mode and self.video_encoder is not None and (self.config["checkpointing"] or
                                                        self.config.get("freeze_bn_stats", False)):
            # Checkpoint recomputation must not advance running statistics a second time.
            for module in self.video_encoder.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
        return self

    def prepare_video(self, batch):
        if self.video_encoder is not None:
            return self.video_encoder.prepare(batch["video"], augmented=self.training and self.config.get("clip_augmentation"))
        return None

    def encode_video(self, batch):
        if self.cached:
            frames = batch["video"]
        else:
            pixels = batch["pixels"]
            amp_cnn = self.config.get("amp_cnn", False) and torch.is_autocast_enabled(pixels.device.type)
            with torch.autocast(pixels.device.type, dtype=torch.float16, enabled=amp_cnn):
                frames = self.video_encoder(
                    pixels, batch["video"].shape[1],
                    self.training and self.config["checkpointing"] and self.stage != "frozen",
                    self.config.get("cnn_frame_chunk", 0))
        if self.task == "video-only":
            midpoint = frames.shape[1] // 2
            first = F.normalize(self.visual_head(frames[:, :midpoint].mean(1)).float(), dim=-1)
            last = F.normalize(self.visual_head(frames[:, midpoint:].mean(1)).float(), dim=-1)
            return first, last
        if self.attention:
            return self.visual_head(frames).float()
        return F.normalize(self.visual_head(frames.mean(1)).float(), dim=-1)

    def encode_text(self, batch):
        features = (batch["text_features"] if self.cached else
                    self.text_encoder(batch["input_ids"], batch["attention_mask"]))
        return F.normalize(self.text_head(features).float(), dim=-1)

    def score(self, video, text, return_weights=False):
        """Return [gallery, query] similarities, including query-dependent aggregation for attention."""
        if not self.attention:
            return (video @ text.T).float()
        if self.uniform:
            scores = (F.normalize(video.mean(1), dim=-1) @ text.T).float()
            if return_weights:
                weights = video.new_full((len(video), len(text), video.shape[1]), 1 / video.shape[1])
                return scores, weights
            return scores
        keys = self.frame_key(video) + self.temporal_position
        queries = self.text_key(text)
        logits = torch.einsum("vfd,cd->vcf", keys, queries) / math.sqrt(keys.shape[-1])
        weights = logits.float().softmax(dim=-1)
        context = torch.bmm(weights.to(video.dtype), video)
        context = F.normalize(context.float(), dim=-1)
        scores = torch.einsum("vcd,cd->vc", context, text).float()
        return (scores, weights) if return_weights else scores

    def paired_frame_weights(self, video, text):
        if self.uniform:
            return video.new_full(video.shape[:2], 1 / video.shape[1])
        keys = self.frame_key(video) + self.temporal_position
        query = self.text_key(text)
        return (torch.einsum("cfd,cd->cf", keys, query) / math.sqrt(keys.shape[-1])).float().softmax(-1)

    def forward(self, batch):
        video_ids = batch["video_rows"]
        if self.task == "video-only":
            query, gallery = self.encode_video(batch)
            return self.score(gallery, query), positive_mask(video_ids, video_ids)
        text = self.encode_text(batch)
        if self.task == "text-only":
            canonical = batch["canonical"]
            return self.score(text[canonical], text[~canonical]), positive_mask(
                batch["caption_clips"][canonical], batch["caption_clips"][~canonical])
        video = self.encode_video(batch)
        if self.config.get("multi_positive_infonce"):
            with torch.autocast(video.device.type, enabled=False):
                scores = self.score(video.float(), text.float())
        else:
            scores = self.score(video, text)
        return scores, positive_mask(video_ids, batch["caption_clips"])

    def similarity_scale(self):
        if self.logit_scale is None:
            return 1 / self.config["temperature"]
        return self.logit_scale.clamp(max=math.log(100)).exp()

    def retrieval_loss(self, scores, positives):
        if self.config.get("multi_positive_infonce"):
            return multi_positive_infonce(scores, positives, self.similarity_scale())
        return multi_positive_loss(scores, positives, self.config["temperature"])

    def parameters_by_role(self):
        roles = {"cnn": [], "transformer": [], "projection": []}
        for name, parameter in self.named_parameters():
            role = "projection"
            if name.startswith("video_encoder."):
                role = "cnn"
            elif name.startswith("text_encoder."):
                role = "transformer"
            roles[role].append(parameter)
        return roles

    def probes(self):
        parameters = {}
        if self.video_encoder is not None:
            parameters.update(self.video_encoder.probes())
        if self.text_encoder is not None:
            parameters.update(self.text_encoder.probes())
        for name, head in (("visual_projection", self.visual_head), ("text_projection", self.text_head)):
            if head is not None:
                parameters[name] = next(head.parameters())
        if self.attention and not self.uniform:
            parameters["temporal_position"] = self.temporal_position
        return parameters
