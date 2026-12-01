"""Video retrieval with OpenAI CLIP encoders and projections."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .msrvtt_e2e import multi_positive_infonce, positive_mask

CLIP_MODEL = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
CLIP_WEIGHTS_SHA256 = "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f"
CLIP_TEXT_LIMIT = 77
CLIP_B16_MODEL = "openai/clip-vit-base-patch16"
CLIP_B16_REVISION = "57c216476eefef5ab752ec549e440a49ae4ae5f3"
CLIP_B16_WEIGHTS_SHA256 = "ec89c7b09c749a60aae3c9cd910516f24b58214a7df060b48962d14c469cfbf0"


class CLIPRetrieval(nn.Module):
    attention = False
    uniform = True

    def __init__(self, config, pretrained):
        super().__init__()
        from transformers import CLIPConfig, CLIPImageProcessor, CLIPModel

        self.frame_chunk = config["cnn_frame_chunk"]
        self.stage = config["mode"]
        self.uniform = config.get("clip_fusion", "mean") == "mean"
        self.attention = not self.uniform
        if self.attention:
            self.frame_gate = nn.Parameter(torch.zeros(()))
            self.frame_log_sharpness = nn.Parameter(torch.tensor(math.log(8.0)))
        source = config["clip_weights"]["path"]
        if config["clip_weights"]["model"] == CLIP_B16_MODEL:
            architecture = CLIPConfig.from_pretrained(source, local_files_only=True)
            if (architecture.vision_config.patch_size, architecture.vision_config.image_size,
                    architecture.projection_dim, architecture.text_config.max_position_embeddings) != (16, 224, 512, 77):
                raise ValueError("Unexpected ViT-B/16 CLIP architecture")
            if pretrained:
                self.clip = CLIPModel.from_pretrained(source, config=architecture, local_files_only=True,
                                                      attn_implementation="sdpa")
            else:
                architecture._attn_implementation = "sdpa"
                self.clip = CLIPModel(architecture)
        elif pretrained:
            self.clip = CLIPModel.from_pretrained(source, local_files_only=True)
        else:
            self.clip = CLIPModel(CLIPConfig.from_pretrained(source, local_files_only=True))
        if config["checkpointing"]:
            self.clip.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        processor = CLIPImageProcessor.from_pretrained(source, local_files_only=True)
        # The audited decoder produces 224x298 RGB, so CLIP's shortest-edge resize is a no-op.
        self.register_buffer("image_mean", torch.tensor(processor.image_mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("image_std", torch.tensor(processor.image_std).view(1, 3, 1, 1), persistent=False)

    @property
    def logit_scale(self):
        return self.clip.logit_scale

    def set_stage(self, stage):
        if stage != "full":
            raise ValueError("CLIP retrieval fine-tunes both encoders and both projections")

    def prepare_video(self, batch):
        rgb = batch["video"]
        if rgb.shape[2:] != (224, 298, 3):
            raise ValueError(f"Expected decoded 224x298 RGB frames, got {tuple(rgb.shape)}")
        pixels = rgb[:, :, :, 37:261, :].reshape(-1, 224, 224, 3).permute(0, 3, 1, 2)
        return ((pixels.float() / 255 - self.image_mean) / self.image_std).contiguous()

    def encode_video(self, batch):
        pixels = batch["pixels"]
        chunks = pixels.split(self.frame_chunk) if self.frame_chunk else (pixels,)
        features = torch.cat([self.clip.get_image_features(pixel_values=chunk) for chunk in chunks])
        frames = F.normalize(features.float(), dim=-1).reshape(*batch["video"].shape[:2], -1)
        return frames if self.attention else F.normalize(frames.mean(dim=1), dim=-1)

    def encode_text(self, batch):
        features = self.clip.get_text_features(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        return F.normalize(features.float(), dim=-1)

    def score(self, video, text):
        with torch.autocast(video.device.type, enabled=False):
            if self.attention:
                mean = F.normalize(video.mean(dim=1), dim=-1)
                baseline = (text.float() @ mean.T).T
                frame_scores = torch.einsum("vfd,qd->vqf", video, text.float())
                weights = self.frame_weights(frame_scores)
                centered = frame_scores - frame_scores.mean(dim=-1, keepdim=True)
                return baseline + self.frame_gate.tanh() * (weights * centered).sum(dim=-1)
            return (text.float() @ video.float().T).T

    def frame_weights(self, frame_scores):
        sharpness = self.frame_log_sharpness.clamp(0, math.log(64)).exp()
        return (frame_scores * sharpness).softmax(dim=-1)

    def paired_frame_weights(self, video, text):
        scores = (video * text[:, None, :]).sum(dim=-1)
        return self.frame_weights(scores)

    def forward(self, batch):
        video = self.encode_video(batch)
        text = self.encode_text(batch)
        return self.score(video, text), positive_mask(batch["video_rows"], batch["caption_clips"])

    def similarity_scale(self):
        return self.logit_scale.clamp(max=math.log(100)).exp()

    def retrieval_loss(self, scores, positives):
        return multi_positive_infonce(scores, positives, self.similarity_scale())

    def parameters_by_role(self):
        roles = {"cnn": list(self.clip.vision_model.parameters()),
                 "transformer": list(self.clip.text_model.parameters()),
                 "projection": [self.clip.visual_projection.weight, self.clip.text_projection.weight, self.logit_scale]}
        if self.attention:
            roles["fusion"] = [self.frame_gate, self.frame_log_sharpness]
        return roles

    def probes(self):
        vision, text = self.clip.vision_model, self.clip.text_model
        return {
            "vision_patch_embedding": vision.embeddings.patch_embedding.weight,
            "vision_first_block": vision.encoder.layers[0].self_attn.q_proj.weight,
            "vision_last_block": vision.encoder.layers[-1].mlp.fc2.weight,
            "text_token_embeddings": text.embeddings.token_embedding.weight,
            "text_first_block": text.encoder.layers[0].self_attn.q_proj.weight,
            "text_last_block": text.encoder.layers[-1].mlp.fc2.weight,
            "visual_projection": self.clip.visual_projection.weight,
            "text_projection": self.clip.text_projection.weight,
        }
