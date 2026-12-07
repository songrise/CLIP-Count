"""Frozen SigLIP 2 encoders with optional CLIP-Count prompt tuning."""
import math

import torch
from torch import nn
from torchvision import transforms

MODEL_ID = "google/siglip2-base-patch16-224"
MODEL_REVISION = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"
SIGLIP2_CHECKPOINTS = {
    "base-224": (MODEL_ID, MODEL_REVISION),
    "base-256": ("google/siglip2-base-patch16-256", "3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab"),
    "large-256": ("google/siglip2-large-patch16-256", "787800c8990e6f058423089178e718139608408c"),
}


class FrozenSigLIP2(nn.Module):
    def __init__(
        self, cache_dir=None, vpt_width=0, vpt_depth=0, coop_width=0, vision_feature_layer=None,
        size="base-224",
    ):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.size = size
        self.model_id, self.revision = SIGLIP2_CHECKPOINTS[size]
        options = {"revision": self.revision, "cache_dir": cache_dir}
        self.encoder = AutoModel.from_pretrained(self.model_id, **options)
        self.encoder.requires_grad_(False).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, **options)
        vision = self.encoder.config.vision_config
        text = self.encoder.config.text_config
        last_layer = vision.num_hidden_layers
        self.vision_feature_layer = last_layer if vision_feature_layer is None else vision_feature_layer
        if not 1 <= self.vision_feature_layer <= last_layer:
            raise ValueError(f"Vision feature layer must be between 1 and {last_layer}")
        self.text_length = text.max_position_embeddings
        self.patch_grid = vision.image_size // vision.patch_size
        self.preprocess = transforms.Compose([
            transforms.Resize((vision.image_size, vision.image_size), antialias=True),
            transforms.Normalize((0.5,) * 3, (0.5,) * 3),
        ])

        self.visual_prompt = None
        if vpt_width:
            if not 0 < vpt_depth < vision.num_hidden_layers:
                raise ValueError("VPT depth must be between 1 and the number of vision layers minus 1")
            self.visual_prompt = nn.Parameter(torch.empty(vpt_depth, vpt_width, vision.hidden_size))
            bound = math.sqrt(6 / (3 * vision.patch_size ** 2 + vision.hidden_size))
            nn.init.uniform_(self.visual_prompt, -bound, bound)
            self.vpt_proj = nn.Linear(vision.hidden_size, vision.hidden_size)
            nn.init.kaiming_normal_(self.vpt_proj.weight, mode="fan_out")
            self.vpt_norm = nn.LayerNorm(vision.hidden_size, eps=1e-6)
            self.vpt_dropout = nn.Dropout(0.1)

        self.learnable_context = None
        if coop_width:
            if not 0 < coop_width < self.text_length - 1:
                raise ValueError("CoOp width must leave room for category tokens and EOS")
            self.learnable_context = nn.Parameter(torch.empty(coop_width, text.hidden_size))
            nn.init.normal_(self.learnable_context, std=0.02)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def encode_text(self, prompts, device):
        labels = [prompt.lower() for prompt in prompts]
        unique_prompts = list(dict.fromkeys(labels))
        prompt_index = {prompt: i for i, prompt in enumerate(unique_prompts)}
        width = 0 if self.learnable_context is None else self.learnable_context.shape[0]
        tokens = self.tokenizer(
            unique_prompts, padding="max_length", max_length=self.text_length - width,
            truncation=True, return_tensors="pt",
        ).to(device)
        if self.learnable_context is None:
            with torch.no_grad():
                embeddings = self.encoder.text_model(**tokens).pooler_output
        else:
            embeddings = self._text_with_context(tokens)
        return embeddings[[prompt_index[prompt] for prompt in labels]].unsqueeze(1).float()

    def _text_with_context(self, tokens):
        from transformers.modeling_attn_mask_utils import _prepare_4d_attention_mask

        text = self.encoder.text_model
        words = text.embeddings.token_embedding(tokens.input_ids)
        context = self.learnable_context.to(words.dtype).expand(len(words), -1, -1)
        # The pinned tokenizer begins with category tokens. Keep its trailing
        # EOS/padding positions and let the frozen text head pool the last slot.
        hidden = text.embeddings(inputs_embeds=torch.cat((context, words), dim=1))
        mask = tokens.get("attention_mask")
        if mask is not None:
            mask = torch.cat((mask.new_ones(context.shape[:2]), mask), dim=1)
            mask = _prepare_4d_attention_mask(mask, hidden.dtype)
        encoded = text.encoder(inputs_embeds=hidden, attention_mask=mask).last_hidden_state
        return text.head(text.final_layer_norm(encoded[:, -1]))

    def encode_image(self, images):
        pixels = self.preprocess(images).to(self.encoder.dtype)
        vision = self.encoder.vision_model
        if self.visual_prompt is None:
            intermediate = self.vision_feature_layer != len(vision.encoder.layers)
            with torch.no_grad():
                output = vision(pixel_values=pixels, output_hidden_states=intermediate)
                patches = output.last_hidden_state
                if intermediate:
                    patches = vision.post_layernorm(output.hidden_states[self.vision_feature_layer])
            return output.pooler_output.unsqueeze(1).float(), patches.float()

        hidden = vision.embeddings(pixels)
        depth, width, _ = self.visual_prompt.shape
        for layer_index, layer in enumerate(vision.encoder.layers):
            if layer_index <= depth:
                if layer_index:
                    hidden = hidden[:, width:]
                if layer_index < depth:
                    # Match CLIP-Count's deep prompt replacement order.
                    prompt = self.vpt_proj(self.visual_prompt[max(0, layer_index - 1)])
                    prompt = self.vpt_dropout(prompt.expand(len(hidden), -1, -1))
                    hidden = torch.cat((prompt, hidden), dim=1)
            hidden = layer(hidden, attention_mask=None)[0]
            if layer_index + 1 == self.vision_feature_layer:
                patches = hidden[:, width:] if layer_index < depth else hidden
        # Preserve the pretrained pooler's input convention and CLIP-Count's
        # trainable VPT normalization on the dense branch.
        with torch.no_grad():
            pooled = vision.head(vision.post_layernorm(hidden))
        patches = self.vpt_norm(patches)
        return pooled.unsqueeze(1).float(), patches.float()
