"""Adversarially robust CLIP vision encoders (FARE, Schlarmann et al. ICML 2024) as frozen frame encoders.

The public weights (Hugging Face chs20/fare2-clip and chs20/fare4-clip: ViT-L/14, QuickGELU, robust at 2/255 and 4/255
l_inf) are open_clip checkpoints. ``load`` converts their vision tower to a transformers
CLIPVisionModelWithProjection (same architecture as openai/clip-vit-large-patch14), so no extra library is needed.
``embed`` maps frames in [0, 1] to L2-normalized 768-d embeddings and is differentiable (resize to 224 with bicubic
antialiasing, OpenAI normalization), so gradient attacks see the true gradient. ``load("dclip")`` returns Delta-CLIP
ViT-H/14-336 (zw123/delta_clip_h14_336, arXiv 2501.09446; layout transformers cannot hold) built by phantom.vit_oc,
with its own preprocessing (336 x 336, bilinear, ImageNet normalization) and 1024-d embeddings.
"""
from __future__ import annotations

import os

from phantom import config

MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
REPOS = {"fare2": "chs20/fare2-clip", "fare4": "chs20/fare4-clip", "dclip": "zw123/delta_clip_h14_336"}
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)          # Delta-CLIP preprocessing


def _vision_config():
    from transformers import CLIPVisionConfig
    return CLIPVisionConfig(hidden_size=1024, intermediate_size=4096, num_hidden_layers=24, num_attention_heads=16,
                            image_size=224, patch_size=14, projection_dim=768, hidden_act="quick_gelu",
                            layer_norm_eps=1e-5)


def convert(sd: dict) -> dict:
    """open_clip ViT state dict (keys 'visual.*') -> CLIPVisionModelWithProjection state dict."""
    out, p = {}, "vision_model."
    v = {k[len("visual."):]: t for k, t in sd.items() if k.startswith("visual.")}
    out[p + "embeddings.patch_embedding.weight"] = v["conv1.weight"]
    out[p + "embeddings.class_embedding"] = v["class_embedding"]
    out[p + "embeddings.position_embedding.weight"] = v["positional_embedding"]
    for a, b in (("ln_pre", "pre_layrnorm"), ("ln_post", "post_layernorm")):
        out[p + f"{b}.weight"], out[p + f"{b}.bias"] = v[f"{a}.weight"], v[f"{a}.bias"]
    i = 0
    while f"transformer.resblocks.{i}.ln_1.weight" in v:
        s, d = f"transformer.resblocks.{i}.", p + f"encoder.layers.{i}."
        q, k, vv = v[s + "attn.in_proj_weight"].chunk(3, 0)
        qb, kb, vb = v[s + "attn.in_proj_bias"].chunk(3, 0)
        for n, w, bias in (("q_proj", q, qb), ("k_proj", k, kb), ("v_proj", vv, vb)):
            out[d + f"self_attn.{n}.weight"], out[d + f"self_attn.{n}.bias"] = w, bias
        out[d + "self_attn.out_proj.weight"] = v[s + "attn.out_proj.weight"]
        out[d + "self_attn.out_proj.bias"] = v[s + "attn.out_proj.bias"]
        for a, b in (("ln_1", "layer_norm1"), ("ln_2", "layer_norm2"), ("mlp.c_fc", "mlp.fc1"),
                     ("mlp.c_proj", "mlp.fc2")):
            out[d + f"{b}.weight"], out[d + f"{b}.bias"] = v[s + f"{a}.weight"], v[s + f"{a}.bias"]
        i += 1
    out["visual_projection.weight"] = v["proj"].t().contiguous()
    return out


def cache_dir() -> str:
    return os.path.join(config.data_dir(), "hf_cache")


def load(name: str = "fare4", device: str = "cpu"):
    """The frozen robust encoder (eval mode, no grad on parameters)."""
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import CLIPVisionModelWithProjection
    path = hf_hub_download(REPOS[name], "open_clip_pytorch_model.bin", cache_dir=cache_dir())
    sd = torch.load(path, map_location="cpu", weights_only=True)
    sd = sd.get("state_dict", sd)
    sd = {k[len("module."):] if k.startswith("module.") else k: t for k, t in sd.items()}
    if name == "dclip":                                   # ViT-H/14-336, average pooling: phantom.vit_oc
        from phantom import vit_oc
        model = vit_oc.build(sd, heads=16, pool="avg").eval().to(device)
        for q in model.parameters():
            q.requires_grad_(False)
        return model
    model = CLIPVisionModelWithProjection(_vision_config())
    missing, unexpected = model.load_state_dict(convert(sd), strict=False)
    missing = [m for m in missing if not m.endswith("position_ids")]
    if missing or unexpected:
        raise RuntimeError(f"FARE conversion mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    model.eval().to(device)
    for q in model.parameters():
        q.requires_grad_(False)
    return model


def load_openai(device: str = "cpu"):
    """OpenAI CLIP ViT-L/14 (the non-robust original FARE was fine-tuned from), for conversion checks and baselines."""
    from transformers import CLIPVisionModelWithProjection
    m = CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-large-patch14", cache_dir=cache_dir())
    m.eval().to(device)
    for q in m.parameters():
        q.requires_grad_(False)
    return m


def _is_oc(model) -> bool:
    return hasattr(model, "pool") and hasattr(model, "image_size")


def _oc_input(model, x01):
    import torch
    import torch.nn.functional as F
    s = model.image_size
    x = F.interpolate(x01, size=(s, s), mode="bilinear", antialias=True, align_corners=False).clamp(0, 1)
    m = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    sd = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - m) / sd


def embed(model, x01):
    """Frames [N, 3, H, W] in [0, 1] -> L2-normalized embeddings [N, D] (differentiable in x01)."""
    import torch
    import torch.nn.functional as F
    if _is_oc(model):
        e = model(_oc_input(model, x01))[0]
        return e / e.norm(dim=-1, keepdim=True)
    x = F.interpolate(x01, size=(224, 224), mode="bicubic", antialias=True, align_corners=False).clamp(0, 1)
    m = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    e = model(pixel_values=(x - m) / s).image_embeds
    return e / e.norm(dim=-1, keepdim=True)


def region_embed(model, x01, grid: int = 4):
    """Frames [N, 3, H, W] in [0, 1] -> (global [N, 768], regions [N, grid*grid, 768]), all L2-normalized and
    differentiable. Regions: the 256 patch tokens (16 x 16) pass through the same final norm and projection as the
    class token (so they live in the global embedding's space), then are averaged over a grid x grid layout."""
    import torch
    import torch.nn.functional as F
    if _is_oc(model):
        g, tok = model(_oc_input(model, x01))
    else:
        x = F.interpolate(x01, size=(224, 224), mode="bicubic", antialias=True, align_corners=False).clamp(0, 1)
        m = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
        s = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
        out = model(pixel_values=(x - m) / s)
        g = out.image_embeds
        tok = model.visual_projection(model.vision_model.post_layernorm(out.last_hidden_state[:, 1:]))  # [N, P, D]
    n, p, d = tok.shape
    side = int(round(p ** 0.5))
    tok = tok.view(n, side, side, d).permute(0, 3, 1, 2)
    reg = F.adaptive_avg_pool2d(tok, grid).flatten(2).transpose(1, 2)                                # [N, g*g, 768]
    return g / g.norm(dim=-1, keepdim=True), reg / reg.norm(dim=-1, keepdim=True)


__all__ = ["load", "load_openai", "embed", "region_embed", "convert", "REPOS", "MEAN", "STD"]
