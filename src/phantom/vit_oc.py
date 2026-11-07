"""A minimal open_clip vision transformer for checkpoints whose layout the transformers CLIP model cannot hold
(Delta-CLIP ViT-H/14-336, Hugging Face zw123/delta_clip_h14_336: no pre-norm, average pooling over patch tokens,
final norm after pooling). Reads the open_clip state dict ('visual.*' keys) directly, so no extra library is needed.

  x -> conv1 (patch 14, no bias) -> [cls; patches] + positional -> (ln_pre if present) -> blocks -> pool -> ln_post -> proj
  pool = mean of the patch tokens ('avg') or the class token ('tok'); each block: x + attn(ln_1 x), x + mlp(ln_2 x),
  with optional layer scale (ls_1, ls_2); MLP = c_fc, GELU (QuickGELU if quick_gelu), c_proj.
"""
from __future__ import annotations


def build(sd: dict, heads: int, pool: str = "avg", quick_gelu: bool = False):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    v = {k[len("visual."):]: t for k, t in sd.items() if k.startswith("visual.")}
    width = v["conv1.weight"].shape[0]
    patch = v["conv1.weight"].shape[-1]
    n_layers = 1 + max(int(k.split(".")[2]) for k in v if k.startswith("transformer.resblocks."))

    class QuickGELU(nn.Module):
        def forward(self, x):
            return x * torch.sigmoid(1.702 * x)

    class Block(nn.Module):
        def __init__(self, i):
            super().__init__()
            p = f"transformer.resblocks.{i}."
            self.ln_1, self.ln_2 = nn.LayerNorm(width), nn.LayerNorm(width)
            self.in_proj = nn.Linear(width, 3 * width)
            self.out_proj = nn.Linear(width, width)
            hidden = v[p + "mlp.c_fc.weight"].shape[0]
            self.fc, self.proj = nn.Linear(width, hidden), nn.Linear(hidden, width)
            self.act = QuickGELU() if quick_gelu else nn.GELU()
            self.ls_1 = nn.Parameter(v[p + "ls_1.gamma"].clone()) if p + "ls_1.gamma" in v else None
            self.ls_2 = nn.Parameter(v[p + "ls_2.gamma"].clone()) if p + "ls_2.gamma" in v else None
            for mod, key in ((self.ln_1, "ln_1"), (self.ln_2, "ln_2"), (self.out_proj, "attn.out_proj"),
                             (self.fc, "mlp.c_fc"), (self.proj, "mlp.c_proj")):
                mod.weight.data.copy_(v[p + key + ".weight"])
                mod.bias.data.copy_(v[p + key + ".bias"])
            self.in_proj.weight.data.copy_(v[p + "attn.in_proj_weight"])
            self.in_proj.bias.data.copy_(v[p + "attn.in_proj_bias"])

        def attn(self, x):
            b, n, _ = x.shape
            q, k, vv = self.in_proj(x).view(b, n, 3, heads, width // heads).permute(2, 0, 3, 1, 4)
            o = F.scaled_dot_product_attention(q, k, vv)
            return self.out_proj(o.transpose(1, 2).reshape(b, n, width))

        def forward(self, x):
            a = self.attn(self.ln_1(x))
            x = x + (a * self.ls_1 if self.ls_1 is not None else a)
            m = self.proj(self.act(self.fc(self.ln_2(x))))
            return x + (m * self.ls_2 if self.ls_2 is not None else m)

    class ViT(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, width, patch, patch, bias=False)
            self.conv1.weight.data.copy_(v["conv1.weight"])
            self.class_embedding = nn.Parameter(v["class_embedding"].clone())
            self.positional_embedding = nn.Parameter(v["positional_embedding"].clone())
            self.ln_pre = None
            if "ln_pre.weight" in v:
                self.ln_pre = nn.LayerNorm(width)
                self.ln_pre.weight.data.copy_(v["ln_pre.weight"])
                self.ln_pre.bias.data.copy_(v["ln_pre.bias"])
            self.blocks = nn.ModuleList(Block(i) for i in range(n_layers))
            self.ln_post = nn.LayerNorm(width)
            self.ln_post.weight.data.copy_(v["ln_post.weight"])
            self.ln_post.bias.data.copy_(v["ln_post.bias"])
            self.proj = nn.Parameter(v["proj"].clone())
            self.pool, self.patch = pool, patch
            self.image_size = int(round((self.positional_embedding.shape[0] - 1) ** 0.5)) * patch

        def tokens(self, x):
            x = self.conv1(x).flatten(2).transpose(1, 2)
            cls = self.class_embedding.view(1, 1, -1).expand(x.shape[0], 1, -1)
            x = torch.cat([cls, x], 1) + self.positional_embedding
            if self.ln_pre is not None:
                x = self.ln_pre(x)
            for blk in self.blocks:
                x = blk(x)
            return x

        def forward(self, x):
            """Normalized pixels [N, 3, S, S] -> (pooled embedding [N, D], projected patch tokens [N, P, D])."""
            t = self.tokens(x)
            pooled = t[:, 1:].mean(1) if self.pool == "avg" else t[:, 0]
            return self.ln_post(pooled) @ self.proj, self.ln_post(t[:, 1:]) @ self.proj

    return ViT()


__all__ = ["build"]
