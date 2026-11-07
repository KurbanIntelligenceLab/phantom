"""A small CNN over soft block-matching features with interval bound propagation (IBP), for certified detection.

The input is a stack of softmotion channels over the T-1 frame pairs on the macroblock grid, ``[C * (T-1), G, G]``.
Every input entry comes with an interval that contains its value under any l_inf pixel perturbation of at most eps
gray levels (phantom.softmotion). Conv, ReLU, average pooling and linear layers map intervals exactly as in IBP (Gowal
et al.), so the lower end of the output interval is a certified lower bound of the logit: a generated clip whose lower
bound clears the threshold is detected under every attack of that budget. No batch norm (it would couple the bounds
across a batch); inputs are standardized by fixed training statistics instead.
"""
from __future__ import annotations


def net(c_in: int, width: int = 64):
    import torch.nn as nn
    return nn.Sequential(
        nn.Conv2d(c_in, width, 3, padding=1), nn.ReLU(),
        nn.Conv2d(width, width, 3, padding=1, stride=2), nn.ReLU(),
        nn.Conv2d(width, 2 * width, 3, padding=1, stride=2), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(2 * width, 1))


def linear(c_in: int):
    """Spatial mean of every input channel, then one linear layer: its interval bounds are exact (no IBP looseness)."""
    import torch.nn as nn
    return nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c_in, 1))


def ibp(model, lo, hi):
    """Propagate the input box [lo, hi] through ``model`` (the layers of ``net``); returns (lower, upper) of the
    output."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    mu, r = (hi + lo) / 2, (hi - lo) / 2
    for layer in model:
        if isinstance(layer, nn.Conv2d):
            mu = layer(mu)
            r = F.conv2d(r, layer.weight.abs(), None, layer.stride, layer.padding, layer.dilation, layer.groups)
        elif isinstance(layer, nn.Linear):
            mu, r = layer(mu), F.linear(r, layer.weight.abs())
        elif isinstance(layer, nn.ReLU):
            l, u = torch.relu(mu - r), torch.relu(mu + r)
            mu, r = (u + l) / 2, (u - l) / 2
        elif isinstance(layer, (nn.AdaptiveAvgPool2d, nn.Flatten)):
            mu, r = layer(mu), layer(r)
        else:
            raise TypeError(f"no IBP rule for {type(layer).__name__}")
    return mu - r, mu + r


def perframe(c: int, t1: int):
    """MV-MobileNet's per-frame MobileNetV3-small (no pretrained weights) on c channels: input [B, c*t1, G, G]
    (channel-major, as ``net``), each frame upsampled to 224 x 224, frame logits averaged -> [B, 1]."""
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision.models import mobilenet_v3_small

    class PerFrame(nn.Module):
        def __init__(self):
            super().__init__()
            m = mobilenet_v3_small(weights=None)
            first = m.features[0][0]
            m.features[0][0] = nn.Conv2d(c, first.out_channels, kernel_size=first.kernel_size, stride=first.stride,
                                         padding=first.padding, bias=False)
            m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 1)
            self.m = m

        def forward(self, x):
            b, _, g, _ = x.shape
            f = x.view(b, c, t1, g, g).permute(0, 2, 1, 3, 4).reshape(b * t1, c, g, g)
            f = F.interpolate(f, size=(224, 224), mode="bilinear", align_corners=False)
            return self.m(f).view(b, t1).mean(1, keepdim=True)

    return PerFrame()


def groups(variant: str):
    """The softmotion value channels a variant reads, at both scales, with their kind (cost, soft, hard):
    hard = codec-like argmin dx, dy and min cost; soft2 / soft8 = soft dx, dy and soft-min cost at tau 2 / 8;
    cost = min cost and both soft-min costs (no displacement)."""
    out = []
    for s in ("full", "half"):
        if variant == "hard":
            out += [(f"{s}_hard_dx", "hard"), (f"{s}_hard_dy", "hard"), (f"{s}_hard_cost", "cost")]
        elif variant == "cost":
            out += [(f"{s}_hard_cost", "cost"), (f"{s}_t2_cost", "cost"), (f"{s}_t8_cost", "cost")]
        else:
            t = variant[4:]
            out += [(f"{s}_t{t}_dx", "soft"), (f"{s}_t{t}_dy", "soft"), (f"{s}_t{t}_cost", "cost")]
    return out


__all__ = ["net", "linear", "ibp", "perframe", "groups"]
