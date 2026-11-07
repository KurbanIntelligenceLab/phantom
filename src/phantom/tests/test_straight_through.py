"""Standard BPDA (straight-through mode of the domain-changing pipelines; surrogates.attach_straight_through).

On tiny clips with stub readouts, stub proxies and a stub realized field (no models, no weights): the forward value
is the readout of the REALIZED field of the 8-bit iterate, and the gradient is the proxy's Jacobian applied to the
readout's gradient taken AT that realized field, for MV-CNN, MV-MobileNet (masks from the iterate's own bitstream),
STREAM-MV and Codec-MV (its 13 statistics computed on the straight-through field). The plain surrogate path stays as
it was, and tiny real encodes check the codec end of the MV-CNN and Codec-MV paths.
"""
from __future__ import annotations

import importlib.util
import os

import numpy as np
import torch
import torch.nn.functional as F

from phantom import clips, config, mvcnn, mvmobile, pipelines, stream, surrogates, temporalspec
from phantom.attacks import Target
from phantom.readout import Readout

T, S = 4, 64                                   # 4 frames of 64 x 64: a 4 x 4 macroblock grid
G = S // config.MB


def _clip(seed=0, t=T, s=S):
    return np.random.default_rng(seed).integers(0, 256, size=(t, s, s, 3), dtype=np.uint8)


def _iterate(u8, seed=0):
    """The float iterate u8 + sub-level noise: realizes (rounds) back to u8."""
    gen = torch.Generator().manual_seed(seed)
    return clips.to_tensor(u8) + (torch.rand(clips.to_tensor(u8).shape, generator=gen) - 0.5) * (0.8 / 255)


def _field(u8):
    """Stub of codec.motion_field: an int64 [T, G, G, 5] field set by block means (frame 0 intra, block (0, 0) without
    a vector, past references where the blue mean is at most 128 and future ones above)."""
    t = len(u8)
    m = u8.reshape(t, G, config.MB, G, config.MB, 3).astype(np.float64).mean((2, 4))
    yy, xx = (np.mgrid[0:G, 0:G] * config.MB + config.MB // 2).astype(np.int64)
    mv = np.zeros((t, G, G, 5), np.int64)
    for k in range(1, t):
        dx, dy = (m[k, ..., 0] // 16).astype(np.int64) - 8, (m[k, ..., 1] // 32).astype(np.int64) - 4
        mv[k] = np.stack([np.where(m[k, ..., 2] > 128, 1, -1), xx, yy, xx - dx, yy - dy], -1)
        mv[k, 0, 0] = 0
    return mv


class _Proxy:
    """A smooth stand-in for S3: block-pooled colour channels, so autograd knows its Jacobian."""

    def displacements(self, clip):
        p = F.avg_pool2d(clip.float(), config.MB)                  # [T, 3, G, G]
        return 12.0 * p[:, 0] - 5.0 + p[:, 2], 6.0 * p[:, 1] ** 2 - 2.0


def _quadratic(shape, seed):
    """A stub readout whose gradient depends on where it is taken: (sum over cells of z * w, per channel) ** 2."""
    w = torch.from_numpy(np.random.default_rng(seed).normal(size=shape)).float()
    return w, lambda z: ((z * w).sum((-2, -1)) ** 2).sum(-1, keepdim=True)


def _grad_through_proxy(fn, x, g):
    """J^T g: the Jacobian of the proxy map fn at x applied to the readout gradient(s) g."""
    xx = x.clone().requires_grad_(True)
    out = fn(xx)
    out = out if isinstance(out, tuple) else (out,)
    (gx,) = torch.autograd.grad(sum((o * gi).sum() for o, gi in zip(out, g)), xx)
    return gx


def _mvcnn(t=T, seed=0):
    pipe = pipelines.MVCNN(device="cpu")
    pipe.model = _quadratic((2 * t, G, G), seed)[1]
    return pipe


def test_mv_cnn_forward_is_realized_and_gradient_is_the_proxy_at_the_realized_field():
    pipe, proxy, calls = _mvcnn(), _Proxy(), []
    pipe.prepare = lambda u8: calls.append(1) or _field(u8)
    u8 = _clip(1)
    pipe.attach_surrogate(proxy)
    pipe.set_straight_through(True)
    x = _iterate(_clip(2), seed=3)                           # an iterate away from the clean clip
    target = Target(pipe, Readout.identity(), 0.0, u8)
    with torch.no_grad():                                      # (a) value: the readout of the realized field
        value = float(target.differentiable_score(x[None])[0])
    assert value == float(pipe.from_prepared(_field(clips.realize(x)))[0])
    got = target.grad(x)
    assert len(calls) == 1, "APGD's loss and gradient at one iterate share one realized encode"
    rdx, rdy = (torch.as_tensor(v, dtype=torch.float32).requires_grad_(True)
                for v in temporalspec.displacements(_field(clips.realize(x))))
    g = torch.autograd.grad(pipe.model(mvcnn.stack(rdx, rdy)[None]).sum(), (rdx, rdy))
    want = _grad_through_proxy(proxy.displacements, x, g)     # (b) J_proxy^T grad readout(realized)
    assert torch.allclose(got, want, rtol=1e-4, atol=1e-6), float((got - want).abs().max())
    pipe.set_straight_through(False)
    plain = target.grad(x)                                     # the readout's gradient at the proxy's own field
    assert (plain - want).abs().max() > 1e-3 * want.abs().max(), "the stub readout must tell the two apart"


def test_mv_mobile_splits_by_the_iterates_own_bitstream():
    pipe, proxy = pipelines.MVMobile(device="cpu"), _Proxy()
    w = torch.from_numpy(np.random.default_rng(4).normal(size=(6, 4, 4))).float()
    pipe.model = lambda z: ((F.avg_pool2d(z, mvmobile.SIZE // 4) * w).sum((1, 2, 3)) ** 2)[:, None]
    pipe.stats, pipe.prepare = (0.5, 3.0, -0.2, 2.0), _field
    u8 = _clip(5)
    pipe.attach_surrogate(proxy)
    pipe.set_clean(_field(u8))
    pipe.set_straight_through(True)
    it = u8.copy()
    it[1:, :S // 2, :S // 2, 2] = 255 - it[1:, :S // 2, :S // 2, 2]   # flips past/future in a quadrant
    x = _iterate(it, seed=6)
    mv = _field(clips.realize(x))
    past, fut = mvmobile.structure(mv)
    assert (past != mvmobile.structure(_field(u8))[0]).any()
    target = Target(pipe, Readout.identity(), 0.0, u8)
    with torch.no_grad():
        value = float(target.differentiable_score(x[None])[0])
    assert value == float(pipe.from_prepared(mv)[0])
    rdx, rdy = (torch.as_tensor(v, dtype=torch.float32).requires_grad_(True) for v in temporalspec.displacements(mv))
    logit = mvmobile.clip_logit(pipe.model, mvmobile.channels(rdx, rdy, past, fut, pipe.stats)[None])
    g = torch.autograd.grad(logit.sum(), (rdx, rdy))
    want = _grad_through_proxy(proxy.displacements, x, g)
    got = target.grad(x)
    assert torch.allclose(got, want, rtol=1e-4, atol=1e-6), float((got - want).abs().max())


class _StreamProxy:
    """A stand-in for StreamFlowProxy: the [8, 2, 224, 224] model input from 8 x 8 block means, nearest-upsampled to
    the loader's scale and center-cropped as the proxies do."""

    def stream_mv(self, clip):
        p = F.avg_pool2d(clip[stream.test_positions(clip.shape[0])].float(), 8)
        d = torch.stack([0.8 * p[:, 0] - 0.3, p[:, 1] ** 2 - 0.2], 1)
        u = F.interpolate(d, size=(stream.SCALE, stream.SCALE), mode="nearest")
        lo = (stream.SCALE - stream.CROP) // 2
        return u[..., lo:lo + stream.CROP, lo:lo + stream.CROP]


def _rep(u8):
    """Stub of stream.realize: uint8 accumulated-MV maps [8, 256, 256, 2] of the 8 test frames from block means."""
    frames = stream.test_positions(len(u8))
    m = u8[frames].reshape(len(frames), 4, 8, 4, 8, 3).astype(np.float64).mean((2, 4))
    v = np.clip(m[..., :2] * 0.9 + 10, 0, 255).astype(np.uint8)
    return {"frames": np.array(frames, np.int16), "mv": np.repeat(np.repeat(v, 64, axis=1), 64, axis=2)}


def test_stream_mv_forward_is_realized_and_gradient_is_the_proxy_at_the_realized_input():
    pipe, proxy = pipelines.StreamMV(device="cpu"), _StreamProxy()
    w = torch.from_numpy(np.random.default_rng(7).normal(size=(2, 4, 4))).float()

    def model(inputs):                                         # [1, 8, 2, 224, 224] -> [1, 2] (a nonlinear margin)
        z = inputs["mv"]
        a = (F.avg_pool2d(z.flatten(0, 1), stream.CROP // 4).view(z.shape[0], -1, 2, 4, 4) * w).sum((1, 2, 3, 4))
        return torch.stack([0.5 * a, a ** 2], 1)

    pipe.model, pipe.prepare = model, _rep
    u8 = _clip(8, t=config.T, s=32)
    pipe.attach_surrogate(proxy)
    pipe.set_straight_through(True)
    x = _iterate(_clip(9, t=config.T, s=32), seed=10)
    target = Target(pipe, Readout.identity(), 0.0, u8)
    with torch.no_grad():
        value = float(target.differentiable_score(x[None])[0])
    assert value == float(pipe.from_prepared(_rep(clips.realize(x)))[0])
    real = stream.test_sample(_rep(clips.realize(x)), keys=("mv",))["mv"].requires_grad_(True)
    (g,) = torch.autograd.grad(pipe._margin({"mv": real}).sum(), real)
    want = _grad_through_proxy(proxy.stream_mv, x, (g,))
    got = target.grad(x)
    assert torch.allclose(got, want, rtol=1e-4, atol=1e-7), float((got - want).abs().max())


class _StatProxy(_Proxy):
    """_Proxy as a Codec-MV surrogate: its 13 statistics, exactly as S3 computes them from its field."""
    features, __call__ = surrogates.S3.features, surrogates.S3.__call__


def _nan_close(a, b):
    """Max abs difference of two statistic vectors that must have NaNs in the same places."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    assert (np.isnan(a) == np.isnan(b)).all(), (a, b)
    return float(np.nanmax(np.abs(a - b))) if np.isfinite(a).any() else 0.0


def test_codec_mv_straight_through_at_the_motion_field():
    t = 9                                   # 8 inter frames: at least the extractor's 7 frames with motion
    pipe, proxy, calls = pipelines.CodecMV(device="cpu"), _StatProxy(), []

    def prepare(u8):                        # stub codec: no motion at all for a dark red channel (no feature vector)
        calls.append(1)
        return _field(u8) if u8[..., 0].mean() >= 60 else np.zeros((len(u8), G, G, 5), np.int64)

    rng = np.random.default_rng(11)
    pipe.prepare = prepare
    readout = Readout(rng.normal(size=temporalspec.N_FEATURES), rng.normal(size=temporalspec.N_FEATURES), 0.3)
    u8 = _clip(12, t=t)
    pipe.attach_surrogate(proxy)
    target = Target(pipe, readout, 0.0, u8)
    x = _iterate(_clip(13, t=t), seed=14)
    plain = target.differentiable_score(x[None])        # (c) plain mode: the surrogate's statistics, no encode
    assert torch.equal(plain, readout.score_torch(proxy(x[None]))) and not calls
    g_plain = target.grad(x)
    pipe.set_straight_through(True)
    mv = _field(clips.realize(x))
    official = temporalspec.features(mv, target_frames=pipe.det.target_frames)
    rdx, rdy = (torch.as_tensor(v, dtype=torch.float32).requires_grad_(True) for v in temporalspec.displacements(mv))
    f_real = temporalspec.features_torch(rdx, rdy, pipe.det.target_frames)
    assert _nan_close(f_real.detach().numpy(), official) < 1e-8, "the torch statistics reproduce the official ones"
    with torch.no_grad():                   # (a) value: the readout of the 13 statistics of the realized field
        value = float(target.differentiable_score(x[None])[0])
    assert abs(value - float(readout.score(official)[0])) < 1e-12
    s = readout.score_torch(f_real[None]).sum()           # (b) statistics + readout differentiated AT the realized field
    want = _grad_through_proxy(proxy.displacements, x, torch.autograd.grad(s, (rdx, rdy)))
    got = target.grad(x)
    assert len(calls) == 1
    assert torch.allclose(got, want, rtol=1e-5, atol=1e-9), float((got - want).abs().max())
    assert (g_plain - want).abs().max() > 1e-3 * want.abs().max(), "the field-level switch changes the direction"
    for seed in range(8):                   # the value is the official statistics' even where a rounding tie flips a
        xs = _iterate(_clip(seed, t=t), seed=seed)       # selection step of the torch port (an ACF lag exactly 0)
        with torch.no_grad():
            v = float(target.differentiable_score(xs[None])[0])
        assert abs(v - float(readout.score(temporalspec.features(_field(clips.realize(xs))))[0])) < 1e-12, seed
    it = _clip(15, t=t)
    it[..., 0] //= 4                        # no realized feature vector: the proxy's own statistics, counted
    dark = _iterate(it, seed=16)
    with torch.no_grad():
        st = target.differentiable_score(dark[None])
        assert pipe.st_fallbacks == 1
        pipe.set_straight_through(False)
        assert torch.equal(st, target.differentiable_score(dark[None]))


def test_plain_families_unchanged_and_the_mode_resets():
    pipe, proxy, calls = _mvcnn(seed=15), _Proxy(), []
    pipe.prepare = lambda u8: calls.append(1) or _field(u8)
    u8 = _clip(16)
    x = _iterate(_clip(17), seed=18)

    def attach(p, clip_u8=None, **_):
        p.attach_surrogate(proxy)
        return proxy

    attach(pipe, u8)                        # (c) a plain attach: the existing formula, bit for bit, and no encode
    want = torch.stack([pipe.model(mvcnn.stack(*proxy.displacements(x))[None])[0]]).to(torch.float64)
    assert not pipe.straight_through and torch.equal(pipe.differentiable(x[None]), want) and not calls
    surrogates.attach_straight_through(attach)(pipe, u8)
    assert pipe.straight_through and not torch.equal(pipe.differentiable(x[None]), want)
    attach(pipe, u8)                        # the driver reuses one pipeline: the next plain family is plain again
    assert not pipe.straight_through and torch.equal(pipe.differentiable(x[None]), want)

    class EndToEnd:                         # a proxy of the score: a straight-through there leaves the gradient as is
        end_to_end = True

    for p, s in ((pipe, EndToEnd()), (type("NoMode", (), {"attach_surrogate": lambda self, s: None})(), proxy)):
        try:
            surrogates.attach_straight_through(lambda q, c=None, **_: (q.attach_surrogate(s), s)[1])(p, u8)
        except ValueError:
            continue
        raise AssertionError(f"straight-through accepted {type(s).__name__} on {type(p).__name__}")

    path = os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "pr_attack.py")
    spec = importlib.util.spec_from_file_location("pr_attack_st_check", path)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    fams = driver.SURROGATE_FAMILIES
    st = {f"{b}_st_{k}" for b in ("pgd", "apgd") for k in ("s3", "s3cal", "flow", "sflow", "sbm")}
    assert st <= set(fams)
    for name, (base, att) in fams.items():
        assert getattr(att, "straight_through", False) == (name in st), name
    assert all(fams[n][0] == n.split("_st_")[0] for n in st)
    assert (fams["pgd_s3"][1], fams["apgd_s3cal"][1], fams["pgd_flow"][1], fams["pgd_sflow"][1], fams["apgd_sbm"][1]) == \
        (surrogates.attach_s3, surrogates.attach_s3cal, surrogates.attach_flow, surrogates.attach_stream_flow,
         surrogates.attach_stream_bm)


def test_realized_field_comes_from_the_codec():
    """Tiny real encodes (11 frames of 64 x 64): the straight-through value of MV-CNN is its realized score, that of
    Codec-MV its realized score up to the readout's numpy-vs-torch rounding."""
    u8 = clips.synthetic_clip(t=config.T, size=64, seed=2, speed=3.0)
    x = _iterate(u8, seed=20)
    rng = np.random.default_rng(21)
    lr = Readout(rng.normal(size=temporalspec.N_FEATURES), rng.normal(size=temporalspec.N_FEATURES), 0.1)
    for pipe, readout in ((_mvcnn(t=config.T, seed=19), Readout.identity()), (pipelines.CodecMV(device="cpu"), lr)):
        pipe.attach_surrogate(surrogates.S3())
        pipe.set_straight_through(True)
        target = Target(pipe, readout, 0.0, u8)
        with torch.no_grad():
            value = float(target.differentiable_score(x[None])[0])
        realized = float(readout.score(pipe.realized(u8))[0])
        assert abs(value - realized) <= (0 if pipe.name == "mv_cnn" else 1e-12), (pipe.name, value, realized)
        assert pipe.st_fallbacks == 0
        g = target.grad(x)
        assert torch.isfinite(g).all() and float(g.abs().max()) > 0, pipe.name
