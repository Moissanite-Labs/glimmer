"""Grouped, weight-only Muse research codec. Activations are tokens x channels."""
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
import re

import torch

GROUP = 64
# Spend the extra layer at entry. Both exits retain the fifth plane.
BOUNDARY = {0, 1, 2, 50, 51}
ROOT = Path(__file__).resolve().parents[1]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def normal(x):
    # Check the original bits too, even on hosts that flush denormals to zero.
    require(x.dtype == torch.bfloat16, "expected stored BF16")
    mag = x.view(torch.int16) & 0x7fff
    require(((mag == 0) | ((mag >= 128) & (mag < 0x7f80))).all(), "unsafe BF16")


def translate(x, factor):
    normal(x)
    y = (x.float() * factor).bfloat16()
    normal(y)
    require(torch.equal((y.float() / factor).bfloat16().view(torch.int16),
                        x.view(torch.int16)), "BF16 inverse drift")
    return y


def gauge(w, x, k):
    """An exact input section per linear, folded into weights on unpack."""
    require(w.ndim == x.ndim == 2 and k.shape == (w.size(1),)
            and x.size(1) == w.size(1), "channel mismatch")
    require(k.dtype == torch.int8 and ((k >= -4) & (k <= 4)).all(), "invalid exponent")
    d = k.float().exp2()
    return translate(w, d), translate(x, d.reciprocal())


def metric(x):
    """Block diagonal approximation. Compute the relative ridge before scaling."""
    h = x.transpose(-2, -1) @ x / x.size(-2)
    ridge = 0.15 * h.diagonal(dim1=-2, dim2=-1).mean(-1, keepdim=True)
    require((ridge > 0).all() and torch.isfinite(h).all(), "invalid covariance")
    h.diagonal(dim1=-2, dim2=-1).add_(ridge)
    return h / 1.15


def plan(h):
    steps = []
    for j in range(0, h.size(-1), 2):
        b, tail = slice(j, j + 2), slice(j + 2, None)
        r = torch.linalg.solve(h[..., tail, tail], h[..., tail, b]) if j + 2 < h.size(-1) else None
        steps.append((b, tail, r))
    return steps


def schur(w, d, steps, bits=4, feedback=True, clip=1.):
    """Batch of [group, output, channel]. Feedback stays in original coordinates."""
    limit = (1 << (bits - 1)) - 1
    u = (w * d).bfloat16().float()
    peak = u.abs().amax(-1, keepdim=True)
    scale = torch.where(peak == 0, 1., peak * clip / limit).bfloat16()
    normal(scale)
    require((scale > 0).all(), "scale underflow")
    delta = scale.float() / d
    work = u / d
    codes = torch.empty_like(work, dtype=torch.int8)
    for b, tail, r in steps:
        block = work[..., b]
        q = (block / delta[..., b]).round().clamp(-limit, limit)
        codes[..., b] = q
        if feedback and r is not None:
            error = block - q * delta[..., b]
            # Collapse candidate and output dimensions for one batched GEMM.
            update = error.reshape(len(w), -1, 2) @ r.transpose(-2, -1)
            work[..., tail].add_(update.view_as(work[..., tail]))
    return codes, scale, codes.float() * delta


def nibbles(x):
    return (x[..., ::2] & 15) | ((x[..., 1::2] & 15) << 4)


def split(x):
    return torch.stack((x & 15, x >> 4), -1).flatten(-2)


@dataclass
class Packed:
    low: torch.Tensor
    high: torch.Tensor | None
    scale: torch.Tensor
    powers: torch.Tensor | None

    @classmethod
    def encode(cls, codes, scale, k=None, bits=4):
        require(bits in (4, 5) and codes.size(-1) == GROUP, "unsupported layout")
        u = (codes + (1 << (bits - 1))).to(torch.uint8)
        high = None
        if bits == 5:
            plane = (u >> 4).unflatten(-1, (-1, 8))
            shifts = torch.arange(8, device=u.device, dtype=torch.uint8)
            high = (plane << shifts).sum(-1, dtype=torch.uint8)
        powers = None if k is None else nibbles((k + 4).to(torch.uint8))
        return cls(nibbles(u), high, scale, powers)

    def nbytes(self):
        return sum(t.nbytes for t in (self.low, self.high, self.scale, self.powers) if t is not None)

    def decode(self):
        u = split(self.low)
        if self.high is not None:
            shifts = torch.arange(8, device=u.device, dtype=torch.uint8)
            u |= (((self.high.unsqueeze(-1) >> shifts) & 1) << 4).flatten(-2)
        codes = u.float() - (8 if self.high is None else 16)
        d = 1 if self.powers is None else (split(self.powers).float() - 4).exp2()
        return codes * (self.scale.float() / d)


def select(w, h, smooth, steps, bits, dyadic, telemetry=None):
    """Calibration-only group search. Keep the first minimum in each group."""
    z = smooth.log2()
    if dyadic:
        # Remove a group-wide offset before clamping to the stored range.
        z = z - z.median(-1, keepdim=True).values
    bins = (z > -1).long() + (z > 1).long()
    shifts = z.new_tensor(list(product((-1, 0, 1), repeat=3)))
    offsets = shifts[:, bins].movedim(0, 1)
    if dyadic:
        factors = (z[:, None].round() + offsets).clamp(-4, 4).exp2()
        constant = (factors == factors[..., :1]).all(-1, keepdim=True)
        factors = torch.where(constant, 1., factors)
        if telemetry is not None:
            telemetry.update(groups=len(w), identity_only_groups=int(constant.all(1).sum()),
                             max_centered_log2_smooth=float(z.abs().amax()))
    else:
        factors = (smooth[:, None] * offsets.exp2()).bfloat16().float()
    factors = torch.cat([torch.ones_like(factors[:, :1]), factors], 1)
    best = None
    # Bound scratch on the 133M-element MLPs. Keep candidate order on ties.
    rows = torch.arange(len(w), device=w.device)
    for d in factors.split(4, dim=1):
        if dyadic:
            translate(w[:, None].expand(-1, d.size(1), -1, -1), d)
        codes, scale, restored = schur(w[:, None], d, steps, bits)
        err = w[:, None].float() - restored
        projected = (err.flatten(1, 2) @ h).view_as(err)
        score = (projected * err).sum((-2, -1), keepdim=True)
        require(torch.isfinite(score).all(), "nonfinite search")
        idx = score.flatten(1).argmin(1)
        candidate = tuple(t[rows, idx] for t in (score, d, codes, scale))
        if best is None:
            best = candidate
        else:
            best = tuple(torch.where(candidate[0] < best[0], new, old)
                         for new, old in zip(candidate, best))
    return best[1:]


def refine(weight, d, steps, bits, h, codes, scale):
    """Refit each row group and keep only lower BF16 reconstruction loss."""
    def fit(q, s):
        basis = q.float() / d
        projected = basis @ h
        denom = (projected * basis).sum(-1, keepdim=True)
        numer = (projected * weight.float()).sum(-1, keepdim=True)
        trial = (numer / torch.where(denom > 0, denom, 1.)).bfloat16()
        def score(value):
            err = weight.float() - (basis * value.float()).bfloat16().float()
            return ((err @ h) * err).sum(-1, keepdim=True)
        before, after = score(s), score(trial)
        better = (trial > 0) & (after < before)
        return torch.where(better, after, before), q, torch.where(better, trial, s)

    best = fit(codes, scale)
    for clip in (0.95, 0.9, 0.85, 0.8):
        q, s, _ = schur(weight, d, steps, bits, clip=clip)
        trial = fit(q, s)
        best = tuple(torch.where(trial[0] < best[0], new, old)
                     for new, old in zip(trial, best))
    normal(best[2])
    return best[1:]


LEGACY_ARMS = ("dyadic", "pc", "sq", "sq_search")
MATCHED_ARMS = (*LEGACY_ARMS, "pc_refined", "sq_refined")


def quality(errors):
    """Validate measurements here. Compare methods only across the complete model."""
    require(set(errors) in (set(LEGACY_ARMS), set(MATCHED_ARMS)) and
            all(type(e) in (float, int) and 0 <= e < float("inf") for e in errors.values()),
            "invalid held scores")


@torch.no_grad()
def quantize(w, calibration, held, bits=4, *, telemetry=None):
    """Score full linear output errors, retaining cross-group terms on held data."""
    require(bits in (4, 5) and w.ndim == 2 and w.size(1) % GROUP == 0, "invalid matrix")
    require(calibration.ndim == held.ndim == 2 and calibration.size(1) == held.size(1)
            == w.size(1) and calibration.size(0) and held.size(0), "invalid panels")
    require(calibration.data_ptr() != held.data_ptr() and not torch.equal(calibration, held),
            "reused panel")
    groups = lambda t: t.unflatten(1, (-1, GROUP)).transpose(0, 1)
    x, weight = groups(calibration), groups(w)
    normal(x)
    normal(held)
    normal(weight)
    h = metric(x.float())
    steps = plan(h)
    peak = lambda t: t.abs().amax(1, keepdim=True).float().clamp_min(1e-12)
    smooth = (peak(x) / peak(weight)).sqrt()
    d, codes, scale = select(weight, h, smooth, steps, bits, True, telemetry)
    k = d.log2().to(torch.int8)
    if telemetry is not None:
        active = int(k.count_nonzero())
        telemetry.update(channels=k.numel(), nonzero_channels=active,
                         nonzero_gauge_frac=active/k.numel(), is_identity_gauge=active == 0,
                         k_min=int(k.min()), k_max=int(k.max()))
    gauge(w, calibration, k.flatten())
    translate(held, d.flatten().reciprocal())
    codes, scale = refine(weight, d, steps, bits, h, codes, scale)
    packed = Packed.encode(codes, scale, k, bits)
    require(packed.nbytes() == payload(w.shape, bits, True), "payload mismatch")

    def loss(q):
        # Score the same BF16 weights that the evaluation model receives.
        diff = q.bfloat16().float().transpose(0, 1).flatten(1) - w.float()
        return float((held.float() @ diff.T).square().sum() / held.size(0))

    candidate = packed.decode()
    errors = {"dyadic": loss(candidate)}
    for name, factor in (("pc", torch.ones_like(d)), ("sq", smooth.bfloat16().float())):
        q, scales, restored = schur(weight, factor, steps, bits)
        errors[name] = loss(restored)
        if name == "pc":
            q, scales = refine(weight, factor, steps, bits, h, q, scales)
            errors["pc_refined"] = loss(q.float() * (scales.float() / factor))
    tuned, q, scales = select(weight, h, smooth, steps, bits, False)
    errors["sq_search"] = loss(q.float() * (scales.float() / tuned))
    q, scales = refine(weight, tuned, steps, bits, h, q, scales)
    errors["sq_refined"] = loss(q.float() * (scales.float() / tuned))
    quality(errors)
    return packed, errors


def static_pack(w, bits):
    """Symmetric row groups for vision matrices and vocabulary tables."""
    normal(w)
    limit = (1 << (bits - 1)) - 1
    u = w.unflatten(1, (-1, GROUP)).float()
    peak = u.abs().amax(-1, keepdim=True)
    s = torch.where(peak == 0, 1., peak / limit).bfloat16()
    normal(s)
    require((s > 0).all(), "scale underflow")
    return Packed.encode((u / s).round().clamp(-limit, limit).to(torch.int8), s, bits=bits)


def policy(name):
    match = re.fullmatch(r"model\.language_model\.layers\.(\d+)\.(?:mlp\.(?:up|down|gate)|self_attn\.(?:q|o|gate))_proj\.weight", name)
    if match:
        return (5 if int(match[1]) in BOUNDARY else 4), True
    if name in {"lm_head.weight", "model.language_model.embed_tokens.weight"}:
        return 4, False
    if re.fullmatch(r"model\.vision_tower\.layers\.\d+\.(?:attn\.(?:[qkv]_proj|proj)|mlp\.fc[12])\.weight", name):
        return 5, False
    return 16, False


def payload(shape, bits, dyadic):
    rows, cols = shape
    require(cols % GROUP == 0 and bits in (4, 5), "unsupported layout")
    return rows * cols * bits // 8 + rows * (cols // GROUP) * 2 + (cols // 2 if dyadic else 0)


def matrix_shapes(root=ROOT):
    """Expected compressed matrices and dimensions for coverage and accounting."""
    path = root / "models/bf16"
    index = json.loads((path / "model.safetensors.index.json").read_text())
    cfg = json.loads((path / "config.json").read_text())
    t, v = cfg["text_config"], cfg["vision_config"]
    require((t["num_hidden_layers"], t["num_key_value_heads"]) == (52, 2), "wrong model")
    h, m, a = t["hidden_size"], t["intermediate_size"], t["head_dim"] * t["num_attention_heads"]
    vh, vm = v["hidden_size"], v["intermediate_size"]
    shapes = {"lm_head.weight": (t["vocab_size"], h),
              "model.language_model.embed_tokens.weight": (t["vocab_size"], h)}
    for i in range(52):
        for name, shape in {"mlp.up": (m, h), "mlp.down": (h, m), "mlp.gate": (m, h),
                            "self_attn.q": (a, h), "self_attn.o": (h, a), "self_attn.gate": (a, h)}.items():
            shapes[f"model.language_model.layers.{i}.{name}_proj.weight"] = shape
    for i in range(v["num_hidden_layers"]):
        for name in ("attn.k_proj", "attn.v_proj", "attn.q_proj", "attn.proj", "mlp.fc1", "mlp.fc2"):
            shape = (vm, vh) if name == "mlp.fc1" else (vh, vm) if name == "mlp.fc2" else (vh, vh)
            shapes[f"model.vision_tower.layers.{i}.{name}.weight"] = shape
    require({n for n in index["weight_map"] if policy(n)[0] < 16} == shapes.keys(), "index mismatch")
    return shapes, index["metadata"]["total_size"]


def budget(root=ROOT):
    """Raw streams in sorted index order, no headers, alignment or runtime cache."""
    shapes, source_bytes = matrix_shapes(root)
    total = source_bytes // 2
    require(total == 29776626688, "unexpected parameter count")
    size = total * 2
    counts = {4: 0, 5: 0, 16: total}
    for name, shape in shapes.items():
        bits, dyadic = policy(name)
        n = shape[0] * shape[1]
        counts[bits] += n
        counts[16] -= n
        size += payload(shape, bits, dyadic) - 2 * n
    return dict(parameters=total, counts=counts, bytes=size, bpw=8 * size / total)


if __name__ == "__main__":
    print(json.dumps(budget()))
