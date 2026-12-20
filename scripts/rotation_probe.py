"""Synthetic CPU ablation. Never used for model selection or export."""
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cathedral as c


def probe():
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(20261220)
    spread = torch.ones(128)
    spread[::11] = 8
    w = (torch.randn(64, 128, generator=gen) / spread / 8).bfloat16()
    cal, held = (torch.randn(2, 512, 128, generator=gen) * spread).bfloat16()
    groups = lambda t: t.view(-1, 2, 64).transpose(0, 1)
    h = c.metric(groups(cal).float())
    steps = c.plan(h)
    peak = lambda t: groups(t).float().abs().amax(1, keepdim=True)
    d, codes, scale = c.select(groups(w), h, (peak(cal)/peak(w)).sqrt(), steps, 4, True)
    u, v = c.gauge(w, cal, d.flatten().log2().to(torch.int8))
    ref = held.float() @ w.float().T

    def score(weight):
        logits = held.float() @ weight.bfloat16().float().T
        kl = (ref.softmax(-1) * (ref.log_softmax(-1) - logits.log_softmax(-1))).sum(1)
        return dict(error=float((ref-logits).square().sum()/len(held)), kl=float(kl.mean()))

    # Original fixed-code scale fit, including the strict descent check.
    basis = codes.float() / d
    a = ((basis @ h) * basis).sum(-1, keepdim=True)
    b = ((basis @ h) * groups(w).float()).sum(-1, keepdim=True)
    trial = (b / a.clamp_min(1e-30)).bfloat16()
    change = (trial.float()-scale.float())*((trial.float()+scale.float())*a-2*b)
    old = basis * torch.where((trial > 0) & (change < 0), trial, scale)
    packed, errors = c.quantize(w, cal, held)
    result = dict(original=score(old.transpose(0, 1).flatten(1)),
                  refined=score(packed.decode().transpose(0, 1).flatten(1)), controls=errors,
                  dyadic_drift=float((u.double() @ v.double().T - w.double() @ cal.double().T).abs().max()))
    # Carry the normalised metric through D^-1 and the orthogonal change of basis.
    r = torch.ones(1, 1)
    for _ in range(7):
        r = torch.kron(r, torch.tensor([[1., 1.], [1., -1.]]))
    r /= 128**0.5
    mixed = (u.float() @ r).bfloat16()
    inputs = (v.float() @ r).bfloat16()
    result["rotation_drift"] = float((mixed.double() @ inputs.double().T - w.double() @ cal.double().T).abs().max())
    transform = r / d.flatten()[:, None]
    rotated_h = (transform.T @ c.metric(cal.float()) @ transform)[None]
    plan = c.plan(rotated_h)
    unit = torch.ones(1, 1, 128)
    q, s, _ = c.schur(mixed[None], unit, plan)
    q, s = c.refine(mixed[None], unit, plan, 4, rotated_h, q, s)
    result["walsh128"] = score(((q.float()*s)[0] @ r.T) / d.flatten())
    return result


if __name__ == "__main__":
    print(json.dumps(probe(), sort_keys=True))
