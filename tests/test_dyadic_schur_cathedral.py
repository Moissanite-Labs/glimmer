"""Run directly with isolated Python. No accelerator, weights or server required."""
import ast
import base64
import hashlib
import json
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import patch
import zlib

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cathedral as c
import dflash_sweep as flash
import evaluate_cathedral as job
import vision_smoke as vision


class Codec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_exact_bf16_pairs(self):
        gen = torch.Generator().manual_seed(206)
        x = torch.randn(257, 64, generator=gen).bfloat16()
        w = torch.randn(64, 64, generator=gen).bfloat16()
        k = (torch.arange(64) % 9 - 4).to(torch.int8)
        u, v = c.gauge(w, x, k)
        d = k.float().exp2()
        self.assertTrue(torch.equal(u.float()/d, w.float()))
        self.assertTrue(torch.equal(v.float()*d, x.float()))
        self.assertTrue(torch.equal(u @ v.T, w @ x.T))
        self.assertEqual((u.double() @ v.double().T - w.double() @ x.double().T).abs().max().item(), 0)

    def test_bf16_guard(self):
        x = torch.ones(1, 1, dtype=torch.bfloat16)
        for raw, k in ((1, 1), (128, -1), (0x7f7f, 1), (0x7f80, 0), (0x7fc0, 0)):
            bad = torch.tensor([[raw]], dtype=torch.int16).view(torch.bfloat16)
            with self.assertRaises(ValueError):
                c.gauge(bad, x, torch.tensor([k], dtype=torch.int8))
            with self.assertRaises(ValueError):
                c.gauge(x, bad, torch.tensor([-k], dtype=torch.int8))
        with self.assertRaises(ValueError):
            c.gauge(x, x, torch.tensor([0.5]))

    def test_relative_ridge_and_descent(self):
        x = torch.tensor([[[1., 0, 1, 0], [0, 2, 0, 2]]])
        h = c.metric(x)
        self.assertTrue(torch.allclose(h, (x.transpose(1, 2) @ x / 2 + 0.15 * 1.25 * torch.eye(4)) / 1.15))
        steps = c.plan(h)
        e = torch.tensor([[[1., -2.]]])
        optimum = -e @ steps[0][-1].transpose(1, 2)
        def energy(err):
            return float(((err @ h) * err).sum())
        self.assertLess(energy(torch.cat([e, optimum], -1)),
                        energy(torch.cat([e, torch.zeros_like(e)], -1)))
        w = torch.tensor([[[0.44, 7., 0.43, 0.]]]).bfloat16()
        loss = lambda feedback: energy(w - c.schur(w, torch.ones_like(w).float(), steps, 4, feedback)[2])
        self.assertLess(loss(True), loss(False))

    def test_wire_roundtrip(self):
        for bits in (4, 5):
            codes = (torch.arange(128) % (2**bits) - 2**(bits-1)).to(torch.int8).view(1, 2, 64)
            scales = torch.tensor([1., .25]).view(1, 2, 1).bfloat16()
            k = (torch.arange(64) % 9 - 4).to(torch.int8).view(1, 1, 64)
            p = c.Packed.encode(codes, scales, k, bits)
            self.assertTrue(torch.equal(p.decode(), codes.float()*scales/k.float().exp2()))
            self.assertEqual(p.nbytes(), c.payload((2, 64), bits, True))
            table = torch.full((5, 128), float(2**(bits-1)-1)).bfloat16()
            p = c.static_pack(table, bits)
            self.assertTrue(torch.equal(p.decode().flatten(1), table))
            self.assertEqual(p.nbytes(), c.payload(table.shape, bits, False))

    def test_matched_refinement(self):
        gen = torch.Generator().manual_seed(8)
        w = torch.randn(8, 64, generator=gen).bfloat16()
        cal = torch.randn(128, 64, generator=gen).bfloat16()
        held = torch.randn(128, 64, generator=gen).bfloat16()
        with patch.object(c, "refine", wraps=c.refine) as refinement, \
                patch.object(c, "select", wraps=c.select) as search:
            _, errors = c.quantize(w, cal, held)
        self.assertEqual(set(errors), set(c.MATCHED_ARMS))
        self.assertEqual(refinement.call_count, 3)
        self.assertEqual([call.args[5] for call in search.call_args_list], [True, False])
        self.assertTrue(torch.equal(refinement.call_args_list[1].args[1], torch.ones(1, 1, 64)))
        # Each search winner is passed into the same scale/clip refinement.
        self.assertEqual([call.args[3] for call in refinement.call_args_list], [4, 4, 4])

    def test_golden_wire_bytes(self):
        codes = (torch.arange(64) % 32 - 16).to(torch.int8).view(1, 1, 64)
        scales = torch.ones(1, 1, 1, dtype=torch.bfloat16)
        k = (torch.arange(64) % 8 - 4).to(torch.int8).view(1, 1, 64)
        p = c.Packed.encode(codes, scales, k, 5)
        self.assertEqual(bytes(p.low.flatten().tolist()), bytes.fromhex("1032547698badcfe" * 4))
        self.assertEqual(bytes(p.high.flatten().tolist()), bytes.fromhex("0000ffff" * 2))
        self.assertEqual(bytes(p.powers.flatten().tolist()), bytes.fromhex("10325476" * 8))

    def test_calibrate_then_gate(self):
        d = 2.**torch.arange(-2, 3).repeat(13)[:64]
        w = (torch.full((8, 1), 7)/d).bfloat16()
        x = (torch.eye(64)*d).bfloat16()
        p, losses = c.quantize(w, x, -x.flip(0))
        self.assertEqual(losses["dyadic"], 0)
        self.assertGreater(losses["pc"], 0)
        self.assertTrue(torch.equal(p.decode()[0], w))
        with self.assertRaisesRegex(ValueError, "reused"):
            c.quantize(w, x, x.clone())
        for bad in [dict(dyadic=float("inf")), dict(sq=float("nan")), dict(pc=-1), dict(pc=True)]:
            with self.assertRaises(ValueError):
                c.quality({**losses, **bad})
        with self.assertRaises(ValueError):
            c.quality({"dyadic": 0})

    def test_identity_gauge(self):
        x = torch.eye(64).bfloat16()
        w = torch.ones(8, 64, dtype=torch.bfloat16)
        for bits in (4, 5):
            stats = {}
            packed, errors = c.quantize(w, x, -x, bits, telemetry=stats)
            self.assertTrue(stats["is_identity_gauge"])
            self.assertEqual(stats["nonzero_gauge_frac"], 0)
            self.assertEqual(stats["identity_only_groups"], 1)
            self.assertTrue((c.split(packed.powers) == 4).all())
            self.assertEqual(errors["dyadic"], errors["pc_refined"])

    def test_identity_beats_available_shifts(self):
        x = torch.eye(64).bfloat16()
        x[0, 0] = 64
        w = torch.full((8, 64), 7, dtype=torch.bfloat16)
        stats = {}
        _, errors = c.quantize(w, x, -x, telemetry=stats)
        self.assertEqual(stats["identity_only_groups"], 0)
        self.assertTrue(stats["is_identity_gauge"])
        self.assertEqual(errors["dyadic"], 0)

    def test_outliers_use_nonzero_gauge(self):
        gen = torch.Generator().manual_seed(20261220)
        spread = torch.ones(128)
        spread[::11] = 8
        w = (torch.randn(64, 128, generator=gen)/spread/8).bfloat16()
        cal, held = (torch.randn(2, 512, 128, generator=gen)*spread).bfloat16()
        stats = {}
        packed, losses = c.quantize(w, cal, held, telemetry=stats)
        self.assertFalse(stats["is_identity_gauge"])
        self.assertGreater(stats["nonzero_gauge_frac"], 0)
        self.assertEqual(stats["nonzero_channels"], int((c.split(packed.powers) != 4).sum()))
        self.assertTrue(all(v >= 0 for v in losses.values()))

    def test_token_leakage(self):
        class Tokenizer:
            def encode(self, text, **kwargs):
                return list(range(job.N))
        with self.assertRaisesRegex(ValueError, "shared token"):
            job.panels(Tokenizer(), ["a"*100], ["b"*100])
        with self.assertRaisesRegex(ValueError, "short split"):
            job.panels(Tokenizer(), ["A"*100], ["a"*100])

    def test_whole_model(self):
        report = c.budget()
        self.assertEqual(report["bytes"], 16722095104)
        self.assertEqual(sum(report["counts"].values()), 29776626688)
        self.assertLessEqual(report["bpw"], 4.5)
        self.assertGreaterEqual(report["bpw"], 4)
        for i in range(52):
            layer = f"model.language_model.layers.{i}."
            self.assertEqual(c.policy(layer+"mlp.down_proj.weight"), (5 if i in {0,1,2,50,51} else 4, True))
            for key in ("self_attn.k_proj", "self_attn.v_proj", "input_layernorm"):
                self.assertEqual(c.policy(layer+key+".weight"), (16, False))
        for name in ("model.vision_projection.weight", "model.vision_adapter.fc1.weight"):
            self.assertEqual(c.policy(name), (16, False))

    def test_no_bare_assert(self):
        for module in (c, job, flash, vision, sys.modules["baseline_request"], sys.modules[__name__]):
            tree = ast.parse(Path(module.__file__).read_text())
            self.assertFalse(any(isinstance(node, ast.Assert) for node in ast.walk(tree)))


class Runtime(unittest.TestCase):
    def test_real_receipts(self):
        plain, draft = [flash.observe(json.loads((ROOT/f"receipts/{arm}-coding.response.json").read_text()), cap)
                        for arm, cap in (("plain", 0), ("draft", 15))]
        self.assertEqual(plain["digest"], draft["digest"])
        self.assertEqual(draft["rejected"], 402)
        response = json.loads((ROOT/"receipts/draft-coding.response.json").read_text())
        response["timings"]["draft_n_accepted"] = -1
        with self.assertRaises(ValueError):
            flash.observe(response, 15)
        self.assertAlmostEqual(draft["rate"]/plain["rate"], 1.450263668494034)
        for cap in flash.CAPS[1:]:
            args = flash.command(cap, 8080)
            self.assertEqual(int(args[args.index("--spec-draft-n-max")+1]), cap)
        self.assertNotIn("--spec-type", flash.command(0, 8080))
        args = flash.command(15, 8080, 7, 3)
        self.assertEqual(args[args.index("-ngl")+1], "7")
        self.assertEqual(args[args.index("-ngld")+1], "3")
        self.assertEqual(flash.command(0, 8080)[flash.command(0, 8080).index("-ngl")+1], "0")

    def test_cap_guard(self):
        rows = {cap: [dict(digest="same", rate=10 if not cap else 15) for _ in range(3)]
                for cap in flash.CAPS}
        rows[4][0]["rate"] = 100
        with self.assertRaisesRegex(ValueError, "no qualifying"):
            flash.decide(rows)
        rows[6][1]["rate"] = rows[6][2]["rate"] = 18
        self.assertEqual(flash.decide(rows)["cap"], 6)
        rows[6][1]["digest"] = "different"
        with self.assertRaisesRegex(ValueError, "mismatch"):
            flash.decide(rows)

    def test_pngs_and_grade(self):
        hashes = set()
        for i, expected in enumerate(vision.CASES):
            req = vision.request(i)
            content = req["messages"][0]["content"]
            self.assertNotIn(expected, content[0]["text"])
            png = base64.b64decode(content[1]["image_url"]["url"].split(",")[1], validate=True)
            self.assertEqual(png, vision.image(i))
            self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
            if i:
                width, height = struct.unpack(">II", png[16:24])
                raw = zlib.decompress(png[41:-16])
                self.assertEqual(len(raw), (width+1)*height)
                self.assertEqual(set(raw), {0, 20, 245} if i not in (4, 8, 11) else {0, 10, 235})
            hashes.add(hashlib.sha256(png).digest())
        self.assertEqual(len(hashes), 12)
        self.assertEqual(vision.evaluate(vision.CASES.__getitem__), {"ocr_exact": 12})
        for text in ("", "MG15-7429 ", "Answer MG15-7429", "mg15-7429", None):
            with self.assertRaises(ValueError):
                vision.evaluate(lambda i: vision.CASES[i] if i else text)

    def test_final_only(self):
        truncated = json.loads((ROOT/"receipts/plain-vision.response.json").read_text())
        with self.assertRaises(ValueError):
            vision.final_text(truncated)
        turn = " to=user<|message|>43-907<|eot|>"
        self.assertEqual(vision.generated_text(turn), "43-907")
        for invalid in (turn+turn, turn[:-7], turn.replace("user", "self")):
            with self.assertRaises(ValueError):
                vision.generated_text(invalid)


if __name__ == "__main__":
    unittest.main()
