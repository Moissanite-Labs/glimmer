"""Small CPU wire, gating and private upload checks. No external calls."""
import ast
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cathedral as c
import evaluate_cathedral as job
import hub_check as hub
import load_cathedral as loader
import rotation_probe
import stage_cathedral as staging


class Staging(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.api = Mock()

    def test_probe(self):
        data = rotation_probe.probe()
        self.assertEqual(data["dyadic_drift"], 0.)
        self.assertGreater(data["rotation_drift"], 0.)
        for key in ("kl", "error"):
            self.assertLess(data["refined"][key], data["original"][key])

    def test_normalised_trace_and_batched_search(self):
        gen = torch.Generator().manual_seed(7)
        x = torch.randn(3, 128, 64, generator=gen)
        h = c.metric(x)
        self.assertTrue(torch.allclose(h.diagonal(dim1=-2, dim2=-1).sum(-1),
                                      x.square().sum((1, 2))/128))
        steps = c.plan(h)
        w = torch.randn(3, 16, 64, generator=gen).bfloat16()
        d = torch.randint(-3, 4, (3, 4, 1, 64), generator=gen).float().exp2()
        batch = c.schur(w[:, None], d, steps)
        for i in range(4):
            single = c.schur(w, d[:, i], steps)
            for a, b in zip(batch, single):
                self.assertTrue(torch.equal(a[:, i], b))

    def test_sharded_reload_and_forward(self):
        def net():
            m = torch.nn.Module()
            m.lm_head = torch.nn.Linear(128, 19, bias=False)
            m.model = torch.nn.Module()
            m.model.vision_tower = torch.nn.Module()
            m.model.vision_tower.layers = torch.nn.ModuleList([torch.nn.Module()])
            m.model.vision_tower.layers[0].mlp = torch.nn.Module()
            m.model.vision_tower.layers[0].mlp.fc1 = torch.nn.Linear(128, 16)
            m.model.language_model = torch.nn.Module()
            m.model.language_model.layers = torch.nn.ModuleList()
            for _ in range(4):
                layer = torch.nn.Module()
                layer.mlp = torch.nn.Module()
                layer.mlp.down_proj = torch.nn.Linear(128, 128, bias=False)
                m.model.language_model.layers.append(layer)
            return m.bfloat16()

        torch.manual_seed(23)
        model = net()
        writer = loader.Writer(self.root, limit=1024)
        for name, w in model.named_parameters():
            bits, dyadic = c.policy(name)
            if dyadic:
                q = c.Packed.encode(torch.randint(-7, 8, (2, 128, 64), dtype=torch.int8),
                                    torch.full((2, 128, 1), .002, dtype=torch.bfloat16),
                                    torch.randint(-3, 4, (2, 1, 64), dtype=torch.int8), bits)
                w.data.copy_(q.decode().transpose(0, 1).flatten(1))
            elif bits < 16:
                q = c.static_pack(w, bits)
                w.data.copy_(q.decode().flatten(1))
            else:
                q = w
            writer.add(name, q)
        writer.finish()
        loaded = loader.restore(net(), self.root, "cpu")
        self.assertGreater(writer.number, 1)
        self.assertEqual(job.fingerprint(loaded), job.fingerprint(model))
        x = torch.randn(3, 128).bfloat16()
        def forward(m):
            return m.lm_head(m.model.language_model.layers[0].mlp.down_proj(x))
        self.assertTrue(torch.equal(forward(model), forward(loaded)))
        index = self.root / loader.INDEX
        data = json.loads(index.read_text())
        data["metadata"]["total_size"] += 1
        index.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "size mismatch"):
            loader.restore(net(), self.root, "cpu")

    def receipt(self):
        index = json.loads((ROOT / "models/bf16/model.safetensors.index.json").read_text())
        scores = {n: dict(dyadic=1., pc=3., sq=4., sq_search=2., pc_refined=2., sq_refined=1.5)
                  for n in index["weight_map"] if c.policy(n)[1]}
        power = job.energy_summary([(0, 100000, 61, 1), (10000000, 110000, 62, 8)], 7)
        shapes, _ = c.matrix_shapes()
        gauges = {n: self.gauge(shapes[n][1], shapes[n][1]//4) for n in scores}
        metrics = staging.vision.paired_gate(list(staging.vision.CASES), list(staging.vision.CASES))
        return dict(**metrics, held=scores, gauges=gauges, mean_forward_kl=.07, layout=staging.budget(),
                    power=power, held_tokens=job.N, reload_exact=True,
                    layer_stats=[dict(layer_id=i) for i in range(52)], source_commit="a"*40)

    @staticmethod
    def gauge(width, active):
        return dict(channels=width, nonzero_channels=active, nonzero_gauge_frac=active/width,
                    is_identity_gauge=active == 0)

    def test_single_noisy_identity_is_allowed(self):
        receipt = self.receipt()
        name = next(iter(receipt["held"]))
        receipt["held"][name].update(dyadic=1.0002, pc=1., sq_search=1., sq=0.)
        receipt["gauges"][name] = self.gauge(receipt["gauges"][name]["channels"], 0)
        staging.gates(receipt)
        summary = receipt["aggregate"]
        self.assertEqual(summary["matrices"], 312)
        self.assertEqual(summary["comparisons"]["pc"],
                         dict(win_rate=311/312, worst_ratio=1.0002, worst_matrix=name))
        self.assertEqual(summary["comparisons"]["sq"]["worst_ratio"], "infinite")
        json.dumps(receipt, allow_nan=False)

    def test_aggregate_boundaries(self):
        receipt = self.receipt()
        for row in receipt["held"].values():
            row.update(sq_search=.1, pc=.1, sq=.1, sq_refined=1.)
        staging.gates(receipt)
        for key, value in (("pc_refined", 1.), ("pc_refined", .99), ("sq_refined", .9999)):
            bad = {n: dict(row, **{key: value}) for n, row in receipt["held"].items()}
            with self.assertRaisesRegex(ValueError, "aggregate held"):
                staging.stage(self.api, self.root, dict(receipt, held=bad))
        self.assertFalse(self.api.mock_calls)

    def test_archived_serialized_receipt(self):
        path = ROOT / "receipts/h200-run4-cathedral-7d1bfe96fc/receipt.json"
        with path.open() as stream:
            receipt = json.load(stream)
        aggregate = receipt["aggregate"]
        staging.gates(receipt)
        self.assertEqual(receipt["aggregate"], aggregate)
        with self.assertRaisesRegex(ValueError, "matched controls required"):
            staging.stage(self.api, self.root, receipt)
        self.assertFalse(self.api.mock_calls)

    def test_mixed_control_panels_rejected(self):
        receipt = self.receipt()
        next(iter(receipt["held"].values())).pop("pc_refined")
        with self.assertRaises(ValueError):
            staging.gates(receipt)

    def test_model_gauge_coverage(self):
        receipt = self.receipt()
        for strategy in (lambda n: 0, lambda n: 1, lambda n: 4096 if n.split(".")[3] in ("0", "1") else 0):
            gauges = {n: self.gauge(g["channels"], strategy(n)) for n, g in receipt["gauges"].items()}
            with self.assertRaisesRegex(ValueError, "vacuous model"):
                staging.stage(self.api, self.root, dict(receipt, gauges=gauges))
        name = next(iter(receipt["gauges"]))
        width = receipt["gauges"][name]["channels"]
        for bad in (self.gauge(64, 3), dict(self.gauge(width, 0), is_identity_gauge=False),
                    dict(self.gauge(width, 0), nonzero_gauge_frac=.25), self.gauge(width, width+1)):
            receipt["gauges"][name] = bad
            with self.assertRaises(ValueError):
                staging.gates(receipt)
        self.assertFalse(self.api.mock_calls)

    def test_gates_before_writes(self):
        good = self.receipt()
        staging.gates(good)
        self.assertEqual(good["power"]["joules_zoh"], 1.)
        self.assertEqual(good["power"]["unknown_bits"], 8)
        for bad in [dict(held={}), dict(gauges={}), dict(mean_forward_kl=.071), dict(mean_forward_kl=float("nan")),
                    dict(quant_exact=11), dict(bf16_exact=11), dict(reload_exact=False), dict(held_tokens=0),
                    dict(power=dict(good["power"], sample_hz=89.805)),
                    dict(power=dict(good["power"], sample_hz=float("inf")))]:
            with self.assertRaises(ValueError):
                staging.stage(self.api, self.root, {**good, **bad})
        next(iter(good["held"].values()))["sq_search"] = float("nan")
        with self.assertRaises(ValueError):
            staging.stage(self.api, self.root, good)
        self.assertFalse(self.api.mock_calls)

    def test_account_and_collision(self):
        self.api.whoami.return_value = dict(name="ahrazzle", auth={})
        self.api.model_info.return_value.sha = hub.REV
        self.api.repo_exists.return_value = True
        with self.assertRaisesRegex(ValueError, "already taken"):
            hub.preflight(self.api)
        self.api.whoami.return_value["name"] = "other"
        with self.assertRaisesRegex(ValueError, "wrong staging"):
            hub.preflight(self.api)
        self.api.create_repo.assert_not_called()

    def fixture(self):
        for name in (*staging.FILES, "power.jsonl", "quantization_config.json", "load_cathedral.py",
                     "cathedral.py", "NOTICE_UPSTREAM_LICENSE.txt", "README.md"):
            (self.root / name).write_text("fixture")
        (self.root / "config.json").write_text('{"model_type":"muse_glimmer"}')
        writer = loader.Writer(self.root, limit=16)
        for i in range(2):
            writer.add(f"norm{i}.weight", torch.ones(8, dtype=torch.bfloat16))
        writer.finish()
        return dict(parameters=1024, bytes=writer.total)

    def test_no_public_upload(self):
        self.api.model_info.return_value.private = False
        with patch.object(staging, "budget", return_value=self.fixture()):
            with self.assertRaisesRegex(ValueError, "private"):
                staging.stage(self.api, self.root, self.receipt())
        self.api.create_repo.assert_called_once_with(hub.TARGET, repo_type="model",
                                                    private=True, exist_ok=False)
        self.api.upload_folder.assert_not_called()

    def remote(self, corrupt=None):
        def info(repo, files_metadata=False, timeout=None):
            self.assertEqual(repo, hub.TARGET)
            files = [SimpleNamespace(rfilename=".gitattributes")]
            for p in self.root.iterdir():
                data = p.read_bytes()
                blob = hashlib.sha1(f"blob {len(data)}\0".encode()+data, usedforsecurity=False).hexdigest()
                lfs = SimpleNamespace(sha256=loader.digest(p)) if p.suffix == ".safetensors" else None
                if p.name == corrupt:
                    if lfs:
                        lfs.sha256 = "0"*64
                    else:
                        blob = "0"*40
                files.append(SimpleNamespace(rfilename=p.name, size=len(data), lfs=lfs, blob_id=blob))
            return SimpleNamespace(private=True, sha="new" if files_metadata else "old", siblings=files)
        self.api.model_info.side_effect = info
        self.api.upload_folder.return_value.oid = "new"

    def test_private_commit(self):
        self.remote()
        with patch.object(staging, "budget", return_value=self.fixture()):
            self.assertEqual(staging.stage(self.api, self.root, self.receipt()), "new")
        self.api.upload_folder.assert_called_once()
        self.assertEqual(self.api.upload_folder.call_args.kwargs["parent_commit"], "old")
        self.assertEqual(self.api.upload_folder.call_args.kwargs["repo_id"], hub.TARGET)

        receipt = json.loads((self.root / "receipt.json").read_text())
        self.assertEqual(receipt, json.loads((self.root / "verification.json").read_text()))
        self.assertEqual(receipt["layer_stats"], json.loads((self.root / "layer_stats.json").read_text()))
        self.assertEqual(receipt["aggregate"]["matrices"], 312)
        manifest = json.loads((self.root / "cathedral_manifest.json").read_text())
        self.assertEqual(len(manifest["shards"]), 2)
        self.assertLessEqual(manifest["weight_file_bpw"], 4.5)
        for k in ("nvml_avg_power_w", "energy_j_per_tok", "energy_tok_per_j", "energy_wh_run",
                  "gpu_temp_c", "throttle_mask", "unknown_bits", "energy_power_status"):
            self.assertEqual(receipt[k], receipt["power"][k])
        lines = (self.root / "SHA256SUMS").read_text().splitlines()
        sums = {name: h for h, name in (line.split() for line in lines)}
        self.assertEqual(sums, {p.name: loader.digest(p) for p in self.root.iterdir() if p.name != "SHA256SUMS"})
        self.assertEqual(receipt["file_sha256"], {k: v for k, v in sums.items()
                                                 if k not in ("receipt.json", "verification.json")})

    def test_bad_git_blob(self):
        self.remote("receipt.json")
        with patch.object(staging, "budget", return_value=self.fixture()):
            with self.assertRaisesRegex(ValueError, "blob mismatch"):
                staging.stage(self.api, self.root, self.receipt())

    def test_bad_lfs_digest(self):
        self.remote("model-00001.safetensors")
        with patch.object(staging, "budget", return_value=self.fixture()):
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                staging.stage(self.api, self.root, self.receipt())

    def test_missing_layer_or_shard(self):
        with patch.object(staging, "budget", return_value=self.fixture()):
            with self.assertRaisesRegex(ValueError, "layer stats"):
                staging.stage(self.api, self.root, dict(self.receipt(), layer_stats=[]))
            (self.root / "model-00001.safetensors").unlink()
            with self.assertRaisesRegex(ValueError, "shard inventory"):
                staging.stage(self.api, self.root, self.receipt())
        self.assertFalse(self.api.mock_calls)

    def test_no_assert(self):
        for module in (staging, hub, loader, rotation_probe, sys.modules[__name__]):
            nodes = ast.walk(ast.parse(Path(module.__file__).read_text()))
            self.assertFalse(any(isinstance(n, ast.Assert) for n in nodes))
