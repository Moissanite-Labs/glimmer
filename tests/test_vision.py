"""Offline Muse chat template, greedy generation and exact-answer checks."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import jinja2
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_cathedral as job
import vision_smoke as vision


class Vision(unittest.TestCase):
    def test_pinned_template(self):
        root = ROOT / "models/bf16"
        template = (root / "chat_template.jinja").read_text()
        # Generation span markers only annotate the assistant mask.
        def render(source, messages, generate=True, **kwargs):
            plain = source.replace("{%- generation %}", "").replace("{%- endgeneration %}", "")
            return jinja2.Template(plain).render(messages=messages, add_generation_prompt=generate,
                                                 bos_token="<|begin_of_text|>", **kwargs)
        messages = vision.request(0)["messages"]
        default = render(template, messages)
        self.assertIn("Reasoning strength: 512.", default)
        self.assertEqual(default, render(template, messages, enable_thinking=False))
        low = render(template, messages, reasoning_effort="low")
        self.assertIn("Reasoning strength: 8.", low)
        self.assertTrue(low.endswith("<|patch|><|eot|><|start|>assistant"))
        direct = render(vision.direct_template(template), messages, reasoning_effort="low")
        self.assertEqual(direct, low + " to=user<|message|>")
        reply = dict(role="assistant", content="000841", reasoning_content="check")
        turn = render(template, messages + [reply], False, reasoning_effort="low")
        self.assertTrue(turn.startswith(low))
        self.assertEqual(vision.generated_text(turn[len(low):]), "000841")
        ids = json.loads((root / "generation_config.json").read_text())
        self.assertEqual(ids["eos_token_id"], [200001, 200008])
        specials = json.loads((root / "tokenizer_config.json").read_text())["extra_special_tokens"]
        self.assertEqual([specials[i] for i in (7, 8, 22, 23)],
                         ["<|eom|>", "<|eot|>", "<|start|>", "<|message|>"])

    def test_final_recipient_only(self):
        block = " to=self<|message|>other\n000841<|eom|><|start|>assistant"
        final = " to=user<|message|>43-907<|eot|>"
        self.assertEqual(vision.generated_text(block*2 + block.replace("self", "commentary") + final),
                         "43-907")
        for bad in (block, block+final[:-7], final*2, final+" ", block.replace("self", "tool")+final,
                    final.replace("<|eot|>", "<|end_of_text|>"), final.replace("43-907", "")):
            with self.assertRaises(ValueError) as caught:
                vision.generated_text(bad)
            self.assertIn(repr(bad), str(caught.exception))

    def test_both_ocr_phases(self):
        class Batch(dict):
            input_ids = torch.tensor([vision.FINAL_IDS])

            def to(self, device):
                return self

        processor = Mock(chat_template="template")
        processor.apply_chat_template.return_value = Batch()
        model = Mock(device="cpu")
        model.generate.return_value = torch.tensor([vision.FINAL_IDS + [123, 200008]])
        answers = [s + "<|eot|>" for s in vision.CASES]
        processor.tokenizer.decode.side_effect = answers
        self.assertEqual(job.ocr(model, processor, Mock(), "bf16"), list(vision.CASES))
        model.generate.assert_called_with(do_sample=False, max_new_tokens=512, eos_token_id=[200001, 200008])
        self.assertEqual(processor.apply_chat_template.call_args.kwargs["reasoning_effort"], "low")
        answers[0:2] = ["incomplete\n", "wrong<|eot|>"]
        processor.tokenizer.decode.side_effect = answers
        log = StringIO()
        with redirect_stdout(log):
            records = job.ocr(model, processor, Mock(), "reload")
        self.assertEqual(len(records), 12)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            vision.paired_gate(list(vision.CASES), records)
        rows = [json.loads(s) for s in log.getvalue().splitlines()]
        self.assertEqual([r["parsed"] for r in rows], [None, "wrong"])
        self.assertEqual([r["decoded"] for r in rows], list(map(repr, answers[:2])))
        self.assertEqual(rows[0]["ocr_phase"], "reload")
        self.assertEqual(rows[0]["last_id"], 200008)
        self.assertEqual(rows[0]["generated"], 2)
        Batch.input_ids = torch.tensor([[1]])
        with self.assertRaisesRegex(ValueError, "final prompt"):
            job.ocr(model, processor, Mock(), "bf16")

    def test_paired_gate_boundaries(self):
        exact = list(vision.CASES)
        self.assertEqual(vision.paired_gate(exact, exact)["paired_identical"], 12)
        baseline = exact.copy()
        baseline[6] = "43-987"
        metrics = vision.paired_gate(baseline, baseline.copy())
        self.assertEqual((metrics["bf16_exact"], metrics["quant_exact"], metrics["bf16_correct_retained"]), (11, 11, 11))
        quant = baseline.copy()
        quant[1] = "wrong"
        self.assertEqual(vision.paired_gate(baseline, quant)["bf16_correct_retained"], 10)
        quant[2] = "wrong"
        with self.assertRaisesRegex(ValueError, "fidelity"):
            vision.paired_gate(baseline, quant)
        for side in (0, 1):
            pair = [exact.copy(), exact.copy()]
            pair[side][0] = "wrong"
            with self.assertRaises(ValueError):
                vision.paired_gate(*pair)
        bad = exact.copy()
        bad[1:5] = ["wrong"] * 4
        with self.assertRaisesRegex(ValueError, "sanity"):
            vision.baseline_gate(bad)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            vision.baseline_gate(exact[:-1] + [None])

    def test_retained_gate_independent_of_total(self):
        baseline = list(vision.CASES)
        baseline[6] = "43-987"
        quant = list(vision.CASES)
        quant[1:3] = ["wrong", "wrong"]
        with self.assertRaisesRegex(ValueError, "fidelity"):
            vision.paired_gate(baseline, quant)
