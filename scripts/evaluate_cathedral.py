"""Evaluate a cold reload before private staging."""
from contextlib import contextmanager
import gc
import hashlib
import os
from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
import threading
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cathedral as codec
from cathedral import require
import vision_smoke as vision

from load_cathedral import Writer, load
from hub_check import REPO, REV, TARGET, preflight
from stage_cathedral import N, model_quality, prepare, stage, summarize

WIKI = "b08601e04326c79dfdd32d625aee71d232d685c3"
CHUNK = 512
SAMPLE_NS = 8_000_000  # Aim for 125 Hz to leave scheduling margin above 95 Hz.


def emit(**data):
    print(json.dumps(data, allow_nan=False), flush=True)


def energy_summary(readings, known):
    require(len(readings) >= 2, "missing samples")
    elapsed = (readings[-1][0] - readings[0][0]) / 1e9
    energy = 0.
    mask = 0
    for i, (stamp, mw, temp, reasons) in enumerate(readings):
        require(mw > 0 and temp > 0 and reasons >= 0, "invalid NVML")
        mask |= reasons
        if i:
            dt = stamp - readings[i-1][0]
            require(dt > 0, "invalid clock")
            energy += dt * readings[i-1][1] / 1e12
    return dict(joules_zoh=energy, samples=len(readings), sample_hz=(len(readings)-1)/elapsed,
                nvml_avg_power_w=energy/elapsed, energy_j_per_tok=energy/N, energy_tok_per_j=N/energy,
                energy_wh_run=energy/3600, gpu_temp_c=max(r[2] for r in readings),
                throttle_mask=mask, unknown_bits=mask & ~known,
                energy_power_status="UNCONTROLLED_H200_NOT_CLAIMED",
                scope="capture through cold reload, KL and OCR per held token")


@contextmanager
def power(root):
    import pynvml as nv

    nv.nvmlInit()
    handle = nv.nvmlDeviceGetHandleByIndex(0)
    stop = threading.Event()
    readings = []
    failures = []

    def sample():
        try:
            target = time.monotonic_ns()
            while not stop.is_set():
                readings.append((time.monotonic_ns(), nv.nvmlDeviceGetPowerUsage(handle),
                                 nv.nvmlDeviceGetTemperature(handle, nv.NVML_TEMPERATURE_GPU),
                                 nv.nvmlDeviceGetCurrentClocksEventReasons(handle)))
                target += SAMPLE_NS
                # Skip missed intervals instead of manufacturing catch-up samples.
                now = time.monotonic_ns()
                if target < now:
                    target += ((now-target)//SAMPLE_NS + 1)*SAMPLE_NS
                stop.wait((target-now)/1e9)
        except Exception as exc:
            failures.append(exc)

    report = dict(gpu=nv.nvmlDeviceGetName(handle), driver=nv.nvmlSystemGetDriverVersion(),
                  power_limit_mw=nv.nvmlDeviceGetEnforcedPowerLimit(handle))
    worker = threading.Thread(target=sample)
    worker.start()
    try:
        yield report
    finally:
        stop.set()
        worker.join()
        nv.nvmlShutdown()
        if readings:
            report.update(energy_summary(readings, nv.nvmlClocksEventReasonAll))
            report["peak_bytes"] = torch.cuda.max_memory_allocated()
            emit(power=report)
    require(not failures and len(readings) >= 2, "incomplete telemetry")
    with (root / "power.jsonl").open("w") as f:
        for row in readings:
            f.write(json.dumps(row) + "\n")


def panels(tokenizer, validation, test):
    """Separate source splits and normalized documents. Reject shared 32-token runs."""
    seen = set()
    result = []
    for rows in (validation, test):
        tokens = []
        for text in rows:
            key = " ".join(text.casefold().split())
            if len(key) < 80 or key in seen:
                continue
            seen.add(key)
            tokens.extend(tokenizer.encode(text, add_special_tokens=False))
            if len(tokens) >= N:
                break
        require(len(tokens) >= N, "short split")
        result.append(tokens[:N])

    def spans(ids):
        return {tuple(ids[i:i+32]) for i in range(len(ids)-31)}

    require(spans(result[0]).isdisjoint(spans(result[1])), "shared token span")
    return tuple(torch.tensor(ids).view(-1, CHUNK) for ids in result)


def data(tokenizer):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    def rows(split):
        path = hf_hub_download("Salesforce/wikitext", f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet",
                               repo_type="dataset", revision=WIKI)
        return pq.read_table(path).column("text").to_pylist()

    return panels(tokenizer, rows("validation"), rows("test"))


def tap(name):
    # These pairs have identical inputs in the pinned architecture.
    return name.replace("mlp.gate_proj", "mlp.up_proj").replace("self_attn.gate_proj", "self_attn.q_proj")


def capture(model, cal, held, folder):
    """Use local scratch disk for frozen BF16 inputs and teacher logits."""
    def save(name):
        def hook(module, inputs):
            x = inputs[0].detach().cpu().contiguous()
            require(x.dtype == torch.bfloat16, "unexpected activation dtype")
            with (folder / (split + name)).open("ab") as out:
                out.write(x.view(torch.uint8).numpy())
        return hook

    hooks = []
    for name, module in model.named_modules():
        if codec.policy(name + ".weight")[1] and tap(name) == name:
            hooks.append(module.register_forward_pre_hook(save(name)))
    require(len(hooks) == 52 * 4, "tap count")
    try:
        for split, ids in (("cal", cal), ("held", held)):
            start = time.monotonic()
            for i, batch in enumerate(ids.split(2)):
                logits = model(input_ids=batch.cuda(), use_cache=False).logits
                if split == "held":
                    torch.save(logits.cpu(), folder / f"teacher-{i}")
            emit(capture=split, seconds=time.monotonic()-start)
    finally:
        for hook in hooks:
            hook.remove()


def fingerprint(model):
    return {name: hashlib.sha256(w.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()
            for name, w in model.named_parameters()}


def apply(model, folder, root):
    writer = Writer(root)
    scores, gauges, layer_stats = {}, {}, []
    start = time.monotonic()
    params = dict(model.named_parameters())
    layout = codec.budget()
    index = json.loads((codec.ROOT / "models/bf16/model.safetensors.index.json").read_text())
    require(params.keys() == index["weight_map"].keys(), "parameter set mismatch")
    require(sum(w.numel() for w in params.values()) == layout["parameters"], "parameter count")
    measured = 0
    # Pilot the protected entry and first global layer before the other matrices.
    layers = [0, 3] + [i for i in range(52) if i not in (0, 3)]
    targets = {i: [n for n in params if n.startswith(f"model.language_model.layers.{i}.")
                   and codec.policy(n)[1]] for i in layers}
    names = [n for group in targets.values() for n in group]
    names += sorted(params.keys() - set(names))
    for name in names:
        w = params[name]
        bits, dyadic = codec.policy(name)
        require(w.dtype == torch.bfloat16, "unexpected weight dtype")
        if dyadic:
            def panel(split):
                path = folder / (split + tap(name.removesuffix(".weight")))
                size = N * w.size(1)
                require(path.stat().st_size == size * 2, "incomplete capture")
                return torch.from_file(str(path), size=size, dtype=w.dtype).view(N, -1).cuda()

            layer = int(name.split(".")[3])
            group = targets[layer]
            if name == group[0]:
                layer_start = time.monotonic()
            matrix_start = time.monotonic()
            emit(matrix=name, bits=bits)
            gauges[name] = {}
            packed, errors = codec.quantize(w, panel("cal"), panel("held"), bits,
                                            telemetry=gauges[name])
            scores[name] = errors
            writer.add(name, packed)
            measured += packed.nbytes()
            w.copy_(packed.decode().transpose(0, 1).flatten(1))
            emit(matrix=name, held=errors, bytes=packed.nbytes(), gauge=gauges[name],
                 seconds=time.monotonic()-matrix_start)
            if name == group[-1]:
                stats = summarize({n: scores[n] for n in group}, {n: gauges[n] for n in group})
                now = time.monotonic()
                record = dict(progress=f"layer {len(layer_stats)+1}/{len(layers)}", layer_id=layer,
                              elapsed_s=now-start, layer_s=now-layer_start, mean=stats["mean"],
                              nonzero_k_pct=100*stats["nonzero_gauge_frac"],
                              vram_mib=torch.cuda.memory_allocated() / 2**20)
                layer_stats.append(stats | record)
                emit(**record)
                if layer == layers[-1]:
                    emit(aggregate=model_quality(scores, gauges))
        elif bits < 16:
            # Bounded static packing, concatenate only compressed streams on CPU.
            blocks = []
            for part in w.split(4096):
                packed = codec.static_pack(part, bits)
                measured += packed.nbytes()
                blocks.append((packed.low.cpu(), packed.high.cpu() if bits == 5 else None,
                               packed.scale.cpu()))
                part.copy_(packed.decode().flatten(1))
            lows, highs, scales = zip(*blocks)
            writer.add(name, codec.Packed(torch.cat(lows), torch.cat(highs) if bits == 5 else None,
                                          torch.cat(scales), None))
            del blocks, lows, highs, scales
        else:
            writer.add(name, w)
            measured += w.nbytes
        require(torch.isfinite(w).all(), "nonfinite reconstructed matrix")
    require(measured == layout["bytes"] and 8*measured <= 4.5*layout["parameters"], "budget")
    require(writer.total == measured, "writer size")
    writer.finish()
    emit(layout=layout)
    return dict(layout=layout, held=scores, gauges=gauges, layer_stats=layer_stats,
                source_commit=os.environ["SOURCE_COMMIT"])


def compare(model, held, folder):
    total = 0.
    for i, batch in enumerate(held.split(2)):
        teacher = torch.load(folder / f"teacher-{i}", weights_only=True, map_location="cuda")
        ref = teacher.float().log_softmax(-1)
        test = model(input_ids=batch.cuda(), use_cache=False).logits.float().log_softmax(-1)
        total += float((ref.exp() * (ref-test)).sum(dtype=torch.float64))
    kld = total / held.numel()
    emit(held_tokens=held.numel(), mean_forward_kl=kld)
    require(-1e-6 <= kld <= 0.07, "KL regression")
    return kld


@torch.inference_mode()
def run(root, folder):
    from transformers import AutoProcessor, MuseGlimmerForConditionalGeneration
    from PIL import Image
    from huggingface_hub import hf_hub_download, HfApi

    api = HfApi(token=True)
    preflight(api)
    require(torch.cuda.device_count() == 1 and "H200" in torch.cuda.get_device_name(), "H200-only experimental evaluation: requires one H200 (Run 4 peak 80.4 GB); RTX 3080 8 GiB unsupported")
    torch.manual_seed(20261220)
    for filename, digest in (
        ("tokenizer.json", "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d"),
        ("config.json", "31b40c168a3f00c9ad4c4c480733b3329a11223fdd50b95d286350b3098cb30e"),
        ("model.safetensors.index.json", "4f2dfe74a36e18dc6ce8f2a45e9c44eb4bd513d689a37c0c17c0385add651780"),
    ):
        path = hf_hub_download(REPO, filename, revision=REV)
        require(hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, "wrong checkpoint")
    prepare(root)
    processor = AutoProcessor.from_pretrained(root, local_files_only=True)
    require(len(processor.tokenizer) == 202048 and processor.image_token_id == 200092
            and processor.tokenizer.convert_tokens_to_ids("<|eot|>") == 200008, "tokenizer mismatch")
    cal, held = data(processor.tokenizer)
    emit(revision=REV, cal=N, held=N, shared_32grams=0)
    start = time.monotonic()
    model = MuseGlimmerForConditionalGeneration.from_pretrained(
        REPO, revision=REV, dtype=torch.bfloat16, device_map="cuda").eval()
    emit(download_and_load_s=time.monotonic()-start)
    baseline = ocr(model, processor, Image, "bf16")
    emit(bf16_exact=sum(a == b for a, b in zip(baseline, vision.CASES)),
         total=len(baseline), case0_exact=baseline[0] == vision.CASES[0])
    vision.baseline_gate(baseline)
    with power(root) as telemetry:
        capture(model, cal, held, folder)
        receipt = apply(model, folder, root)
        expected = fingerprint(model)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        model, processor = load(root)
        require(expected == fingerprint(model), "cold reload mismatch")
        emit(reload_exact=True)
        receipt.update(reload_exact=True, parameter_sha256=expected, mean_forward_kl=compare(model, held, folder),
                       held_tokens=held.numel(),
                       ocr_prompt="prefill assistant to=user", ocr_max_new_tokens=vision.MAX_NEW_TOKENS)
        quant_records = ocr(model, processor, Image, "reload")
        receipt.update(vision.paired_gate(baseline, quant_records))
        torch.cuda.synchronize()
    receipt["power"] = telemetry
    emit(quant_exact=receipt["quant_exact"], staging=TARGET)
    oid = stage(api, root, receipt)
    emit(evaluation="pass", private_repo=TARGET, commit=oid)


def ocr(model, processor, Image, phase):
    # Glimmer has no thinking switch. Prefill only the template's final
    # recipient header. All answer bytes and the end of turn must be generated.
    template = vision.direct_template(processor.chat_template)

    def answer(i):
        pic = Image.open(BytesIO(vision.image(i))).convert("RGB")
        messages = [dict(role="user", content=[dict(type="text", text=vision.PROMPT),
                                               dict(type="image", image=pic)])]
        batch = processor.apply_chat_template(
            messages, chat_template=template, reasoning_effort="low", add_generation_prompt=True,
            tokenize=True, return_dict=True, return_tensors="pt").to(model.device)
        require(batch.input_ids[0, -len(vision.FINAL_IDS):].tolist() == vision.FINAL_IDS,
                "unexpected Muse final prompt")
        output = model.generate(**batch, do_sample=False, max_new_tokens=vision.MAX_NEW_TOKENS,
                                eos_token_id=[200001, 200008])
        ids = output[0, batch.input_ids.size(1):].tolist()
        decoded = processor.tokenizer.decode(ids, skip_special_tokens=False,
                                             clean_up_tokenization_spaces=False)
        try:
            text = vision.generated_text(vision.FINAL_HEADER + decoded)
        except ValueError:
            text = None
        if text != vision.CASES[i]:
            emit(ocr_phase=phase, case=i, expected=vision.CASES[i], parsed=text,
                 decoded=repr(decoded), generated=len(ids), last_id=ids[-1] if ids else None,
                 max_new_tokens=vision.MAX_NEW_TOKENS, hit_limit=len(ids) == vision.MAX_NEW_TOKENS)
        return text

    return [answer(i) for i in range(len(vision.CASES))]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp) / "export", Path(tmp))
