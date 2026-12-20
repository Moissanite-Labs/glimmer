"""One-device evaluation only. No Hub writes or persistent weight files."""
from contextlib import contextmanager
import hashlib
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

REPO = "meta-models/Muse-Glimmer-1.5-30B"
REV = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"
WIKI = "b08601e04326c79dfdd32d625aee71d232d685c3"
N = 16384
CHUNK = 512


def emit(**data):
    print(json.dumps(data, allow_nan=False), flush=True)


@contextmanager
def power():
    import pynvml as nv

    nv.nvmlInit()
    handle = nv.nvmlDeviceGetHandleByIndex(0)
    stop = threading.Event()
    readings = []
    failures = []

    def sample():
        try:
            while not stop.is_set():
                t = time.monotonic_ns()
                mw = nv.nvmlDeviceGetPowerUsage(handle)
                require(mw > 0, "missing power")
                readings.append((t, mw))
                if len(readings) % 100 == 0:
                    emit(nvml_ns_mw=readings[-100:])
                stop.wait(0.1)
        except Exception as exc:
            failures.append(exc)

    emit(gpu=nv.nvmlDeviceGetName(handle), driver=nv.nvmlSystemGetDriverVersion(),
         power_limit_mw=nv.nvmlDeviceGetEnforcedPowerLimit(handle))
    worker = threading.Thread(target=sample)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join()
        nv.nvmlShutdown()
        if len(readings) % 100:
            emit(nvml_ns_mw=readings[-(len(readings) % 100):])
        energy = sum((b-a)*mw for (a, mw), (b, _) in zip(readings, readings[1:])) / 1e12
        emit(joules_zoh=energy, samples=len(readings), peak_bytes=torch.cuda.max_memory_allocated())
    require(not failures and len(readings) >= 2, "incomplete telemetry")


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
                out.write(x.view(torch.uint8).numpy().tobytes())
        return hook

    hooks = []
    for name, module in model.named_modules():
        if codec.policy(name + ".weight")[1] and tap(name) == name:
            hooks.append(module.register_forward_pre_hook(save(name)))
    require(len(hooks) == 52 * 4, "tap count")
    try:
        for split, ids in (("cal", cal), ("held", held)):
            for i, batch in enumerate(ids.split(2)):
                logits = model(input_ids=batch.cuda(), use_cache=False).logits
                if split == "held":
                    torch.save(logits.cpu(), folder / f"teacher-{i}")
    finally:
        for hook in hooks:
            hook.remove()


def apply(model, folder):
    params = dict(model.named_parameters())
    layout = codec.budget()
    index = json.loads((codec.ROOT / "models/bf16/model.safetensors.index.json").read_text())
    require(params.keys() == index["weight_map"].keys(), "parameter set mismatch")
    require(sum(w.numel() for w in params.values()) == layout["parameters"], "parameter count")
    measured = 0
    # Pilot the protected entry and first global layer before the other matrices.
    layers = [0, 3] + [i for i in range(52) if i not in (0, 3)]
    names = [n for i in layers for n in params if n.startswith(f"model.language_model.layers.{i}.")]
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

            emit(matrix=name, bits=bits)
            packed, errors = codec.quantize(w, panel("cal"), panel("held"), bits)
            measured += packed.nbytes()
            w.copy_(packed.decode().transpose(0, 1).flatten(1))
            emit(held=errors, bytes=packed.nbytes())
        elif bits < 16:
            for part in w.split(4096):
                packed = codec.static_pack(part, bits)
                measured += packed.nbytes()
                part.copy_(packed.decode().flatten(1))
        else:
            measured += w.nbytes
        require(torch.isfinite(w).all(), "nonfinite reconstructed matrix")
    require(measured == layout["bytes"] and 8*measured <= 4.5*layout["parameters"], "budget")
    emit(layout=layout)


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


@torch.inference_mode()
def run():
    from transformers import AutoProcessor, MuseGlimmerForConditionalGeneration
    from PIL import Image
    from huggingface_hub import hf_hub_download

    require(torch.cuda.device_count() == 1 and "H200" in torch.cuda.get_device_name(), "expected one H200")
    torch.manual_seed(20261220)
    for filename, digest in (
        ("tokenizer.json", "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d"),
        ("config.json", "31b40c168a3f00c9ad4c4c480733b3329a11223fdd50b95d286350b3098cb30e"),
        ("model.safetensors.index.json", "4f2dfe74a36e18dc6ce8f2a45e9c44eb4bd513d689a37c0c17c0385add651780"),
    ):
        path = hf_hub_download(REPO, filename, revision=REV)
        require(hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, "wrong checkpoint")
    processor = AutoProcessor.from_pretrained(REPO, revision=REV)
    cal, held = data(processor.tokenizer)
    emit(revision=REV, cal=N, held=N, shared_32grams=0)
    model = MuseGlimmerForConditionalGeneration.from_pretrained(
        REPO, revision=REV, dtype=torch.bfloat16, device_map="cuda").eval()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        capture(model, cal, held, folder)
        apply(model, folder)
        compare(model, held, folder)

    def answer(i):
        pic = Image.open(BytesIO(vision.image(i))).convert("RGB")
        messages = [dict(role="user", content=[dict(type="text", text=vision.PROMPT),
                                               dict(type="image", image=pic)])]
        batch = processor.apply_chat_template(messages, reasoning_effort="low", add_generation_prompt=True,
                                               tokenize=True, return_dict=True, return_tensors="pt").to("cuda")
        output = model.generate(**batch, do_sample=False, max_new_tokens=512)
        ids = output[0, batch.input_ids.size(1):]
        return vision.generated_text(processor.tokenizer.decode(ids, skip_special_tokens=False,
                                                                  clean_up_tokenization_spaces=False))
    emit(**vision.evaluate(answer))


if __name__ == "__main__":
    with power():
        run()
    emit(evaluation="pass")
