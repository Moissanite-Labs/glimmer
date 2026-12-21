"""Local packed Muse loader. Reconstruct BF16 one tensor at a time."""
import hashlib
import json
from pathlib import Path
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cathedral import GROUP, Packed, policy, require

FORMAT = "siliglimmer-cathedral-v1"
INDEX = "model.safetensors.index.json"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Writer:
    def __init__(self, root, limit=1 << 30):
        self.root, self.limit = root, limit
        self.pending, self.files = {}, {}
        self.size = self.total = self.number = 0

    def add(self, name, value):
        fields = {"": value} if isinstance(value, torch.Tensor) else {
            "." + k: v for k, v in vars(value).items() if v is not None}
        size = sum(v.nbytes for v in fields.values())
        if self.pending and self.size + size > self.limit:
            self.flush()
        for suffix, tensor in fields.items():
            key = name + suffix
            require(key not in self.files and key not in self.pending, "duplicate tensor")
            self.pending[key] = tensor.detach().to("cpu", copy=True).contiguous()
        self.size += size
        self.total += size

    def flush(self):
        if self.pending:
            self.number += 1
            filename = f"model-{self.number:05d}.safetensors"
            save_file(self.pending, self.root / filename, metadata={"format": "pt"})
            self.files.update(dict.fromkeys(self.pending, filename))
            self.pending.clear()
            self.size = 0

    def finish(self):
        self.flush()
        index = dict(metadata=dict(total_size=self.total), weight_map=self.files)
        (self.root / INDEX).write_text(json.dumps(index, sort_keys=True))
        spec = dict(format=FORMAT, group_size=GROUP, compute_dtype="bfloat16",
                    loader="load_cathedral.load", layout="low nibble first, optional fifth bit LSB first",
                    powers="signed exponent + 4, low nibble first", scale_dtype="bfloat16",
                    dyadic_axes=["input_group", "output_row", "packed_channel"],
                    static_axes=["output_row", "input_group", "packed_channel"],
                    power_axes=["input_group", "singleton_row", "packed_channel"])
        (self.root / "quantization_config.json").write_text(json.dumps(spec, indent=2))


def restore(model, directory, device):
    root = Path(directory)
    spec = json.loads((root / "quantization_config.json").read_text())
    require(spec["format"] == FORMAT and spec["group_size"] == GROUP, "unsupported codec")
    index = json.loads((root / INDEX).read_text())
    mapping = index["weight_map"]
    params = dict(model.named_parameters())
    todo = {}
    expected = set()
    for name in params:
        bits, dyadic = policy(name)
        keys = [name] if bits == 16 else [name+".low", name+".scale"]
        if bits == 5:
            keys.append(name+".high")
        if dyadic:
            keys.append(name+".powers")
        expected.update(keys)
        shard = mapping[keys[0]]
        require(Path(shard).name == shard and shard.endswith(".safetensors")
                and all(mapping[k] == shard for k in keys), "invalid shard")
        todo.setdefault(shard, []).append(name)
    require(expected == mapping.keys(), "unexpected weights")
    size = 0
    for filename, names in todo.items():
        with safe_open(root / filename, framework="pt", device="cpu") as f:
            require(set(f.keys()) == {k for k, v in mapping.items() if v == filename}, "shard mismatch")
            for name in names:
                bits, dyadic = policy(name)
                if bits == 16:
                    value = f.get_tensor(name).to(device, copy=True)
                    require(value.dtype == torch.bfloat16, "invalid passthrough")
                    size += value.nbytes
                else:
                    def get(field):
                        return f.get_tensor(name+"."+field).to(device)
                    packed = Packed(get("low"), get("high") if bits == 5 else None,
                                    get("scale"), get("powers") if dyadic else None)
                    size += packed.nbytes()
                    # Static tables can exceed a billion elements.
                    if dyadic:
                        value = packed.decode().transpose(0, 1).flatten(1).bfloat16()
                    else:
                        value = torch.empty(params[name].shape, device=device, dtype=torch.bfloat16)
                        for start in range(0, len(value), 4096):
                            rows = slice(start, start + 4096)
                            high = None if bits == 4 else packed.high[rows]
                            part = Packed(packed.low[rows], high, packed.scale[rows], None)
                            value[rows].copy_(part.decode().flatten(1))
                require(value.shape == params[name].shape and torch.isfinite(value).all(), "invalid weight")
                parent, field = name.rsplit(".", 1)
                setattr(model.get_submodule(parent), field, torch.nn.Parameter(value, requires_grad=False))
    require(size == index["metadata"]["total_size"], "size mismatch")
    return model.to(device).eval()


def load(directory, device="cuda"):
    """Return (model, processor) without downloading upstream model weights."""
    from accelerate import init_empty_weights
    from transformers import AutoProcessor, GenerationConfig, MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

    root = Path(directory)
    config = MuseGlimmerConfig.from_pretrained(root, local_files_only=True)
    with init_empty_weights(include_buffers=False):
        model = MuseGlimmerForConditionalGeneration(config)
    model.generation_config = GenerationConfig.from_pretrained(root, local_files_only=True)
    processor = AutoProcessor.from_pretrained(root, local_files_only=True)
    return restore(model, root, device), processor
