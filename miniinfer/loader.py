import json
from pathlib import Path
from safetensors.torch import load_file
import torch


def load_config(model_dir):
    with open(Path(model_dir) / "config.json", "r", encoding="utf-8") as f:
        return json.load(f)


def load_weights(model_dir, dtype=torch.float32, device="cpu"):
    model_dir = Path(model_dir)
    single = model_dir / "model.safetensors"
    if single.exists():
        # device 直接传给 safetensors：省掉一次 CPU→GPU 拷贝和一份峰值内存
        sd = load_file(str(single), device=str(device))
    else:
        index = model_dir / "model.safetensors.index.json"
        with open(index, encoding="utf-8") as f:
            shards = sorted(set(json.load(f)["weight_map"].values()))
        sd = {}
        for name in shards:
            sd.update(load_file(str(model_dir / name), device=str(device)))
    return {k: v.to(dtype) for k, v in sd.items()}
