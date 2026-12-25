"""Compare Swift v5 continuation fixtures with the upstream PyTorch prefix and DiT."""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, safe_open
from torch import nn

from irodori_tts.model import (
    Conditions, DiffusionBlock, LatentEncoder, ModelConfig, RMSNorm,
    TextToLatentRFDiT, _timestep_mlp,
)


def sampler(path, steps, meanflow):
    # Use only the upstream modules after text and speaker conditioning.
    # This avoids loading a second language model or fetching its tokenizer.
    with safe_open(path, framework="pt") as weights:
        config = json.loads(weights.metadata()["config_json"])
        c = ModelConfig(**{k: v for k, v in config.items() if k in ModelConfig.__dataclass_fields__})
        with torch.device("meta"):
            model = TextToLatentRFDiT.__new__(TextToLatentRFDiT)
            nn.Module.__init__(model)
            model.cfg = c
            model.gradient_checkpointing = False
            model.gradient_checkpointing_store_every = 0
            model.cond_module = _timestep_mlp(c)
            model.delta_cond_module = _timestep_mlp(c) if meanflow else None
            model.prefix_encoder = LatentEncoder(
                in_dim=c.latent_dim * c.prefix_patch_size, dim=c.prefix_dim,
                layers=c.prefix_layers, heads=c.prefix_heads, mlp_ratio=c.prefix_mlp_ratio,
                norm_eps=c.norm_eps, dropout=c.dropout,
            )
            model.prefix_norm = RMSNorm(c.prefix_dim, eps=c.norm_eps)
            model.in_proj = nn.Linear(c.latent_dim, c.model_dim)
            model.blocks = nn.ModuleList(DiffusionBlock(c) for _ in range(c.num_layers))
            model.out_norm = RMSNorm(c.model_dim, eps=c.norm_eps)
            model.out_proj = nn.Linear(c.model_dim, c.latent_dim * (1 if meanflow else steps))
        model.load_state_dict({k: weights.get_tensor(k) for k in model.state_dict()}, assign=True)
    return model.eval()


@torch.no_grad()
def compare(root, name, steps):
    meanflow = name == "MF"
    model = sampler(root / f"{name}.safetensors", steps, meanflow)
    c = model.cfg
    data = load_file(root / f"{name}-probe.safetensors")
    history = data["history"]
    prefix, _, positions, start = model.encode_prefix(
        history, torch.ones(history.shape[:2], dtype=torch.bool)
    )
    prefix_error = (prefix - data["prefix"]).norm() / prefix.norm()
    data["prefix"] = prefix
    args = []
    for key, width in [("text", c.text_dim), ("speaker", c.speaker_dim), ("voice", c.caption_dim),
                       ("style", c.caption_dim), ("prefix", c.prefix_dim)]:
        value = data.get(key, torch.zeros((1, 1, width)))
        args.extend([value, torch.full(value.shape[:2], key in data, dtype=torch.bool)])
    conditions = Conditions(*args, positions, start)
    kv = model.project_context(conditions)
    x = data["x"]
    mask = torch.ones(x.shape[:2], dtype=torch.bool)
    if meanflow:
        times = torch.linspace(1, 0, steps + 1)
    else:
        times = torch.cos(torch.arange(129, dtype=torch.float64) * torch.pi / 256).float()[::128 // steps]
        times[-1] = 0
    for i in range(steps):
        delta = times[i:i+1] - times[i+1:i+2]
        velocity = model.velocity(x, times[i:i+1], conditions, mask,
                                  delta_t=delta if meanflow else None, context_kv=kv)
        if not meanflow:
            velocity = velocity.reshape(1, -1, steps, c.latent_dim)[:, :, i]
        x = x - delta * velocity
    error = (x - data["output"]).norm() / x.norm()
    print(f"{name}  prefix {prefix_error:.4g}  latent {error:.4g}", flush=True)
    if not (prefix_error < 1e-3 and error < 1e-3):
        raise AssertionError(f"{name} exceeds relative L2 tolerance")


if __name__ == "__main__":
    torch.set_num_threads(6)
    for variant, count in [("2step", 2), ("4step", 4), ("MF", 4)]:
        compare(Path(sys.argv[1]), variant, count)
