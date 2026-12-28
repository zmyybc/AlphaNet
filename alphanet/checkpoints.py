"""Load AlphaNet inference weights and export portable, tensor-only models.

An AlphaNet safetensors file binds its model settings to the weights. In
particular, the state dict alone cannot encode the phase and cutoff settings.
Only open PyTorch files from a trusted source.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from alphanet._files import atomic_output, same_input
from alphanet.config import All_Config, AlphaConfig
from alphanet.models.model import AlphaNetWrapper

FORMAT = "alphanet.inference.v1"
_ZBL = frozenset(f"model.fzbl_{key}" for key in ("w", "b", "alpha", "gamma", "A0", "E2"))
# a and b initialize learnable per-element tensors and are overwritten by
# strict weight loading. Training may have estimated them after reading JSON.
_RUNTIME = {"a", "b", "device", "dtype", "use_fused_ops", "compute_forces", "compute_stress"}


def _config(value):
    if isinstance(value, (str, Path)):
        with open(value, encoding="utf-8") as handle:
            value = json.load(handle)
    if isinstance(value, All_Config):
        value = value.model
    if isinstance(value, AlphaConfig):
        return value.model_copy(deep=True)
    if isinstance(value, Mapping):
        return AlphaConfig(**value.get("model", value))
    raise ValueError("Pass an AlphaConfig, All_Config, or model JSON file for a plain state dict")


def _read(path):
    if path.suffix == ".safetensors":
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            meta = handle.metadata() or {}
            if meta.get("format") != FORMAT or "model_config" not in meta:
                raise ValueError(f"Expected {FORMAT} metadata in {path.name}")
            settings = json.loads(meta["model_config"])
            if (
                not isinstance(settings, dict)
                or not {"smooth_angle", "smooth_cutoff"} <= settings.keys()
            ):
                raise ValueError("Incomplete AlphaNet model settings")
            unknown = set(settings) - AlphaConfig.model_fields.keys()
            if unknown:
                raise ValueError(f"Unsupported model settings: {sorted(unknown)}")
            state = {key: handle.get_tensor(key) for key in handle.keys()}
            return state, _config(settings)
    if path.suffix not in {".ckpt", ".pt", ".pth"}:
        raise ValueError(f"Unsupported checkpoint extension {path.suffix!r}")
    raw = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(raw, Mapping):
        raise ValueError("Expected a PyTorch state dict")
    state = raw.get("state_dict", raw.get("model", raw))
    if not isinstance(state, Mapping):
        raise ValueError("Missing model state dict")
    settings = raw.get("model_config")
    return state, _config(settings) if settings is not None else None


def load_weights(model, state, *, allow_legacy_zbl=True):
    """Load one complete model, accepting common DDP and Lightning prefixes.

    Some training exports omit all six constant ZBL buffers. In that
    case leave all six at their configured values. No parameter is optional.
    """
    clean = {}
    for name, value in state.items():
        if not isinstance(name, str) or not isinstance(value, torch.Tensor):
            raise ValueError("The model state must contain only named tensors")
        key = name.removeprefix("module.").removeprefix("_orig_mod.")
        if key.startswith("model.model."):
            key = key.removeprefix("model.")
        if not key.startswith("model."):
            key = "model." + key
        if key in clean:
            raise ValueError(f"Duplicate model tensor {key}")
        if not torch.isfinite(value).all().item():
            raise ValueError(f"Non-finite model tensor {key}")
        clean[key] = value

    expected = model.state_dict()
    missing = expected.keys() - clean.keys()
    unexpected = clean.keys() - expected.keys()
    if allow_legacy_zbl and missing == _ZBL:
        clean.update({key: expected[key] for key in missing})
        missing = set()
    if missing or unexpected:
        raise ValueError(
            f"Checkpoint does not match model. Missing {sorted(missing)}, unexpected {sorted(unexpected)}"
        )
    model.load_state_dict(clean, strict=True)


def check_model_settings(embedded, cfg):
    """Reject same-shape configuration changes that would alter the potential."""
    trained = _config(embedded)
    mismatches = [
        key
        for key in AlphaConfig.model_fields
        if key not in _RUNTIME and getattr(cfg, key) != getattr(trained, key)
    ]
    if mismatches:
        raise ValueError(f"Checkpoint configuration differs in {', '.join(mismatches)}")


def load_model(
    path,
    config=None,
    *,
    device="cpu",
    precision=None,
    phase_width=None,
    smooth_cutoff=None,
    cinf=None,
    moment_strength=None,
    moment_l3=None,
    moment_l4=None,
    normalized_fte=None,
):
    """Return an evaluation wrapper and its resolved AlphaConfig.

    A complete safetensors release needs no JSON file. If a configuration
    is supplied, reject changes that would silently alter the potential.
    An explicit phase_width overrides the embedded scalar phase map and
    changes the evaluated potential. smooth_cutoff can explicitly change the
    treatment of the cutoff sphere. cinf selects flat joins. moment_strength,
    moment_l3 and moment_l4 set the optional second, third and fourth shell
    moments. normalized_fte switches the feature interaction and message
    normalization. These overrides preserve all weight tensors.
    """
    path = Path(path)
    state, embedded = _read(path)
    cfg = embedded if config is None and embedded is not None else _config(config)
    if embedded is not None and config is not None:
        check_model_settings(embedded, cfg)
    changes = dict(
        phase_width=phase_width,
        smooth_cutoff=smooth_cutoff,
        cinf=cinf,
        moment_strength=moment_strength,
        moment_l3=moment_l3,
        moment_l4=moment_l4,
        normalized_fte=normalized_fte,
    )
    changes = {k: v for k, v in changes.items() if v is not None}
    if changes:
        cfg = AlphaConfig.model_validate({**cfg.model_dump(), **changes})
    if precision is not None:
        cfg.dtype = str(precision)
    if cfg.dtype not in ("32", "64"):
        raise ValueError("precision must be '32' or '64'")
    cfg.device = str(device)
    dtype = torch.float64 if cfg.dtype == "64" else torch.float32
    # Cast before loading so an FP64 checkpoint is never rounded through FP32.
    model = AlphaNetWrapper(cfg).to(dtype=dtype)
    load_weights(model, state, allow_legacy_zbl=path.suffix != ".safetensors")
    return model.eval().to(device=device), cfg


def export_model(
    source,
    output,
    config=None,
    *,
    overwrite=False,
    phase_width=None,
    smooth_cutoff=None,
    cinf=None,
    moment_strength=None,
    moment_l3=None,
    moment_l4=None,
    normalized_fte=None,
):
    """Write an inference-only safetensors file, dropping all trainer data."""
    output = Path(output)
    if output.suffix != ".safetensors":
        raise ValueError("Use a .safetensors output path")
    if same_input(output, source, config):
        raise ValueError("Choose an output different from the source checkpoint")
    if output.exists() and not overwrite:
        raise FileExistsError(output)
    model, cfg = load_model(
        source,
        config,
        phase_width=phase_width,
        smooth_cutoff=smooth_cutoff,
        cinf=cinf,
        moment_strength=moment_strength,
        moment_l3=moment_l3,
        moment_l4=moment_l4,
        normalized_fte=normalized_fte,
    )
    settings = cfg.model_dump(mode="json", exclude={"device"})
    weights = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    metadata = {
        "format": FORMAT,
        "model_config": json.dumps(settings, sort_keys=True, separators=(",", ":")),
    }
    with atomic_output(output, overwrite=overwrite) as temporary:
        save_file(weights, str(temporary), metadata=metadata)
