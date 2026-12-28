"""ASE/JAX inference from the same AlphaNet weights used by PyTorch."""

from alphanet.checkpoints import load_model
from alphanet.infer._jax_ase import JaxCalculator
from alphanet.models.jax_inference import energy


class AlphaNetCalculator(JaxCalculator):
    """Read release safetensors or a trusted PyTorch state dict with its JSON."""

    def __init__(
        self, ckpt_path, config=None, device="cpu", precision="32", phase_width=None, **kwargs
    ):
        super().__init__(**kwargs)
        model, self.config = load_model(
            ckpt_path, config, device="cpu", precision=precision, phase_width=phase_width
        )
        cfg = self.config
        if (
            cfg.readout != "sum"
            or cfg.reduce_mode != "sum"
            or cfg.use_sigmoid
            or cfg.output_dim not in (0, 1)
        ):
            raise ValueError("JAX inference requires scalar, additive site energies and sum reduction")
        params = {key: x.detach().numpy() for key, x in model.model.state_dict().items()}
        self._initialize(lambda p, g: energy(p, g, cfg), params, device, precision)
