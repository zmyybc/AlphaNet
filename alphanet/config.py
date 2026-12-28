"""Pydantic schemas for the train, data and model configuration sections."""

import json
import math
from typing import Literal, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    model_validator,
)


class StrictConfig(BaseModel):
    """Read only explicit settings, never ambient variables like NAME or ROOT."""

    model_config = ConfigDict(
        extra="forbid", arbitrary_types_allowed=True, validate_default=True, allow_inf_nan=False
    )


class TrainConfig(StrictConfig):
    """Hyperparameter schema for training."""

    epochs: PositiveInt = 1000
    batch_size: PositiveInt = 32
    vt_batch_size: PositiveInt = 32
    lr: PositiveFloat = 0.0005
    optimizer: str = "radam"
    lr_decay_factor: float = 0.5
    lr_decay_step_size: PositiveInt = 150
    weight_decay: NonNegativeFloat = 0
    save_dir: str = ""
    log_dir: str = ""
    num_workers: NonNegativeInt = 0
    accumulation_steps: PositiveInt = 1
    disable_tqdm: bool = False
    scheduler: str = "steplr"
    energy_per_atom: bool = False
    device: str = "cuda"
    energy_loss: str = "mae"
    force_loss: str = "mae"
    stress_loss: str = "mae"
    energy_metric: str = "mae"
    force_metric: str = "mae"
    stress_metric: str = "mae"
    energy_coef: NonNegativeFloat = 1.0
    force_coef: NonNegativeFloat = 0.0
    stress_coef: NonNegativeFloat = 0.0
    eval_steps: PositiveInt = 1


class DataConfig(StrictConfig):
    """Hyperparameter schema for dataset."""

    root: str = "dataset/"
    dataset_name: str = "qm9"
    target: str = "U0"
    train_size: Optional[int] = None
    valid_size: Optional[int] = None
    test_size: Optional[int] = None
    train_dataset: Optional[str] = None
    valid_dataset: Optional[str] = None
    test_dataset: Optional[str] = None
    seed: int = 42


class AlphaConfig(StrictConfig):
    """Architecture and inference settings bound to a trained potential."""

    name: str = "Alphanet"
    num_layers: int = 3
    num_targets: int = 1
    output_dim: int = 1
    readout: str = "sum"
    use_pbc: bool = True
    compute_forces: bool = False
    compute_stress: bool = False
    eps: float = 1e-10
    hidden_channels: int = 128
    cutoff: PositiveFloat = 5.0
    num_radial: int = 96
    dtype: Literal["32", "64"] = "32"  # datatype 32 or 64
    use_sigmoid: bool = False
    head: int = 16
    a: float = 1
    b: float = 1
    main_chi1: int = 24
    mp_chi1: int = 24
    chi2: int = 6
    hidden_channels_chi: int = 96
    has_dropout_flag: bool = True
    has_norm_before_flag: bool = True
    has_norm_after_flag: bool = False
    reduce_mode: str = "sum"
    use_fused_ops: bool = False
    # Continuity options change the functional form. Match the training configuration.
    # smooth_angle: use (cos, sin) of the message phase instead of atan2, which jumps by 2*pi across its branch cut.
    # smooth_cutoff: weight the messages and the local-frame mean by the cosine cutoff envelope, so that a neighbour
    # entering or leaving the cutoff sphere changes the energy continuously.
    smooth_angle: bool = False
    smooth_cutoff: bool = False
    # Half-width of the scalar phase continuation in radians.
    phase_width: float = Field(default=0.0, ge=0.0, le=math.pi / 2, strict=True)
    # Flatten the angular, radial and normalization joins to all orders.
    cinf: bool = Field(default=False, strict=True)
    # Site-local normalization of feature interactions. Absent in older checkpoints.
    normalized_fte: bool = Field(default=False, strict=True)
    # Optional coefficients of second, third and fourth moments, in eV/Å².
    moment_strength: float = Field(default=0.0, ge=0.0, strict=True, allow_inf_nan=False)
    moment_l3: float = Field(default=0.0, strict=True, allow_inf_nan=False)
    moment_l4: float = Field(default=0.0, strict=True, allow_inf_nan=False)
    # Registering constants and adding a pair energy are separate choices.
    zbl: bool = False
    apply_zbl: bool = False
    zbl_w: Optional[list] = [0.187, 0.3769, 0.189, 0.081, 0.003, 0.037, 0.0546, 0.0715]
    zbl_b: Optional[list] = [3.20, 1.10, 0.102, 0.958, 1.28, 1.14, 1.69, 5]
    zbl_gamma: float = 1.001
    zbl_alpha: float = 0.6032
    zbl_E2: float = 14.399645478425
    zbl_A0: float = 0.529177210903
    device: str = "cuda"

    @model_validator(mode="after")
    def _phase_options(self):
        if self.smooth_angle and self.phase_width:
            raise ValueError("phase_width is for scalar atan2 models with smooth_angle=False")
        if (self.moment_strength or self.moment_l3 or self.moment_l4) and (
            not self.cinf or self.use_sigmoid or self.num_targets != 1
        ):
            raise ValueError("Shell moments require a scalar C∞ potential with additive energy")
        if self.cinf:
            if not self.phase_width or not self.smooth_cutoff:
                raise ValueError("cinf requires positive phase_width and smooth_cutoff=True")
            if self.apply_zbl or self.reduce_mode != "sum" or self.readout != "sum":
                raise ValueError("cinf requires sum aggregation, sum readout and apply_zbl=False")
            if not math.isfinite(self.cutoff):
                raise ValueError("cinf requires a finite cutoff")
        return self


class All_Config:
    def __init__(self, data=None, model=None, train=None):

        self.data = DataConfig(**data) if data else DataConfig()
        self.model = AlphaConfig(**model) if model else AlphaConfig()
        self.train = TrainConfig(**train) if train else TrainConfig()

    def __getattr__(self, name):
        for section in ("train", "data", "model"):
            obj = vars(self).get(section)
            if obj is not None and hasattr(obj, name):
                return getattr(obj, name)
        raise AttributeError(f"{type(self).__name__} has no attribute {name!r}")

    @classmethod
    def from_json(cls, json_file):
        with open(json_file, encoding="utf-8") as f:
            config_dict = json.load(f)
        config_dict.pop("_comment", None)
        return cls(**config_dict)
