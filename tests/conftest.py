"""Model-specific tests use optional local inference files."""

import os
from pathlib import Path

import pytest

# cuBLAS reads this setting when the CUDA context is created. The optimizer
# comparison below needs repeatable reductions, including in the backward pass.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


@pytest.fixture(scope="session")
def release_omat24():
    from alphanet.pretrained import MODELS, local_model

    folder = Path(__file__).resolve().parents[1] / "weights"
    if not (folder / MODELS["omat24"]["filename"]).is_file():
        pytest.skip("Supply weights/alphanet-omat24.safetensors to enable integration checks")
    return local_model("omat24", folder)


@pytest.fixture(scope="session")
def raw_scalar_omat24(release_omat24, tmp_path_factory):
    """Exercise the legacy atan2 branch checker with private test settings."""
    from alphanet.checkpoints import export_model

    path = tmp_path_factory.mktemp("branch") / "scalar.safetensors"
    export_model(
        release_omat24,
        path,
        phase_width=0.0,
        cinf=False,
        moment_strength=0.0,
        moment_l3=0.0,
        moment_l4=0.0,
    )
    return path
