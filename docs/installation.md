# Installation and environment checks

Use a separate virtual environment and the same interpreter for the package, MPI bindings and LAMMPS Python interface. Python 3.10 is the minimum. Start in the checkout.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Choose the CPU or CUDA PyTorch build for this environment first.
python -m pip install torch
python -m pip install -e .
python -m pip check
alpha-download --list
python -m pip install -e ".[train]"
python examples/make_dataset.py
alpha-train examples/config_basic.json --num_devices 0
alpha-freeze -m runs/basic/last.ckpt -o runs/cu.safetensors
python examples/quickstart.py
```

On Windows, activate with `.venv\Scripts\Activate.ps1` in PowerShell. The optimized CUDA/LAMMPS stack below was exercised on Linux.

## Optional dependencies

- `python -m pip install -e ".[train,test]"` adds the training and evaluation CLI dependencies, dataset tools, pytest and Ruff. `requirements.txt` installs the training extra.
- `python -m pip install -e ".[phonons]"` adds phono3py, phonopy and moyopy for [PhononDB-PBE evaluation](phonons.md#phonondb-pbe-thermal-conductivity). The primitive-cell PyTorch response works with the core installation.
- `python -m pip install -e ".[jax]"` adds JAX. CPU JAX works without CUDA. For a GPU, use the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html) for the matching runtime.
- `python -m pip install -e ".[lammps]"` supplies Python dependencies for the [LAMMPS runner](../mliap_lammps.md). You need a separate shared LAMMPS library and its matching Python module.
- `python -m pip install -e ".[cuda]"` requests Triton 3.2 or newer and CuPy for CUDA 12. Use a compatible PyTorch build. If your distribution already supplies Triton and CuPy, check their versions first and avoid installing a second copy. For a different CUDA major version, install the matching CuPy build separately.

The reference ASE path needs no Triton, LAMMPS, JAX or PyTorch Lightning. If CUDA is installed but the fused path fails, compare with `use_fused_ops=False, use_cuda_graph=False`. Confirm that the GPU, toolkit, driver and installed PyTorch wheels are compatible before enabling the optimized path.

## Recorded environments

The single-GPU experiments used Linux, Python 3.10.22, PyTorch 2.1.2 with CUDA 12.1, Triton 3.2.0, CuPy 13.5.1, PyG 2.7.0, ASE 3.26.0, matscipy 1.1.1, NumPy 1.26.4, mpi4py 4.1.2 and LAMMPS 22 Jul 2025. The cluster supplied PyTorch and Triton separately. This list describes the machine used for measurements. A pip resolver can require a different pairing of torch and Triton.

The GPU environment used Lightning 2.4.0. A separate CPU wheel installation passed dependency checks, training, fine-tuning and export with PyTorch 2.6.0+cpu, Lightning 2.6.6, PyG 2.8.1, NumPy 2.2.6, ASE 3.29.0 and matscipy 1.3.1. CPU JAX cross-checks used JAX 0.4.35. To reproduce the JAX environment, use a compatible NumPy/SciPy stack and enable 64-bit arrays before importing JAX.

```bash
python -m pip install -e ".[jax,test]" "jax[cpu]==0.4.35"
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python -m pytest -q tests/test_jax.py
```

## Verify the environment

```bash
python -c "import torch, alphanet; print(alphanet.__version__, torch.__version__, torch.cuda.is_available())"
python -m pytest -q
```

Tests requiring unavailable backends or optional model files are skipped. To select CPU on a CUDA host, run `CUDA_VISIBLE_DEVICES="" python -m pytest -q`. The Cu workflow above does not need any pretrained weights. See [model status](MODEL_CARDS.md) for other inputs.

For a non-editable installation, run `python -m pip install .`. To build a wheel and source distribution locally, install `build` and run `python -m build`. Example scripts and benchmark harnesses live in the checkout.
