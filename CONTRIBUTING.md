# Contributing to AlphaNet

Use a branch with a narrow purpose. Describe the scientific or engineering question, how to reproduce it and which backends you tested. For help choosing dependencies, see [installation](docs/installation.md).

## Local checks

Install PyTorch for the target host before installing the package. From the repository root run

```bash
python -m pip install -e ".[train,test]"
python -m pip check
python -m pytest -q -rs
ruff check .
ruff format --check .
```

Small tests use generated structures and random weights. Some integration checks skip when their optional backend or [local validation files](docs/MODEL_CARDS.md) are absent. Confirm which checks actually ran before reporting a result.

For JAX, install the JAX extra, then run

```bash
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu python -m pytest -q tests/test_jax.py
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu python scripts/validate_release.py --models omat24 --jax
```

For [phonon evaluation](docs/phonons.md), the primitive-cell response tests use the core dependencies. The transport tests require the optional solver.

```bash
python -m pip install -e ".[phonons,test]"
python -m pytest -q tests/test_bloch.py tests/test_phonon_workflow.py
```

For CUDA inference, use [the device checks](docs/benchmarks.md) and [LAMMPS checks](mliap_lammps.md#verify-a-deployment). Verify small cases before starting a large run.

## Changes to the potential

- Check total and site energy, signed force components and stress in ASE units. Include a central difference and rotation or translation check when changing a derivative.
- For neighbor changes, cover wrapped positions, cutoff crossings, cell changes and structures with no edges. Include a mixed-species case. Test gradients needed for force training separately from inference.
- For the C∞ path, document why every new branch matches to all orders. Test both sides of each join, include the exact endpoints and check higher derivatives in FP64. A finite scan can detect a regression but cannot prove smoothness.
- Keep a trained model's architecture flags in its exported metadata. A representation change needs separate training and validation.
- For a loader or data converter, test incomplete input, duplicate fields where relevant, shape errors and deterministic train, validation and test splits.

## Performance reports

Give the commit, model SHA-256, precise command, number of atoms and directed edges, geometry, precision, GPU model and software versions. Time completed integration steps separately from initialization, graph capture and file output. State whether memory is a live tensor peak, allocator reservation or a sampled device-wide value. Compare results at the same coordinates. Summarize the worst force error and other physical checks alongside speed.

## Sharing files

Keep datasets, trained tensors, generated runs and host-specific paths outside Git. Use a small reproducer with data that can be shared. For model releases, provide inference-only safetensors, checksums, model settings, evaluation scope, source credits and applicable terms in the [model cards](docs/MODEL_CARDS.md).
