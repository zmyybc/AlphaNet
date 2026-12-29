<img src="docs/logo.png" alt="AlphaNet" width="76">

# AlphaNet

[Paper](https://www.nature.com/articles/s41524-025-01817-w) · [Documentation](docs/README.md) · [Pretrained models](#pretrained-models) · [Zeolite dataset](#zeolite-dataset) · [LAMMPS](mliap_lammps.md) · [中文快速上手](docs/quickstart.zh-CN.md)

AlphaNet is a local-frame equivariant interatomic potential. It builds a local frame from atomic environments and uses matrix product state contractions to exchange many-body information. A scalar energy supplies forces and stress through differentiation.

This repository includes the smooth scalar model, training and export tools, ASE and JAX inference, and LAMMPS integration.

## Pretrained models

[Download AlphaNet weights](https://github.com/zmyybc/AlphaNet/releases/download/v0.2.0/alphanet-omc25.safetensors) trained on FAIR Chemistry’s [Open Molecular Crystals 2025 (OMC25)](https://huggingface.co/datasets/facebook/OMC25) dataset, or run `alpha-download omc25` after installation.

See [model availability and data sources](docs/MODEL_CARDS.md).

## Zeolite dataset

Our team created [The Zeolite Dataset](https://doi.org/10.6084/m9.figshare.27800211). Please cite the Figshare record if you use the dataset.

## Install

Use Python 3.10 or later. Install the PyTorch build suitable for your hardware. From a clean checkout, these commands train a small model on CPU and run inference without downloading pretrained weights.

```bash
python -m pip install torch
python -m pip install -e ".[train]"
python examples/make_dataset.py
alpha-train examples/config_basic.json --num_devices 0
alpha-freeze -m runs/basic/last.ckpt -o runs/cu.safetensors
python examples/quickstart.py
```

The [dataset generator](examples/make_dataset.py) produces 12 distorted copper cells with ASE EMT labels. The [example](examples/config_basic.json) uses eight training structures. Treat its predictions as a check of the workflow. For a periodic crystal and a model covering its elements, follow [inference](docs/inference.md).

## Smooth energy and forces

The supplied training configurations use a scalar phase continuation with a half-width of 0.5 rad and flat joins at the radial cutoff. Second, third and fourth angular moments add a rotationally invariant energy. Each coefficient is **0.02 eV/Å²**. These terms share a single sum over neighbors and add no learned tensors. Forces and stress follow from the same total energy.

With `normalized_fte=true`, each atom's vector projections are normalized before multiplication. This preserves equivariance and [bounds the increments](docs/phase.md#normalized-feature-interactions) added at each layer. No statistics are shared across atoms or structures.

The [smoothness derivation](docs/phase.md) assumes real arithmetic, fixed composition, distinct nuclei, a regular periodic cell, complete neighborhoods and evaluation mode. Use native double precision to check derivatives. Always validate the potential on representative structures. [Harmonic response](docs/phonons.md) and [elastic response](docs/phonons.md#check-homogeneous-strain-separately) test additional properties.

## Resume or convert a model

Keep the original checkpoint. For a compatible scalar model with smooth radial cutoff, export the new energy function with the same learned tensors.

```bash
alpha-freeze -m runs/scalar.safetensors -o runs/smooth.safetensors \
  --smooth-cutoff --phase-width 0.5 --cinf --normalized-fte \
  --moment-strength 0.02 --moment-l3 0.02 --moment-l4 0.02
```

To carry optimizer state, global step and schedule through the switch, see the [one-time migration](docs/training.md#switch-a-scalar-checkpoint-to-the-continuous-phase) for full Lightning checkpoints. To change only the interaction and message normalization, set `normalized_fte=true` in the model configuration and pass `--continue-fte` on the first resume. Ordinary resume checks that model settings match.

## Predict from a structure file

Evaluate any ASE-readable trajectory with a compatible local checkpoint. This example uses the Cu model created above.

```bash
python -c "from ase.build import bulk; from ase.io import write; write('copper.extxyz', bulk('Cu', 'fcc', a=3.61, cubic=True))"
alpha-predict copper.extxyz --checkpoint runs/cu.safetensors -o predicted.extxyz
alpha-eval -c examples/config_basic.json -m runs/cu.safetensors --device cpu --output-dir runs/eval
```

## Calculate energy, forces and stress

```python
from ase.build import bulk
from alphanet.infer.calc import AlphaNetCalculator

atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
atoms.rattle(0.02, seed=4)
atoms.calc = AlphaNetCalculator("runs/cu.safetensors", precision="64")
print(atoms.get_potential_energy())
print(atoms.get_forces())
```

With a stress-trained model, `atoms.get_stress()` returns ASE Voigt components in eV/Å³. The [advanced example](examples/config_advanced.json) includes stress supervision.

## Run LAMMPS

For large cells, the single-GPU engine partitions the graph and includes the message-passing neighborhood of every owned atom. Each site uses the full AlphaNet potential. The [LAMMPS guide](mliap_lammps.md) covers ML-IAP, Kokkos, the external force interface and memory controls. The [benchmark guide](docs/benchmarks.md) explains how to check accuracy and memory use before increasing the system size.

| Task | Start here |
| --- | --- |
| Install CPU, CUDA, training or JAX extras | [Installation](docs/installation.md) |
| Prepare data, resume, export and evaluate | [Training](docs/training.md) |
| Use ASE, JAX or TorchScript | [Inference](docs/inference.md) |
| Scan CO adsorption with a local surface potential | [CO on Pt(111)](docs/inference.md#co-on-pt111) |
| Compute phonons, elastic constants or thermal transport | [Phonons](docs/phonons.md) |
| Run regression tests | [Contributing](CONTRIBUTING.md) |

## Development and citation

The code is distributed under [GNU GPL v3](LICENSE). Data and any supplied models have their own [attribution and use conditions](docs/MODEL_CARDS.md).

If you use AlphaNet, cite [Yin et al., npj Computational Materials 11, 332 (2025)](https://doi.org/10.1038/s41524-025-01817-w) and the data sources for the weights you used.

```bibtex
@article{yin2025alphanet,
  title={{AlphaNet}: scaling up local-frame-based neural network interatomic potentials},
  author={Yin, Bangchen and Wang, Jiaao and Du, Weitao and Wang, Pengbo and Ying, Penghua and Jia, Haojun and Zhang, Zisheng and Du, Yuanqi and Gomes, Carla and Duan, Chenru and Henkelman, Graeme and Xiao, Hai},
  journal={npj Computational Materials},
  volume={11},
  number={1},
  pages={332},
  year={2025},
  doi={10.1038/s41524-025-01817-w}
}
```
