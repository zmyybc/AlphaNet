<img src="docs/logo.png" alt="AlphaNet" width="76">

# AlphaNet

[Paper](https://www.nature.com/articles/s41524-025-01817-w) · [Documentation](docs/README.md) · [Pretrained models](#pretrained-models) · [Zeolite dataset](#zeolite-dataset) · [LAMMPS](mliap_lammps.md) · [Single-GPU acceleration](#single-gpu-acceleration-for-large-systems) · [中文快速上手](docs/quickstart.zh-CN.md)

AlphaNet is a local-frame equivariant interatomic potential. It builds a local frame from atomic environments and uses matrix product state contractions to exchange many-body information. A scalar energy supplies forces and stress through differentiation.

This repository includes the smooth scalar model, training and export tools, ASE and JAX inference, and LAMMPS integration.

## Pretrained models

- **MPtrj-sAlex** — [Download weights](https://github.com/zmyybc/AlphaNet/releases/download/v0.2.2/alphanet-mptrj-salex.safetensors) or run `alpha-download mptrj-salex`.
- **OMat24** — [Download weights](https://github.com/zmyybc/AlphaNet/releases/download/v0.2.2/alphanet-omat24.safetensors) or run `alpha-download omat24`.
- **Molecular crystals** — [Download OMC25 weights](https://github.com/zmyybc/AlphaNet/releases/download/v0.2.1/alphanet-omc25.safetensors) or run `alpha-download omc25`. Trained on FAIR Chemistry’s [Open Molecular Crystals 2025 dataset](https://huggingface.co/datasets/facebook/OMC25).
- **Surface catalysis** — [Download AQCat25 weights](https://github.com/zmyybc/AlphaNet/releases/download/v0.2.1/alphanet-aqcat25.safetensors) or run `alpha-download aqcat25`. Trained on SandboxAQ’s [AQCat25 dataset](https://huggingface.co/datasets/SandboxAQ/aqcat25-dataset) for noncommercial use under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

The **MPtrj-sAlex, OMat24 and OMC25** weights are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The **AQCat25** weights are released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See [weight licenses](docs/WEIGHTS_LICENSE.md) and [model cards](docs/MODEL_CARDS.md).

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

## Single-GPU acceleration for large systems

AlphaNet can evaluate the full network on a large periodic cell one spatial domain at a time. The [single-GPU benchmark](docs/benchmarks.md#single-gpu-molecular-dynamics) includes a 10,077,696-atom silicon case with an OMat24 checkpoint. The same engine supplies energies, forces and stress to ASE and drives LAMMPS through `fix external`.

- **Build the neighbor graph on the GPU.** A CUDA cell list finds neighbors within the cutoff. The engine stores the directed graph in compressed sparse row format and groups nearby atoms into domains.
- **Compute each site energy once.** A domain includes all neighbors needed by the message layers. The active region shrinks toward the owned atoms as the network advances. Differentiating their energy gives force contributions on both sides of each boundary. The engine accumulates those contributions in FP64.
- **Reduce memory traffic.** Fused kernels combine message construction and aggregation. The default `fp32` preset uses FP32 network arithmetic. The `balanced` and `fast` presets use Tensor Core projections with FP32 accumulation and approximate the FP32 products. Compare energies, forces and stress on the same frames before choosing a preset.
- **Control peak memory.** Reduce `block` to store fewer activations at once. Smaller domains repeat more work at their boundaries. Use `window` to stage parts of the graph from host memory, or `vram_gib` to set a soft target for live PyTorch allocations. Fixed schedules can use CUDA Graph replay.

The [domain calculator](docs/inference.md#single-gpu-domain-inference) requires a fully periodic, axis-aligned orthorhombic cell and a compatible four-layer model. See the [LAMMPS example](mliap_lammps.md#large-cells-with-fix-external) for the launch options.

## Run LAMMPS

The [LAMMPS guide](mliap_lammps.md) covers both Kokkos ML-IAP and the single-GPU `fix external` callback.

| Task | Start here |
| --- | --- |
| Install CPU, CUDA, training or JAX extras | [Installation](docs/installation.md) |
| Prepare data, resume, export and evaluate | [Training](docs/training.md) |
| Use ASE, JAX or TorchScript | [Inference](docs/inference.md) |
| Scan CO adsorption with a local surface potential | [CO on Pt(111)](docs/inference.md#co-on-pt111) |
| Compute phonons, elastic constants or thermal transport | [Phonons](docs/phonons.md) |
| Run regression tests | [Contributing](CONTRIBUTING.md) |

## Development and citation

The code is distributed under [GNU GPL v3](LICENSE). See the [pretrained weight licenses](docs/WEIGHTS_LICENSE.md) for attribution and reuse terms.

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
