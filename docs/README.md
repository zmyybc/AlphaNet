# AlphaNet documentation

Start with the [CPU example](../README.md#install) or follow the [Chinese quick start](quickstart.zh-CN.md). For a new simulation, choose the potential and validate a few representative frames before tuning precision or memory.

| Goal | Guide |
| --- | --- |
| Install the package and check the environment | [Installation](installation.md) |
| Check weight availability and dataset terms | [Model status](MODEL_CARDS.md) |
| Access the AlphaNet team’s Zeolite dataset | [The Zeolite Dataset](MODEL_CARDS.md#zeolite-dataset) |
| Call ASE, JAX or TorchScript | [Inference and export](inference.md) |
| Convert labels, train, fine-tune or evaluate | [Training](training.md) |
| Understand C∞ smoothness and reuse an existing scalar model | [Energy and derivatives](phase.md) |
| Calculate phonons in a primitive cell | [Harmonic response](phonons.md) |
| Choose a smooth representation or short-range term | [Smoothness and ZBL](../zbl.md) |
| Use Kokkos ML-IAP or single-rank domain decomposition | [LAMMPS](../mliap_lammps.md) |
| Reproduce or interpret a scaling run | [Benchmarks](benchmarks.md) |
| Add tests and report a regression | [Contributing](../CONTRIBUTING.md) |

## Examples

All commands assume a checkout with the corresponding extra installed. The [Cu data generator](../examples/make_dataset.py) uses ASE EMT, so it requires no external training data.

- [Single-structure inference](../examples/quickstart.py)
- [CO on Pt(111)](../examples/aqcat_adsorption.py) and [its reference state](inference.md#co-on-pt111)
- [Basic training](../examples/config_basic.json) and [stress training](../examples/config_advanced.json)
- [Fine-tuning the small example](../examples/config_finetune.json) and [fine-tuning a compatible four-layer model](../examples/config_pretrained.json)
- [Single-GPU fix external](../examples/si_external.in) and [Kokkos ML-IAP](../examples/si_kokkos.in)
