# Model status and input files

Run `alpha-download` with a model identifier to download its inference weights into `weights/`. For example, run `alpha-download mptrj-salex` or `alpha-download omat24`. Use `alpha-download --list` to check availability offline.

| Identifier | Weights | [Weight license](WEIGHTS_LICENSE.md) | Local validation file under `weights/` | Test case |
| --- | --- | --- | --- | --- |
| `omat24` | [Download](https://github.com/zmyybc/AlphaNet/releases/download/v0.2.2/alphanet-omat24.safetensors) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | `alphanet-omat24.safetensors` | Periodic silicon |
| `mptrj-salex` | [Download](https://github.com/zmyybc/AlphaNet/releases/download/v0.2.2/alphanet-mptrj-salex.safetensors) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | `alphanet-mptrj-salex.safetensors` | Rock salt NaCl |
| `omc25` | [Download](https://github.com/zmyybc/AlphaNet/releases/download/v0.2.1/alphanet-omc25.safetensors) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | `alphanet-omc25.safetensors` | Periodic benzene |
| `aqcat25` | [Download](https://github.com/zmyybc/AlphaNet/releases/download/v0.2.1/alphanet-aqcat25.safetensors) | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) | `alphanet-aqcat25.safetensors` | CO on Pt(111) |

## Zeolite dataset

The AlphaNet team created [The Zeolite Dataset](https://doi.org/10.6084/m9.figshare.27800211) and shared it on Figshare.

## Loading and verification

For inference, supply the path to the downloaded weights. The [CPU example](../README.md#install) generates a small copper checkpoint locally.

```python
from alphanet.checkpoints import load_model

model, cfg = load_model("weights/alphanet-omc25.safetensors", device="cpu", precision="64")
print(cfg.cinf, cfg.phase_width, cfg.normalized_fte)
print(cfg.moment_strength, cfg.moment_l3, cfg.moment_l4)
```

Use [validation scripts](benchmarks.md) to test a candidate against the corresponding four-layer architecture. These scripts calculate a SHA-256 digest from the input. The downloader verifies the file size and SHA-256 against the values pinned for each model before installing it. Use only trusted files.

## Architecture and limits

The [four-layer template](../examples/config_pretrained.json) uses 176 hidden channels, eight radial features, scalar sum readout and a 5 Å cutoff. It retains a single scalar per phase channel. The template uses [normalized feature interactions](phase.md#normalized-feature-interactions). Record `normalized_fte` for each model because the same tensor shapes can describe different potentials. [C∞ continuation](phase.md) uses a 0.5 rad half-width. Degree 2, 3 and 4 shell terms each contribute to the energy with a fixed coefficient of 0.02 eV/Å². `apply_zbl=false` disables the extra pair energy even when a checkpoint carries the six ZBL constants.

Choose the model by chemical coverage and training conditions. Validate total energies, forces, stress and configurations near the edges of the intended domain. For surface chemistry, check adsorption states and reaction paths independently. Molecular stress in a vacuum cell depends on the volume. Overlap or severe compression may overflow floating-point arithmetic. ASE and the LAMMPS bridges reject nonfinite predictions. A finite prediction can still be outside the domain of the model. In particular, success on a periodic crystal does not establish accuracy on isolated fragments. Include low-coordination structures in the [extrapolation checks](benchmarks.md#coordination-and-extrapolation) for any application involving desorption, bond breaking or free surfaces.

## Training history and attribution

The following data sources describe the intended model families. Cite the data actually used in a training run, record its split and keep full training states separate from inference exports.

**OMat24.** Credit the FAIR Chemistry team and the [Open Materials 2024 dataset](https://huggingface.co/datasets/facebook/OMAT24) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

**AQCat25.** The surface model was trained on energies and forces from SandboxAQ’s [AQCat25 dataset](https://huggingface.co/datasets/SandboxAQ/aqcat25-dataset). The released checkpoint is from step 116,160, selected by the lowest validation loss over 128 validation batches per evaluation. Credit SandboxAQ and the authors of the [AQCat25 paper](https://www.nature.com/articles/s41524-026-02099-6). The weights are licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) for noncommercial use. See [SandboxAQ's terms](https://www.sandboxaq.com/aqcat25) for commercial inquiries.

**MPtrj+sAlex.** Credit [the Materials Project and Jain et al.](https://pubs.aip.org/aip/apm/article/1/1/011002/119685/Commentary-The-Materials-Project-A-materials), [MPtrj](https://docs.materialsproject.org/services/ml-and-ai-applications/mptrj) and [Deng et al.](https://doi.org/10.1038/s42256-023-00716-3), [Alexandria](https://alexandria.icams.rub.de/about.html) and [sAlex](https://huggingface.co/datasets/colabfit/sAlex_train). Alexandria and the linked sAlex subset carry [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [MPtrj archive record](https://api.figshare.com/v2/articles/23713842) lists no separate license. Consult the [Materials Project terms](https://materialsproject.org/about/terms) for its source data. Check the applicable data terms before redistribution.

**OMC25.** The AlphaNet molecular crystal model was trained on FAIR Chemistry’s [Open Molecular Crystals 2025 dataset](https://huggingface.co/datasets/facebook/OMC25) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Cite [Gharakhanyan et al.](https://doi.org/10.1038/s41597-026-06628-2) for the dataset.

## Publishing a checkpoint

Record the training lineage, selected step, validation protocol and allowed uses. Export a self-contained inference file with `alpha-freeze`, verify its embedded settings and check energy, force and stress predictions after reloading it. Publish only the verified inference tensors and configuration. Keep optimizer states, raw data, paths and run metadata out of release attachments.
