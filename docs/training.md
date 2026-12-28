# Training, evaluation and export

Install `python -m pip install -e ".[train]"` and run commands from the checkout root. All example paths are relative to the working directory.

## End-to-end example

```bash
python examples/make_dataset.py
alpha-train examples/config_basic.json --num_devices 0
alpha-freeze -m runs/basic/last.ckpt -o runs/cu.safetensors
alpha-eval -c examples/config_basic.json -m runs/cu.safetensors \
  --device cpu --output-dir runs/eval
```

The generator writes 12 rattled Cu structures with EMT energy, force and stress labels to `dataset/cu_demo/raw/copper.pkl`. Run the generator once per dataset root. The [basic configuration](../examples/config_basic.json) uses a seeded 8/2/2 split and fits energies and forces on CPU for two epochs. Use [config_advanced.json](../examples/config_advanced.json) to include stress.

All five examples use the [smooth scalar model](phase.md). Each specifies `normalized_fte=true`, `cinf=true`, `phase_width=0.5`, `smooth_cutoff=true`, `smooth_angle=false` and 0.02 eV/Å² for each of `moment_strength`, `moment_l3` and `moment_l4`. These coefficients multiply fixed energy terms. The network adapts through the energy, force and stress losses. The small Cu examples have two layers and a 4 Å cutoff. The four-layer templates use a 5 Å cutoff. For an existing checkpoint, match the stored settings or follow the [explicit conversion procedure](#switch-a-scalar-checkpoint-to-the-continuous-phase).

```bash
alpha-train examples/config_advanced.json --num_devices 0
alpha-eval -c examples/config_advanced.json -m runs/advanced/last.ckpt \
  --device cpu --output-dir runs/advanced_eval
```

`metrics.json` reports MAE, RMSE and sample counts for each split. Energy errors are per atom. Force and stress statistics use individual components. Nonfinite values carry an exclusion count. All valid components contribute to the statistics. The parity plots use a sample of up to 50,000 points per split and quantity.

## Prepare data

The converters expect energy and force labels. Use `--stress` when the source includes stresses or virials. Use `--energy-only` to omit force labels. Give each conversion a fresh directory.

```bash
python scripts/xyz2pic.py structures.extxyz dataset/my_crystals --stress --chunk-size 5000
python scripts/dp2pic_batch.py deepmd_data dataset/from_deepmd --stress
```

- Extended XYZ uses ASE's energy, force and stress fields. Isolated molecules get 10 Å of vacuum per side. The converter rejects ambiguous partial-periodic training frames. For a slab, prepare an explicit cell and check convergence with respect to vacuum.
- The DeepMD reader accepts standard fixed-composition `set.*` directories with `type.raw` and `type_map.raw`. It reads `coord.npy`, `box.npy`, `energy.npy` and the requested force/virial arrays. For DeepMD virial in eV, the conversion is `stress = -virial / abs(det(cell))`. Mixed-type and `nopbc` systems require explicit preprocessing.
- You can also write trusted-local Joblib or pickle dictionaries directly under `<data.root>/<dataset_name>/raw/`. Each key contains a sequence with one entry per structure. Different rows can have different numbers of atoms.

| Key | Per-structure shape | Meaning |
| --- | --- | --- |
| `E` | scalar | Total energy in eV |
| `F` | `(N, 3)` | Forces in eV/Å, required for force fitting |
| `R` | `(N, 3)` | Cartesian positions in Å |
| `z` | `(N,)` | Atomic numbers, 1–94 |
| `cell` | `(3, 3)` | Lattice vectors in rows, in Å |
| `natoms` | scalar | Atom count N |
| `stress` | `(6,)` or `(3, 3)` | Tensile-positive stress in eV/Å³, ASE order xx, yy, zz, yz, xz, xy |

Only open trusted pickle files and processed caches. PyG caches the data under `processed/`. When changing raw records, choose a new dataset name or rebuild its cache. Check species, units and the energy reference across all splits.

## Configuration

The [configuration schema](../alphanet/config.py) has three sections.

| Section | Main controls |
| --- | --- |
| `data` | `root`, `dataset_name`, `seed` and integer `train_size`, `valid_size`, `test_size` |
| `model` | Architecture, cutoff, PBC, `compute_forces`, `compute_stress`, `dtype`, and [smoothness flags](../zbl.md) |
| `train` | `epochs`, `batch_size`, `vt_batch_size`, `num_workers`, `device`, `lr`, `accumulation_steps`, loss coefficients and output directories |

For fixed independent splits, provide all of `train_dataset`, `valid_dataset` and `test_dataset` under the same root. For a single dataset, the seeded shuffle assigns each selected row to at most one split. With all sizes omitted, about 10% each are used for validation and test where possible. Split related structures by trajectory, composition or system before fitting if a random frame split would leak information.

Configuration keys are explicit. Misspelled fields fail validation and environment variables do not override JSON defaults. Give at least one active target a positive loss coefficient. For force or stress supervision, also enable the corresponding model flag.

The trainer computes the weighted sum of energy, force and symmetric stress-matrix losses. Energy loss uses total eV by default. Set `train.energy_per_atom=true` to divide both energy and target by the structure's atom count. Choose `mae` or `mse` independently for each loss and logged metric. For example, `energy_loss="mse"` with `energy_metric="mae"` optimizes squared error and reports mean absolute error. Epoch metrics weight individual components, so each force component counts equally across batches.

Training statistics for initial site energy and scale use the training split only. Available optimizers are `adam`, `adamw` and `radam`. The schedulers are `steplr`, `cosineannealinglr`, `reducelronplateau` and `none`. Plateau scheduling needs validation data and updates every `train.eval_steps` epochs when validation runs.

Use `--num_devices 0` for CPU. For CUDA training, set `train.device` to `cuda` and choose the device count, for example `alpha-train my_config.json --num_devices 2 --num_nodes 1`. Use a compatible distributed launcher and a shared data/checkpoint directory across nodes. The trainer uses Lightning DDP for multiple devices. The large-system inference kernels are for frozen weights.

## Resume and fine-tune

Resume restores the optimizer, schedule and training step from a trusted full Lightning checkpoint. Increase `train.epochs` in a copy of the same configuration to extend a completed run.

```bash
python -c "import json; c=json.load(open('examples/config_basic.json')); c['train']['epochs']=3; print(json.dumps(c))" > resume.json
alpha-train resume.json --num_devices 0 --resume --ckpt_path runs/basic/last.ckpt
```

Fine-tuning loads weights with a fresh optimizer. Keep the architecture, smoothness and pair-energy settings of the source. The first command reuses the two-layer example. The second requires a compatible local four-layer checkpoint.

```bash
alpha-train examples/config_finetune.json --num_devices 0 --finetune runs/cu.safetensors
alpha-train examples/config_pretrained.json --num_devices 0 \
  --finetune weights/alphanet-omat24.safetensors
```

These examples are workflow checks. For scientific training, replace the Cu demonstration labels, set target-specific coefficients and validate transfer to the new domain. See the [four-layer configuration](../examples/config_pretrained.json) and [input file conventions](MODEL_CARDS.md).

### Switch a scalar checkpoint to the continuous phase

A missing `normalized_fte` field means `false`. The [normalized interaction](phase.md#normalized-feature-interactions) preserves all learned tensor shapes and changes the potential. To change only this setting in a full Lightning checkpoint, set `model.normalized_fte` to `true` in the target JSON and add `--continue-fte` to the first resume. For an inference file, pass `--normalized-fte` to `alpha-freeze`.

The combined migration below starts from a compatible scalar checkpoint with `normalized_fte=false`, `smooth_angle=false`, `smooth_cutoff=true`, sum reduction, sum readout, no ZBL energy and all angular moment coefficients zero or absent. Use a positive phase half-width of 0.5 rad for a raw scalar phase. For a previous positive width, keep that value when migrating to C∞. Validate the changed potential before running dynamics.

**With an inference file**, store the new settings and use a fresh optimizer. Adapt [config_phase.json](../examples/config_phase.json) to your architecture and dataset.

```bash
alpha-freeze -m runs/scalar.safetensors -o runs/smooth.safetensors \
  --smooth-cutoff --phase-width 0.5 --cinf --normalized-fte \
  --moment-strength 0.02 --moment-l3 0.02 --moment-l4 0.02
alpha-train examples/config_phase.json --num_devices 0 --finetune runs/smooth.safetensors
```

**With a full Lightning checkpoint**, keep the optimizer, scheduler and global step. The source must contain the model configuration and optimizer state. Set the total epoch count above the completed count, and use a new output directory. The following example assumes a one-epoch run in `runs/scalar` and the corresponding JSON configuration.

```bash
python - <<'PY'
import json
from pathlib import Path

cfg = json.loads(Path("runs/scalar.json").read_text())
assert cfg["model"]["smooth_cutoff"]
assert not cfg["model"].get("smooth_angle", False)
cfg["model"].update(phase_width=cfg["model"].get("phase_width") or 0.5, cinf=True)
cfg["model"].update(moment_strength=0.02, moment_l3=0.02, moment_l4=0.02)
cfg["model"]["normalized_fte"] = True
cfg["train"].update(epochs=2, save_dir="runs/resumed", log_dir="runs/resumed")
Path("runs/resume-smooth.json").write_text(json.dumps(cfg, indent=2))
PY
alpha-train runs/resume-smooth.json --num_devices 0 --resume --continue-phase --continue-moments --continue-fte \
  --ckpt_path runs/scalar/last.ckpt
```

Use the migration flags only on the first resume. The trainer checks the original settings before loading any optimizer state. It rejects unrelated architecture changes and repeated migrations. Check the restored learning rate and schedule, especially if the previous schedule ended at its minimum.

| Source | Flags to add to `--resume --ckpt_path PATH` |
| --- | --- |
| Scalar phase without C∞, no moments, unnormalized | `--continue-phase --continue-moments --continue-fte` |
| C∞ scalar phase, no moments, unnormalized | `--continue-moments --continue-fte` |
| Same phase and moments, unnormalized | `--continue-fte` |
| Same phase, moments and normalization as the target | None |

If the source already uses normalized interactions, omit `--continue-fte`. Likewise omit `--continue-moments` when the coefficients already match.

`--continue-phase` alone keeps existing moment settings. The three coefficients in the target JSON define the new energy. Derived forces and stress include these terms automatically. A plain state dictionary or inference export lacks the optimizer and scheduler state required for resume. Use `--finetune` with a matching configuration for those files.

## Export options

Choose an output distinct from the checkpoint and its configuration. The exporters check symbolic links and hard links. A failed serialization leaves the previous output intact. Use `--force` only to replace a separate export. Keep a copy of the full training checkpoint for resume.

| Command | Result |
| --- | --- |
| `alpha-freeze -m runs/basic/last.ckpt -o runs/portable.safetensors` | Inference tensors with embedded configuration |
| `alpha-freeze -m runs/basic/last.ckpt -o runs/portable.pt` | PyTorch tensor dictionary and configuration |
| `alpha-conv -i runs/basic/last.ckpt -o runs/state.ckpt` | Plain state dict, replacing `model.model.` with `model.` by default |
| `alpha-lammps -m runs/cu.safetensors -o runs/local.pt --dtype float32` | Trusted local Python object for [ML-IAP](../mliap_lammps.md) |

For a plain state dict, supply the original JSON with `-c`. Keep the checkpoint and JSON matched. Use [graph export](inference.md#torchscript) for TorchScript. The `.pt` extension by itself does not identify the artifact type.
