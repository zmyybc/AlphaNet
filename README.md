<p>
  <img src="./old_README/logo.png" alt="Your Project Logo" width="60" height="auto">
</p>

# AlphaNet

We present **AlphaNet**, a local frame-based equivariant model designed to tackle the challenges of achieving both accurate and efficient simulations for atomistic systems.  **AlphaNet** enhances computational efficiency and accuracy by leveraging the local geometric structures of atomic environments through the construction of equivariant local frames and learnable frame transitions. And inspired by Quantum Mechanics, AlphaNet **introduces efficient multi-body message passing by using contraction of matrix product states** rather than common 2-body message passing.  Notably, AlphaNet offers one of the best trade-offs between computational efficiency and accuracy among existing models. Moreover, AlphaNet exhibits scalability across a broad spectrum of system and dataset sizes, affirming its versatility.

## Update Log (v0.1.2-beta)

### Major Changes

1. **Add lammps mliap interface**
2. **Slight change of model arch**
3. **Add finetune option**
4. **Add opt-in PyTorch continuity options**: `smooth_angle` and `smooth_cutoff`; both are disabled by default and change the model's functional form when enabled.
5. **Add same-dtype CUDA FP32 training operators**: tiled scalarization and fused gather/vector-message sums support complete parameter gradients and double backward for energy/force/stress training, without changing the model architecture or checkpoint keys.

The continuity and operator updates described below are on the **`lammps` branch**, not the repository's `jax_and_zbl` default branch.

## Installation Guide

### Installation Steps

1. **Create a Conda Environment**

   Open your terminal or command prompt and run:

   ```bash
   conda create -n alphanet_env python=3.8 #or later version
   ```

2. **Activate the Environment**

   ```bash
   conda activate alphanet_env
   ```

3. **Clone the Repository**

   ```bash
   git clone --branch lammps https://github.com/zmyybc/AlphaNet.git
   cd AlphaNet
   ```

4. **Install Required Packages**

   ```bash
   pip install -r requirements.txt
   ```

5. **Install AlphaNet**

   From the cloned repository, install AlphaNet in editable mode:

   ```bash
   pip install -e .
   ```

   This allows you to make changes to the codebase and have them reflected without reinstalling the package.

## Quick Start

### Basic Usage

The settings are put into a config file, you can see the json files provided as example, or see comments in `alphanet/config.py` for some help.

In this version, you can set **"zbl" in the "model" field to true to enable ZBL potential**.

Our code is based on pytorch-lightning, and in this version we provide command line interaction, which makes AlphaNet easier to use. However if you are already familar with python and torch, which is not that hard, it would be great to use the model in a torch way and do further exploration.

**Important:** If you train AlphaNet in your own code, it is important to turn on gradient clipping.

There are four commands:
1. Train a model:

```bash
alpha-train example.json # use --help to see more functions, like multi-gpu training resuming from ckpt...
```
2. Convert from lightning ckpt to state_dict ckpt:
```bash
alpha-conv -i in.ckpt -o out.ckpt # use --help to see more functions
```
3. Finetune a converted ckpt:
```bash
alpha-train example.json --finetune /path/to/your.ckpt
```
4. Evaluate a model and draw diagonal plot:
```bash
alpha-eval -c example.json -m /path/to/ckpt # use --help to see more functions
```
The functions above can also be used in a script way like previous version, see `old_README`.

### Make dataset
To prepare the training dataset in format of pickle, you can use:

1. from deepmd:

```bash
python scripts/dp2pic_batch.py
```

2. from extxyz:

```bash
python scripts/xyz2pic.py
```

So if you work in AlphaNet directory, the dataset should be organized as:
```
AlphaNet/
├── input.json
└── dataset/
    ├── my_dataset_1/ #This is your self-decided name, which should also written in your json file
    │   ├── raw/
    │   └── processed/ # would appear after you first run training, when you need to change the dataset, you should remove it
    ├── my_dataset_2/ #This is your self-decided name, which should also written in your json file
    │   ├── raw/
    │   └── processed/
    └── custom_dataset/#This is your self-decided name, which should also written in your json file
        ├── raw/
        └── processed/
```
There is also an ASE calculator. For the PyTorch implementation:

```python
from alphanet.infer.calc import AlphaNetCalculator
from alphanet.config import All_Config
from ase.build import bulk

atoms = bulk('Cu', 'fcc', a=3.6, cubic=True)
config = All_Config.from_json('./pretrained/OMA/oma.json').model
calculator = AlphaNetCalculator(
    ckpt_path='./pretrained/OMA/alex_1212.ckpt',
    device='cuda',
    precision='32',
    config=config,
    use_fused_ops=True,
    reuse_neighbors=True,
    use_cuda_graph=True,
)

atoms.calc = calculator
print(atoms.get_potential_energy())
print(atoms.get_forces())
print(atoms.get_stress())
```

The JAX/Haiku calculator is imported separately from `alphanet.infer.new_haiku` and uses its own checkpoint format; the PyTorch fusion and continuity options below do not apply to it.

### Continuity options (PyTorch)

The following defaults preserve the existing unsmoothed functional form:

```json
{
  "model": {
    "smooth_angle": false,
    "smooth_cutoff": false,
    "use_fused_ops": false
  }
}
```

Merge these fields into the `model` section of a complete training configuration; this snippet is not a complete OMA configuration.

- `smooth_angle=true` replaces the discontinuous `atan2` phase representation with normalized real/imaginary components and doubles the phase feature width. It changes parameter shapes in the phase-related layers.
- `smooth_cutoff=true` applies the cosine envelope to messages and uses an envelope-weighted local-frame mean, so neighbors contribute zero weight at the cutoff. It changes the model's functional form even where parameter shapes are unchanged.
- Both options must match the model's training configuration. Do not enable them on an existing unsmoothed pretrained checkpoint as an inference-only performance switch; train a model with the selected options. They do not guarantee continuity at every possible singular geometry.
- `use_fused_ops` is independent: it changes the implementation, not the selected smoothing semantics.

### Same-dtype fused operators (PyTorch)

Set `"use_fused_ops": true` in the training configuration's `model` section before constructing the model. Scalarization, NeighborEmb, S_vector and vector-message sums then use tiled CUDA FP32 kernels where supported. They provide input/parameter gradients and double backward for energy + force + stress training while recomputing local activations instead of retaining large edge-level hidden tensors. In custom training code, use `prefix="train"` when requesting forces/stress so their derivatives remain differentiable for loss backpropagation.

Fusion preserves the architecture, `state_dict` keys, cutoff/neighbor rules and mathematical formulas. It does not enable AMP, convert FP64 inputs to FP32 or reduce the batch size. Floating-point reduction order and fused multiply-add can introduce rounding differences; bitwise equality is not promised. Keep global matmul/TF32 settings identical when comparing backends.

- **Backend requirements:** CUDA FP32 and an importable Triton backend. CPU and FP64 use the original PyTorch path, even when the flag is enabled; no acceleration is claimed for these cases. Other environments must be validated separately.
- **Reference path:** set `model.use_fused_ops=false` in the configuration. For ASE, pass `use_fused_ops=False` explicitly; the calculator's default `None` automatically enables supported fusion and overrides the model configuration flag.
- **ASE graph control:** `use_cuda_graph=True` forces the existing graph path where supported; `None` compares graph/eager execution automatically; `False` disables graphs. Use `use_fused_ops=False, use_cuda_graph=False` for the unfused eager reference. The graph path uses static masked edges and requires `reduce_mode="sum"`; capture failures fall back to eager with a warning.
- **Inference-only kernel:** the original full phase/message fusion remains restricted to geometry-only/no-grad inference, sum aggregation and both smoothing options disabled. Training and smoothed configurations retain the differentiable scalar phase chain and can still use the new vector-message fusion.
- **Warmup:** Triton compilation and CUDA graph capture add first-call costs. Report them separately from steady-state execution. Changing the model configuration/dtype/backend requires a new calculator rather than mutating an already captured graph.

The measured environment was Linux, Python 3.11, PyTorch **2.5.1+cu121**, Triton **3.1.0**, and an NVIDIA RTX 4090. The legacy `requirements.txt` pins a different PyTorch version; these measurements do not certify that environment or require replacing it. Use a separate matching environment to reproduce the reported results.

### Validation and reproducible benchmarks

With the package dependencies, CUDA, Triton and `pytest` available, run from the repository root:

```bash
PYTHONPATH="$PWD" python -m pytest -q -p no:cacheprovider tests

# Complete E/F/S training step: forward, loss backward and Adam update.
PYTHONPATH="$PWD" python scripts/benchmark_ops.py --mode train \
    --backend native --repeat 2 --batch 6 --warmup 30 --iterations 100
PYTHONPATH="$PWD" python scripts/benchmark_ops.py --mode train \
    --backend fused --repeat 2 --batch 6 --warmup 30 --iterations 100

# Reuse neighbor indices, but recompute differentiable geometry every call.
PYTHONPATH="$PWD" python scripts/benchmark_ops.py --mode infer \
    --backend fused --properties efs --repeat 2 --batch 6 \
    --reuse-topology --warmup 30 --iterations 40

# Actual ASE recalculation, including transfers and CUDA graph replay.
PYTHONPATH="$PWD" python scripts/benchmark_ops.py --mode ase \
    --backend fused --graph --repeat 2 --warmup 30 --iterations 50
```

Use `--properties e`, `ef` or `efs` to select outputs; energy-only graph benchmarking is rejected because the existing ASE graph also computes forces. Add `--topology-rebuild` to the ASE command to force neighbor-list rebuilds, `--profile` for a profiler summary, and `--output result.json` to save results in an existing directory. `--mode train` includes neighbor construction by default; `--reuse-topology` separates that cost without caching stale geometry. On Linux, prepend `taskset -c 0,1` to the Python command for the same CPU affinity used in the long-sample training measurements.

For a separate checkout of the reviewed PR #15 commit `81f271985b58a624d6d51731407fd7e0479d19bf`, set `ALPHANET_BENCH_ROOT=/absolute/path/to/pr15-checkout` when running this benchmark script. Use `--backend native` for the original training reference. For original fused inference under Triton 3.1, add `--backend fused --legacy-atan2`; this explicitly maps the old unavailable `tl.math.atan2` API to the same libdevice function, without changing the model formula. Run each backend in an independent process. The script records source hashes and rejects source changes during a run; do not edit either checkout while benchmarking.

The regression suite passed **33 cases** in the measured environment: operator forward/first/double backward, all parameter gradients and multiple optimizer updates, all four smoothing combinations, zero/noncontiguous edges, CPU/CUDA FP64 fallback, cutoff/periodic boundaries, force/stress finite differences, rotation/translation, graph replay/topology updates and a short NVE trajectory. CUDA-dependent tests are skipped without CUDA. This is not validation of long-term MD stability, training convergence on a real dataset, JAX, TorchScript or LAMMPS deployment.

### Measured performance and limits

The following are same-FP32 OMA benchmarks on reproducibly rattled synthetic Si structures; TF32 is disabled. The training benchmark uses synthetic zero targets with loss weights E:F:S = 4:100:10 and Adam, not a supervised accuracy experiment. The unsmoothed pretrained checkpoint is used; smoothing benchmarks use a seeded random model rather than treating that checkpoint as compatible.

Complete E/F/S training, including neighbor construction and optimizer updates, with 30 warmup steps and 100 timed steps on the same pinned CPU cores:

| Atoms / batch / edges | PR #15 native step | Optimized step | Speedup | Peak allocated memory, native → optimized |
| --- | ---: | ---: | ---: | ---: |
| 384 / 6 / 10,752 | 121.76 ms | 86.41 ms | 1.41× | 8,397.6 → 1,933.2 MiB |
| 432 / 2 / 12,096 | 128.49 ms | 86.07 ms | 1.49× | 9,431.3 → 2,165.6 MiB |

Training allocated memory falls by approximately **77%** in these two cases. At the same batch of 18 structures (1,152 atoms / 32,256 edges), the original path ran out of memory on the 24 GB GPU while the optimized path completed training steps with a 5,589.3 MiB allocated peak. This is a tested capacity point, not a maximum supported batch size.

Inference comparisons below are against **PR #15's existing fused/CUDA Graph path**, not the slower unfused path. Existing neighbor reuse and graph benefits are not counted as new gains:

| Workload | Original fused path | Optimized path | Speedup |
| --- | ---: | ---: | ---: |
| 384 atoms, energy + force, reused topology | 23.10 ms | 19.49 ms | 1.18× |
| 384 atoms, energy + force + stress, reused topology | 22.13 ms | 21.20 ms | 1.04× |
| 64 atoms, ASE E/F/S graph with topology reuse | 5.09 ms | 4.62 ms | 1.10× |
| 64 atoms, ASE E/F/S graph with topology rebuild | 7.96 ms | 7.48 ms | 1.06× |

For 384-atom E/F/S inference, allocated memory drops from **855.5 to 762.1 MiB** (about 11%). For the 64-atom ASE graph, reserved memory drops from **316 to 296 MiB**; post-capture allocated memory alone does not account for the graph-private reservation. Both allocated/reserved and cold-start peaks are reported by the script.

**Limitations:** energy-only inference was about 2% slower than the original fused path (8.15 → 8.33 ms); small-system training showed little speedup despite lower memory. Timings vary with CPU scheduling, GPU state and workload, and first-time compilation can take seconds. Neither universal acceleration nor a large additional speedup over every existing inference path is claimed. Validate your own dataset, model and deployment environment before enabling fusion in production.

## Pretrained Models

Current pretrained models (due to the arch changes, previous pretrained models would need update, which will be done asap):

For materials:

- [AlphaNet-oma-v1.5](pretrained/OMA): A model trained on the OMAT24 dataset, and finetuned on sALEX+MPtrj.

## Use AlphaNet in LAMMPS

See [mliap_lammps](mliap_lammps.md)

## License

This project is licensed under the GNU License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

We thank all contributors and the community for their support. Please open an issue or disscusion if there are any problems.

## Citation
[AlphaNet: Scaling Up Local-frame-based Interatomic Potential](https://arxiv.org/abs/2501.07155)
