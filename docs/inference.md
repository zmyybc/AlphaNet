# Inference and export

Use a trusted local checkpoint. The [Cu training example](../README.md#install) produces `runs/cu.safetensors`. The silicon, salt and surface examples below require [compatible local four-layer models](MODEL_CARDS.md).

## Scalar phase settings

Use the embedded model settings. The supplied templates use a 0.5 rad phase half-width, a smooth radial cutoff and second through fourth angular moments of 0.02 eV/Å² each. Overriding a coefficient or the phase half-width changes the potential. The [phase guide](phase.md) gives the equations and conversion procedure.

## Structure files

`alpha-predict` evaluates an ASE-readable input one frame at a time. With the [local OMat24 input](MODEL_CARDS.md), run the following commands.

```bash
python -c "from ase.build import bulk; from ase.io import write; write('crystal.extxyz', bulk('Si', 'diamond', a=5.435, cubic=True))"
alpha-predict crystal.extxyz --checkpoint weights/alphanet-omat24.safetensors --stress -o predicted.extxyz
python -c "from ase.io import read; a=read('predicted.extxyz'); print(a.get_potential_energy(), a.get_forces(), a.get_stress())"
```

Use `--checkpoint` or `-m` to load a local file. A plain state dictionary also needs `--config`. The separate `--model` option requests a pinned official download and fails for pending identifiers. Only open trusted structures and checkpoints. For ambiguous input names, give ASE an explicit format such as `--format vasp`.

```bash
alpha-predict crystal.extxyz -m weights/alphanet-omat24.safetensors \
  --precision 64 --stress -o predicted64.extxyz
JAX_ENABLE_X64=1 alpha-predict crystal.extxyz --checkpoint weights/alphanet-omat24.safetensors --backend jax \
  --precision 64 --stress -o predicted-jax.extxyz
```

PyTorch and JAX use CPU by default. Choose `--device cuda` on a configured GPU. For a large compatible periodic cell, `--backend domains --preset fp32 --block 8192` selects the [single-GPU domain calculator](#single-gpu-domain-inference). This calculator requires CUDA and 32-bit model arithmetic. Use LAMMPS directly when trajectory file I/O would dominate.

Output must be a new `.xyz` or `.extxyz` file. It contains atomic numbers, positions, cell, periodicity and fresh single-point predictions in ASE units. Each force is the unconstrained model force. Input constraints, arbitrary arrays and attached labels are omitted. For `--stress`, every frame needs a full cell and at least one periodic axis. If a frame fails, the command removes the incomplete output.

## ASE on CPU or CUDA

```python
from ase.build import bulk
from alphanet.infer.calc import AlphaNetCalculator

weights = "weights/alphanet-omat24.safetensors"
calc = AlphaNetCalculator(
    weights,
    device="cpu",
    precision="64",
    reuse_neighbors=True,
    skin=0.5,
    use_cuda_graph=False,
    use_fused_ops=False,
)
atoms = bulk("Si", "diamond", a=5.435, cubic=True)
atoms.rattle(0.02, seed=4)
atoms.calc = calc
print(atoms.get_stress())
print(atoms.get_potential_energy(), atoms.get_forces())
atoms.positions[0, 0] += 0.01
print(atoms.get_forces()[0], calc.neighbor_cache_stats)
```

The calculator returns total energy in eV, forces in eV/Å and ASE Voigt stress in eV/Å³. It accepts atomic numbers 1 through 94. An embedding index alone gives no guarantee of training coverage. ASE periodic flags determine image selection. Nonperiodic molecules get a padded box on a copy of the atoms. Stress for isolated molecules depends on that volume.

| Argument | Behavior |
| --- | --- |
| `precision="32"` or `"64"` | Select the computation dtype. FP64 promotion cannot restore information lost in the source FP32 weights. |
| `skin=0.5` | Build neighbors with an extra 0.5 Å, track periodic motion and cell deformation, and evaluate interactions at the model cutoff. |
| `reuse_neighbors=False` | Rebuild for every evaluation. Useful for checking trajectories, cell changes, or insertion and removal. |
| `sticky_stress=True` | After stress is requested, compute energy, force and stress together on subsequent steps. `reset_neighbor_cache()` resets this behavior. |
| `use_cuda_graph=None` | On supported CUDA paths, compare capture/replay with eager execution. `True` requests capture, `False` uses eager execution. Inspect `cuda_graph_stats`. |
| `use_fused_ops=None` | Use eligible Triton operators on CUDA FP32. Set to `False` for a reference calculation. |

Forces require differentiation. Keep `torch.inference_mode()` off. In CUDA graph mode, cached edges outside the cutoff are masked. Sum aggregation is required. Changes to the atom count, species or boundary flags invalidate the neighbor cache. Compare a representative sample against the uncached reference path after changing the precision, topology strategy or deployment environment.

## CO on Pt(111)

The [AQCat25 example](../examples/aqcat_adsorption.py) uses a three-layer 3 × 3 Pt(111) slab with a 3.92 Å cubic lattice constant. A single CO sits above an atop site. The C atom is closer to the surface and the bond is 1.15 Å. Only the in-plane directions are periodic. The [AQCat25 weights](MODEL_CARDS.md) are available for noncommercial use.

```bash
alpha-download aqcat25
python examples/aqcat_adsorption.py --checkpoint weights/alphanet-aqcat25.safetensors \
  --output co_pt.csv --check-forces
```

Install Matplotlib and add `--plot co_pt.png` to plot the scan and the force near the minimum.

The program writes a new CSV with height above the top Pt plane, energy relative to CO at 7 Å in the same cell, and the force on the molecule normal to the surface. A positive force increases the separation. It runs in double precision. At 1.75, 1.90, 2.25 and 3.50 Å, the optional check compares the sum of both molecular force components to minus the centered difference of energy using a displacement of 0.00001 Å. The tolerance is 0.00001 eV/Å.

A discrete grid can locate a candidate minimum in one constrained coordinate. Relax the surface and adsorbate, choose reference states carefully and validate coverage and site preferences independently before interpreting the result. This scan cannot measure a barrier, reaction rate or steady-state coverage.

## JAX

Install `.[jax]`. To use double precision, start Python with `JAX_ENABLE_X64=1`. Use the same checkpoint as PyTorch.

```python
from ase.build import bulk
from alphanet.infer.jax_calc import AlphaNetCalculator

atoms = bulk("NaCl", "rocksalt", a=5.63, cubic=True)
atoms.calc = AlphaNetCalculator("weights/alphanet-mptrj-salex.safetensors", device="cpu", precision="32")
print(atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress())
```

The loader checks the state on CPU, then JAX evaluates the energy and differentiates with respect to positions and symmetric strain. Species, edge indices, image shifts and cell vectors enter the compiled function as inputs. Changes in shape may cause recompilation. The implementation covers the scalar architecture with scalar sum readout and sum aggregation.

## Single-GPU domain inference

For large, fully periodic orthorhombic systems use the Linux CUDA stack from [installation](installation.md). All side lengths must exceed twice the cutoff. The coordinate axes must match the cell axes. A skin is unnecessary because this path builds its own graph.

```python
from ase.build import bulk
from alphanet.infer.domains import DomainCalculator, DomainSettings

atoms = bulk("Si", "diamond", a=5.435, cubic=True).repeat(3)
atoms.rattle(0.02, seed=29)
atoms.calc = DomainCalculator(
    "weights/alphanet-omat24.safetensors", settings=DomainSettings(preset="fp32", block=64)
)
print(atoms.get_potential_energy())
print(atoms.get_potential_energies().sum())
print(atoms.get_forces()[0], atoms.get_stress())
```

`block` targets the number of owned sites in each spatial domain. A domain also contains the neighboring atoms required to compute its site energies. The GPU accumulates derivatives on **all** participating atoms, including atoms owned by other domains. A site energy is counted once. The package does not switch between different potentials in space.

- Start with full-width `fp32`. Faster presets use numerical approximations and require separate validation. See [benchmarks](benchmarks.md).
- The smooth scalar path uses analytic radial functions. The angular and radial joins are defined in [phase.md](phase.md). Use the `fp32` preset for initial validation and test `fast` separately.
- For a large cell, choose `lattice="cube"` or `"bcc"` to partition space independently of the material's crystal structure. `grid` optionally specifies the three grid dimensions. `shift` changes domain placement only.
- `window` limits the number of domains whose graph is staged together. Reduce `block` when activations dominate memory. Smaller domains increase redundant neighbor work.
- `vram_gib` sets a soft target for live PyTorch allocations. It excludes other GPU consumers, the CUDA driver and external libraries. Do not combine this target with `replay=True`.
- The public adapter requires a frozen 176-channel, eight-radial, four-layer, additive potential. Use the reference ASE path for explicit ZBL corrections, arbitrary cells or partially periodic structures.

## TorchScript

Export a differentiable CPU graph for a caller that supplies the neighbor list.

```bash
python scripts/jit_compile.py -m weights/alphanet-omat24.safetensors -o edge.jit
```

The graph takes `numbers[N]`, `edges[2,E]` and `vectors[E,3]` for one structure. Include both directions of every pair within the cutoff, including necessary periodic images. The first edge row contains senders and the second receivers. Use the input dtype of the exported model. A two-atom example follows.

```python
import torch

model = torch.jit.load("edge.jit")
numbers = torch.tensor([14, 14])
edges = torch.tensor([[1, 0], [0, 1]])
vectors = torch.tensor([[2.35, 0.0, 0.0], [-2.35, 0.0, 0.0]], requires_grad=True)
energy, sites = model(numbers, edges, vectors)
(grad,) = torch.autograd.grad(energy, vectors)
forces = torch.zeros((2, 3), dtype=grad.dtype)
forces.index_add_(0, edges[1], grad)
forces.index_add_(0, edges[0], -grad)
print(energy, sites, forces)
```

Only load TorchScript objects you trust. For normal ASE workflows, use `.safetensors`. For the LAMMPS Unified protocol, follow the [LAMMPS guide](../mliap_lammps.md).
