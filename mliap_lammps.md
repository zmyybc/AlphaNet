# LAMMPS with AlphaNet

Choose a route based on the simulation cell and the LAMMPS build. Both examples below use the same locally supplied **OMat24** model on 216 Si atoms. Use an MPI-enabled shared LAMMPS build and run the example driver with one MPI rank and one visible CUDA GPU.

| Route | When to use it | LAMMPS requirements |
| --- | --- | --- |
| `fix external` | Large orthorhombic periodic cells, single-GPU spatial partitioning | Python library and the [external force callback](https://docs.lammps.org/fix_external.html) |
| Kokkos ML-IAP Unified | Native edge forces or accelerated inference using LAMMPS neighbor lists | PYTHON, ML-IAP, ML-SNAP, KOKKOS CUDA and [Unified Python support](https://docs.lammps.org/pair_mliap.html) |

## Prepare the environment

Install a suitable CUDA PyTorch environment first. The [installation guide](docs/installation.md) lists the measured versions. Install the Python bindings from your own LAMMPS build with the [matching shared library](https://docs.lammps.org/Python_install.html). Build LAMMPS and mpi4py against the same MPI implementation.

```bash
python -m pip install -e ".[lammps,cuda]"
# Supply a compatible local model as described in docs/MODEL_CARDS.md.
python -c "from lammps import lammps; lmp=lammps(); print(lmp.version()); lmp.close()"
python -c "import torch, cupy, triton; print(torch.cuda.get_device_name(0))"
```

For the Kokkos route, the measured Linux build used the following CMake options with the LAMMPS 22 Jul 2025 source tree. Run the build commands from the root of that tree. Replace `AMPERE80` for other architectures. Install Cython and the Python development headers before configuration.

```bash
cmake -S cmake -B build \
  -D CMAKE_BUILD_TYPE=Release -D BUILD_SHARED_LIBS=ON -D BUILD_MPI=ON \
  -D CMAKE_CXX_COMPILER="$PWD/lib/kokkos/bin/nvcc_wrapper" \
  -D PKG_PYTHON=ON -D PKG_ML-IAP=ON -D PKG_ML-SNAP=ON \
  -D MLIAP_ENABLE_PYTHON=ON -D PKG_KOKKOS=ON \
  -D Kokkos_ENABLE_CUDA=ON -D Kokkos_ENABLE_CUDA_LAMBDA=ON \
  -D Kokkos_ARCH_AMPERE80=ON -D Kokkos_ENABLE_OPENMP=OFF
cmake --build build --parallel 8
cmake --build build --target install-python
```

Two source patches are included for specific builds. Check each patch against the exact checkout before using it. Apply it before compiling and rebuild the Python library. Keep Unix line endings.

- [Kokkos host staging](docs/lammps/lammps-host-stage.patch) was present in the tested Kokkos build. It routes ML-IAP communication through device packing with host-staged MPI when GPU-aware MPI is disabled. This matters for exchanges using CUDA tensors. Revalidate ghost and reverse-force exchange on every target MPI stack.
- [ML-IAP neighbor storage](docs/lammps/lammps-neighbors.patch) changes the host neighbor-array width to the maximum per-site count. It is only relevant to host-side ML-IAP builds with the oversized allocation. The `fix external` route bypasses this neighbor storage. The documented domain benchmarks require neither patch.

Example dry run in a LAMMPS source tree, with `ALPHANET_ROOT` set to the absolute AlphaNet checkout path.

```bash
git apply --check "$ALPHANET_ROOT/docs/lammps/lammps-host-stage.patch"
# For a build that needs the patch
git apply "$ALPHANET_ROOT/docs/lammps/lammps-host-stage.patch"
```

## Large cells with fix external

From the AlphaNet checkout, run the [small example](examples/si_external.in) before increasing the system size.

```bash
model=weights/alphanet-omat24.safetensors
python run_lammps.py -i examples/si_external.in -m "$model" \
  --external --elements Si --preset fp32 --block 64
```

The input must contain a single line `# ALPHANET` after creating the box, atoms and masses. The driver executes the first part, installs the callback, then executes the integration commands. Choose `units metal`, `atom_style atomic`, `boundary p p p` and Verlet integration. Use an axis-aligned orthorhombic cell whose shortest side is greater than twice the model cutoff throughout the run. Omit pair and k-space styles. List one element per LAMMPS atom type **in type order**.

The supplied templates use [C∞ settings](docs/phase.md). Use `fp32`, `balanced` or `fast` on the domain path. Override `--phase-width` only when intentionally changing the potential. Rebuild any saved local object after changing its settings or the implementation.

Each domain owns a subset of site energies. Neighboring domains supply enough surrounding atoms for the complete receptive field. Reverse differentiation propagates derivatives to all affected atoms. Energy, forces, per-atom energies and the global virial are returned to LAMMPS. The full simulation uses a single potential. See [memory controls](docs/inference.md#single-gpu-domain-inference) and [benchmark recipes](docs/benchmarks.md).

A Python driver can install the callback directly after defining the simulation cell. Keep the handle alive and check it after each run, including `run 0`. A Python exception inside a C callback is saved until `check()` raises it.

```python
from lammps import lammps
from alphanet.infer.domains import DomainPotential, DomainSettings

potential = DomainPotential("weights/alphanet-omat24.safetensors", settings=DomainSettings(block=64))
lmp = lammps(cmdargs=["-log", "none"])
try:
    lmp.commands_string("""
units metal
atom_style atomic
boundary p p p
lattice diamond 5.435
region box block 0 3 0 3 0 3
create_box 1 box
create_atoms 1 box
mass 1 28.0855
""")
    handle = potential.install_lammps(lmp, [14])
    lmp.command("run 0")
    handle.check()
    print(lmp.get_thermo("pe"))
finally:
    lmp.close()
```

## Kokkos ML-IAP

The [Kokkos example](examples/si_kokkos.in) uses `pair_style mliap/kk unified EXISTS 0` and `pair_coeff * * Si`. The Python driver calls `activate_mliappy_kokkos` and `load_unified_kokkos` to register the model before processing that input. Keep the `EXISTS` placeholder. The example uses `newton on` and Kokkos half neighbor mode. ML-IAP requests the directed edges for its model.

```bash
model=weights/alphanet-omat24.safetensors
python run_lammps.py -i examples/si_kokkos.in -m "$model" --precision 32
ALPHANET_MLIAP_MODE=fp3+graph ALPHANET_MLIAP_IO=local \
  python run_lammps.py -i examples/si_kokkos.in -m "$model" --precision 32
```

Start with `native` and `ALPHANET_MLIAP_IO=host`, the defaults. The host path copies arrays through main memory. `fp3+graph` enables the frozen-weight fast path and CUDA graph replay. `local` remaps ghost sources to local owners on a single rank. It requires CUDA FP32 Kokkos arrays. `device` retains device-side communication. Validate the rank count, neighbor configuration and communication separately before using multiple ranks. The example runner and all large-domain measurements here are single rank.

For environments that need a serialized ML-IAP object, create it locally with the matching package and model. Python pickles can execute code. Only load a file produced in your trusted environment.

```bash
alpha-lammps -m weights/alphanet-omat24.safetensors -o local.pt --dtype float32
python run_lammps.py -i examples/si_kokkos.in --trusted-pickle local.pt
```

## Verify a deployment

```bash
python scripts/check_kokkos.py --mode native --io host --steps 3 --blocks 2 --output kokkos_native.json
python scripts/check_kokkos.py --mode fp3+graph --io local --steps 10 --blocks 3 --output kokkos_graph.json
python scripts/check_mliap_edges.py
python scripts/benchmark_domains.py --preset fp32 --repeat 3 --steps 2 --output domain.json
```

The Kokkos test compares the initial forces, energies, virial pressure and sum of site energies with a native calculation on the same coordinates. Keep the LAMMPS pressure convention and ASE stress convention separate. The LAMMPS sign is positive for compression. Small-cell equivalence, scaling, and stability over a long trajectory are distinct checks.
