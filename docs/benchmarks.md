# Numerical checks and performance

Use these checks to evaluate a local checkpoint before training or deploying it. No accuracy or speed measurement here applies to a future weight release. Record the code commit, model digest, phase map, angular coefficients, precision, hardware and software versions alongside each result.

## Installation and inputs

Run from the checkout with the [required extras](installation.md). Unit tests use synthetic systems. The [copper example](../README.md#install) tests the full CPU training path without a pretrained model.

```bash
python -m pip install -e ".[train,test]"
python -m pytest -q
```

The scripts below use [four-layer local inputs](MODEL_CARDS.md). Limit `validate_release.py` with `--models omat24` to check a single file. Use `--directory` to supply the directory containing the expected filenames. All four are needed for the conversion test. The programs do not update their inputs.

```bash
python scripts/check_phase_training.py --output conversion.json
python scripts/validate_release.py --mechanics --output mechanics.json
```

Check that the conversion preserves the keys, dtype, shape and bytes of all 176 tensors. The conversion test checks the forward pass and differentiates an objective involving forces and stress. The [training guide](training.md) explains how to retain optimizer state across a change of energy function.

### Forces, stress and periodic images

Use FP64 and the unfused implementation. Rotate the atoms and cell together, permute the atoms and repeat a cell. Check energy extensivity, the transformation of the forces and stress, and the net force. The mechanics test compares three directional derivatives of energy to projected forces and checks the six independent strain components. Its JSON file reports the residuals in eV/Å and eV/Å³. A failure in one component warrants investigation even if the mean error looks small.

### Coordination and extrapolation

Test the environments that an atom will encounter, including intermediate states. For example, a gas molecule can dissociate on a surface or leave it. Compare a fixed model snapshot on isolated molecules, a separation scan and a set of relevant trajectory frames.

```bash
python scripts/check_coordination.py --model candidate.safetensors \
    --molecules CO CO2 CH4 C6H6 --pair C O --distances 1.1 1.5 2.0 3.0 4.9 5.1 \
    --output molecules.json
python scripts/check_coordination.py --model candidate.safetensors \
    --input path.extxyz --output trajectory.json
```

The CPU FP64 check uses the embedded model settings and reads every frame with its cell and periodicity. It ignores constraints when measuring the maximum force norm. Neighbor counts include periodic images inside the model cutoff. The output identifies the site with the largest force (zero-based) and reports the maximum absolute scalar channel and maximum vector channel norm before and after each feature update. Record `normalized_fte` with the model digest. Use these traces to locate amplification. Hidden feature magnitudes have no universal physical threshold.

The process exits with status 1 on nonfinite predictions or features. Add `--max-force VALUE` in eV/Å to fail on finite forces above a limit justified by your reference data. Both checks leave the raw predictions unchanged. Reports require a new filename. A pass without a force limit only establishes finiteness. Compare forces, energies and reaction paths with independent reference data before using a candidate for chemistry.

## Device checks

Install the optional [JAX and CUDA dependencies](installation.md). The last three commands require a compatible CUDA GPU and Triton. For ML-IAP, build and install the [LAMMPS dependencies](../mliap_lammps.md) first.

```bash
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu python scripts/validate_release.py --jax --mechanics --output jax.json
python scripts/check_training_parity.py --output gradients.json
python scripts/validate_release.py --device cuda --domains --output cuda.json
python scripts/check_kokkos.py --mode fp3+graph --io local --steps 10 --blocks 3 --output kokkos.json
```

The gradient check compares the ordinary and fused GPU paths at identical weights and geometry. It uses identical sensitivities on energy, forces and stress, exercises mixed derivatives and checks both the global gradient and each tensor. The AQCat25 case omits stress in this check. The program requires the supported fused kernels to run, so a silent fallback cannot pass.

## Smoothness and integration

The [phase guide](phase.md#reproduce-the-checks) gives the complete set of CPU commands. For a GPU comparison, first generate the scan and then use the same checkpoint for the second command.

```bash
python scripts/check_continuity.py --refine 22 --output scan.json
python scripts/check_phase_branches.py --scan scan.json --output branches.json
python scripts/check_phase_crossing.py --output crossings.json
python scripts/check_cutoff.py --output cutoff.json
```

The first test displaces one atom in a periodic water box through 300 intervals. It compares the energy change with trapezoidal force work. It bisects the largest residual with a changed edge set and the largest with the same edges. The crossing test separately locates a sign change of the imaginary part of a message with negative real part. Inspect energy, force and work residuals at successively smaller displacements. For [higher derivatives](phase.md#third-and-fourth-derivatives), add `--derivatives` to the crossing test. Finite samples complement the [mathematical argument](phase.md#why-the-joins-are-flat).

For a short constant-energy trajectory, run `scripts/check_phase_dynamics.py` at both supplied time steps. Report the energy range per atom as well as momentum change and the full trace. Repeat for longer times and multiple seeds before choosing an integration step for production.

### Harmonic cross-checks

For a [periodic primitive cell](phonons.md), compare the direct dynamical matrix with a commensurate real-space displacement. Check analytic forces before interpreting the sign of a soft mode. The [thermal protocol](phonons.md#phonondb-pbe-thermal-conductivity) and [PBE displacement sets](phonons.md#pbe-force-displacement-checks-on-two-further-samples) need separate reference data.

## Cost of the optional shell energy

Use the same local model, device and starting state for each pair of measurements. The two evaluations keep the same neural weights. One disables the shell energies in memory and the other enables the requested orders. Both trajectories keep their own potential fixed. These checks measure the cost of the extra calculation. They do not estimate the quality of a fitted model.

```bash
python scripts/benchmark_moment.py --case si --orders 2 3 4 --strength 0.02 --output si-terms.json
python scripts/benchmark_moment.py --case co-pt --orders 2 3 4 --strength 0.02 --output pt-terms.json
```

## Single-GPU molecular dynamics

Use one MPI rank, a CUDA GPU and the [LAMMPS external force interface](../mliap_lammps.md). Set `ALPHANET_CHECKPOINT` to a compatible OMat24-style local model. Each domain owns site energies and includes all the neighbors required by the graph. The choice of preset affects both memory use and arithmetic.

The periodic diamond-Si cells have lattice constant 5.435 Å. Independent coordinate perturbations use a Gaussian standard deviation of 0.02 Å and seed 4. Velocities start at 100 K with seed 472613. The integrator uses NVE with a 0.5 fs step. GPU synchronization surrounds each timed LAMMPS command. Initialization, the first `run 0`, accuracy checks and file output are separate from the timed integration steps. A single step includes graph maintenance, force evaluation and integration.

### Reproduce the measurements

Start at 216 atoms. The commands below compare the same starting configuration. Choose new output filenames for each repeat.

```bash
export ALPHANET_CHECKPOINT=weights/alphanet-omat24.safetensors
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python scripts/benchmark_domains.py --preset native64 --repeat 3 --steps 0 \
  --save-reference native64.dat --output native64.json
python scripts/benchmark_domains.py --preset fast --repeat 3 --steps 3 \
  --save-reference fast.dat --save-last fast-last.dat --output fast.json
python scripts/frame_io.py native64.dat fast.dat --output fast-v64.json
```

For a cubic diamond cell the atom count is `8 * repeat**3`. A repeat of 85 gives 4,913,000 atoms and 108 gives 10,077,696. Increase the repeat for both commands together. Before a large run, verify host memory and disk space as well as the GPU budget. Set `CUDA_VISIBLE_DEVICES` to one full GPU UUID and add `--monitor-ms 50` for a sampled device-memory trace. Use independent initial and final frame checks and report the actual number of completed integration steps. See [contributing](../CONTRIBUTING.md) for the measurement checklist.

### Run the 10,077,696-atom case

Use a compatible local checkpoint and the environment above. The `fast` preset selects a 5 × 4 × 4 body-centered cubic partition grid for this cell. This grid controls how the engine groups atoms in space. The simulated crystal is diamond Si.

```bash
python scripts/benchmark_domains.py --preset fast --repeat 108 --steps 3 \
  --save-reference si-10m-initial.dat --save-last si-10m-final.dat --output si-10m.json
```

The report records the checkpoint digest, phase settings, GPU and domain schedule. Use `rows[1:]` for the integration steps and `wall_s` for the elapsed time per step. With `--monitor-ms 50`, check `memory_trace` for sampling errors and use `device_peak_bytes` for the sampled peak across the GPU.

Compare runs with the same checkpoint and starting coordinates. For the C∞ model, the engine evaluates the continuous descriptor networks directly. Measure throughput for the model configuration in use.
