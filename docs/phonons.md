# Direct harmonic response

To check an imaginary mode, evaluate the second derivative of the same energy that produced the forces. This calculation needs a periodic unit cell and fractional wave vectors. It does not need a displacement amplitude, a supercell or a real-space force-constant cutoff beyond the interactions already in the model.

## Get started

Use a structure relaxed with the same [local potential](MODEL_CARDS.md) and verify forces and stress. The tool uses the supplied cell and masses.

```bash
python scripts/check_bloch.py \
  --model weights/alphanet-omat24.safetensors \
  --input relaxed.cif --q 0 0 0 --q 0.25 0 0 --output phonons.json
```

The PyTorch backend uses FP64 by default. For a GPU use `--device cuda --batch-size 8` and reduce the batch size if necessary. To use the independent JAX implementation, install the JAX extra and set `JAX_ENABLE_X64=1` before starting the process. Pass `--backend jax` with the default batch size.

```python
import numpy as np
from ase.io import read
from alphanet.infer.phonons import TorchBlochPhonons

atoms = read("relaxed.cif", index=0)
solver = TorchBlochPhonons("weights/alphanet-omat24.safetensors", batch_size=2)
q = [[0, 0, 0], [0.25, 0, 0]]
D = solver.dynamical_matrices(atoms, q)
values, modes = np.linalg.eigh(D)
frequencies = np.sign(values) * np.sqrt(np.abs(values))
print(frequencies)  # THz
```

The shape of `D` is $(n_q,3N,3N)$ for $N$ atoms. Eigenvalues are in THz² and eigenvectors use mass-weighted Cartesian coordinates. The phase convention includes the cell translation of the sender and excludes the basis-position phase. Reciprocal coordinates are fractions of the reciprocal basis for the **supplied cell**. A change of cell basis requires a corresponding transformation of the wave vectors.

## Interpret a negative value

- A negative signed frequency means that the mass-weighted energy Hessian has a negative eigenvalue. The code preserves its sign. At Γ check the three translations against the numerical tolerance first.
- Recheck relaxation, pressure, symmetry constraints, species and masses. A symmetry-preserving relaxation can leave a structure at a saddle point. Inspect the eigenvector and the energy along it.
- For a finite-displacement comparison, vary both the displacement and the supercell. A small displacement reduces truncation error but can expose force roundoff. A finite real-space representation can change interpolated modes even as the amplitude goes to zero.
- A direct negative eigenvalue establishes local negative curvature **in this model**. Determine the physical stability independently. The implementation contains no nonanalytic dipole correction, electronic response calculation or finite-temperature stabilization. Sampling a finite set of wave vectors cannot certify the entire Brillouin zone.
- Harmonic response alone provides no phonon lifetimes. Thermal transport also depends on higher-order force constants and the numerical transport method.

## Verify a mode in a real supercell

Export one branch of one wave vector, then check its curvature with a separate energy calculation. Use the same checkpoint and the same structure throughout.

```bash
model=weights/alphanet-omat24.safetensors
python scripts/check_bloch.py --model "$model" --input relaxed.cif \
  --q 0.25 0 0 --band 0 --mode-output mode.extxyz --output bloch.json
python scripts/check_mode_curvature.py --model "$model" --input mode.extxyz \
  --amplitudes 0.003 0.0003 0.0001 --output curvature.json
```

Branches are sorted by eigenvalue and numbered from zero. The [mode constructor](../alphanet/infer/modes.py) removes the square-root masses and applies the complex phase for each **cell translation**. It chooses a nonzero real standing wave, normalizes its largest atomic displacement to one and writes the Cartesian `mode` array and masses. Each amplitude is the maximum atomic displacement in Å. The check evaluates the energy at both signs of the displacement, projects the forces and computes a second derivative with automatic differentiation. For small curvature, inspect several amplitudes and expect cancellation error in energy differences.

For a rational fractional wave vector, the number of cells is the least common denominator of its components. For example, $(1/2,1/3,0)$ uses six unit cells. The default limit is 256. Increase `--max-cells` only when the full supercell Hessian-vector product fits in memory. The export rejects wave vectors without a sufficiently accurate representation under this bound. For full coordinate precision, call `commensurate_mode(atoms, q, eigenvector)` in Python and use the returned ASE object directly. File round trips can introduce small coordinate changes.

## Check homogeneous strain separately

```bash
python scripts/check_elastic.py --model weights/alphanet-omat24.safetensors \
  --input relaxed.cif --output elastic.json
```

Use a small three-dimensional periodic cell with converged forces and stress. The [script](../scripts/check_elastic.py) differentiates the FP64 energy with respect to strain and Cartesian internal displacements in the primitive cell. It reports the residual stress and force, the stiffness matrix in conventional Voigt notation (xx, yy, zz, yz, xz, xy), the eigenvalues in an orthonormal Kelvin basis and the softest unit strain. It also checks the curvature by finite differences. Use `--clamped-only` to skip the internal Hessian for a larger cell.

Let $e$ be the symmetric Green–Lagrange strain. The implementation uses $I+e-e^2/2$ for the deformation gradient, which has the required derivatives through order two at zero. The clamped matrix moves atoms with the cell at fixed fractional coordinates. To compute the relaxed matrix, first remove uniform translations. For the remaining internal Hessian $K$ and mixed derivatives $B=E_{ue}$, the correction to the clamped matrix is $-B^T K^{-1} B/V$. The finite differences follow the associated linear internal displacement. An unstable or unresolved internal mode leaves the relaxed result undefined. Repeating the calculation in a different cell may permit additional modes.

Check equilibrium before interpreting the result. With a finite reference stress, these energy curvatures need additional stress terms for mechanical stability under load. Even at zero stress a positive strain Hessian leaves open the possibility of an unstable finite wave vector. For background see [elastic response in CASTEP](https://castep-docs.github.io/castep-docs/documentation/Elastic_Constants/overview/) and [Mouhat and Coudert on elastic stability](https://arxiv.org/abs/1410.0065).

### Angular moments and shear

Consider an isolated first shell with three opposite pairs, as in an ideal rock salt crystal. A shear at fixed bond lengths can leave radial sums and the mean vector unchanged. The [second angular moment](phase.md#optional-shell-energy) can distinguish those environments. The training templates also include the third and fourth moments. Their combined energy changes both the response and the equilibrium structure.

A finite wave-vector mesh can miss a soft acoustic mode near the origin. Check the homogeneous strain response independently.

## How the calculation works

A perturbation at wave vector $q$ shifts a sender in periodic image $R$ by phase $\theta=2\pi q\cdot R$. This phase shift must reach every sender state in message passing, including the features used by the local-frame projection. Applying it only to edge vectors misses paths spanning several layers.

The [implementation](../alphanet/infer/phonons.py) represents real displacements using phases $\phi_k=2\pi k/3$ with $k=0,1,2$. For cosine and sine amplitudes $a,b$ and masses $M$ use

$$u_k=M^{-1/2}(a\cos\phi_k+b\sin\phi_k).$$

For a field $y$ sampled at these phases, define

$$
(T_\theta y)_k=\overline y+\cos\theta\,(y_k-\overline y)
+\sin\theta\,(y_{k+1}-y_{k-1})/\sqrt3,
$$

with indices taken modulo three. The operation preserves constants and shifts the first harmonics exactly. At zero amplitude all samples agree. First variations are first harmonics, and at second order the phase average retains only the constant component. The second harmonic aliases into the first-harmonic subspace, whose mean is zero. Subsequent linearized operations preserve that zero mean. This justifies the three samples for the **averaged quadratic response only**. Do not use them to approximate finite-amplitude waves or cubic force constants.

Differentiate $2\sum_k E_k/3$ at $a=b=0$. The cosine columns give $D=H_{aa}-iH_{ba}$ after unit conversion. Each matrix must be finite and Hermitian. The implementations average the two conjugate entries only after checking this property. PyTorch evaluates independent wave vectors together. JAX uses forward-over-reverse differentiation.

## PhononDB-PBE thermal conductivity

The [reproduction script](../scripts/benchmark_phonondb.py) evaluates a single structure, a subset or all 103 entries. Download the two **unmodified** files from [Matbench Discovery's data manifest](https://github.com/janosh/matbench-discovery/blob/e8501594c96feb412b1bbb62ab05b772f469abad/matbench_discovery/data-files.yml#L70-L79). The script checks both digests before use. Cite the underlying PhononDB and Matbench Discovery work.

```bash
python -m pip install -e ".[phonons]"
curl --fail --location https://figshare.com/files/52179965 -o phonondb.extxyz
curl --fail --location https://figshare.com/files/68221426 -o reference.json.gz
python scripts/benchmark_phonondb.py \
  --structures phonondb.extxyz --reference reference.json.gz \
  --model weights/alphanet-omat24.safetensors \
  --id mp-23251 --id mp-1500 --output results/subset
```

Omit both `--id` arguments to calculate the full set. Run small cases first. Third-order force constants and Wigner transport are computationally expensive. `--device cuda` runs the displaced structures on a GPU. The relaxations and phono3py transport solver use the CPU. The command writes a JSON record per completed material and a separate summary. Use a new output directory for a different configuration. Repeating an identical command reuses completed records.

For a harmonic-only diagnostic, use `--harmonic-only --distance 0.003 --direct` in a new directory. The direct calculation covers all irreducible points on each supplied grid. It uses the masses and primitive cells obtained by phono3py. The standard transport result always uses the original 0.03 Å finite displacements. The optional direct spectrum does not replace those force constants.

With `--direct`, each record includes the primitive cell with the actual masses, the fractional wave vector `q_at_non_gamma_min` and the zero-based `band_at_non_gamma_min`. Restore the primitive cell with `ase.Atoms(**record["primitive"])`. Pass this cell and that wave vector to the [mode check](#verify-a-mode-in-a-real-supercell). The record's top-level cell is the relaxed input cell and can have a different reciprocal basis.

### Protocol

- ASE FIRE with `FixSymmetry` and `FrechetCellFilter` relaxes coordinates and the three axial strains. Shears are fixed. The maximum filtered force must fall below $10^{-4}$ in 300 steps. Space groups use a tolerance of $10^{-5}$.
- FP64 displacements use the dataset supercells and meshes, automatic plus/minus selection and force-constant symmetrization. A negative frequency away from Γ or a negative optical mode at Γ disqualifies a structure. At Γ the three modes closest to zero have a tolerance of 0.01 THz.
- Transport uses phono3py 3.31.1 at 300 K, MS-SMM19 with the relaxation-time approximation, isotope scattering, `boundary_mfp=1e6` and no nonanalytic correction. The heat-capacity partition of the coherence term follows the [benchmark implementation](https://github.com/janosh/matbench-discovery/tree/e8501594c96feb412b1bbb62ab05b772f469abad/matbench_discovery).
- The script compares matching wave vectors, multiplicities and mode shapes. It checks that mode sums reconstruct both conductivities. For each material, sum the absolute mode-resolved errors after averaging the three diagonal components, divide by the total mesh weight, double and divide by the sum of predicted and reference conductivities. The maximum score of 2 also applies to imaginary modes or broken symmetry. Smaller values indicate better agreement. See the [upstream metric](https://github.com/janosh/matbench-discovery/blob/e8501594c96feb412b1bbb62ab05b772f469abad/matbench_discovery/metrics/phonons.py).
- An upstream score requires the complete benchmark pipeline. Report a subset as a diagnostic and disclose any overlap with model development data.

## PBE force-displacement checks on two further samples

The [manifest](pbe-samples.csv) identifies two disjoint groups of 64 [Alexandria PBE phonon files](https://alexandria.icams.rub.de/datasets.html). Cite [the underlying study](https://arxiv.org/abs/2412.16551) and the [MDR collection](https://doi.org/10.48505/nims.4197). The script downloads only the selected compressed YAMLs when requested and verifies their size and SHA-256. With the files already on disk, omit `--download`.

```bash
python scripts/benchmark_pbe.py --cohort A --structures data/pbe --download \
  --model weights/alphanet-omat24.safetensors --output pbe-a.json
python scripts/benchmark_pbe.py --cohort B --structures data/pbe --download \
  --model weights/alphanet-omat24.safetensors --output pbe-b.json
```

Add `--id mp-23383` to the first command for a one-material check. The CPU calculation uses FP64. The PBE structures, supercells and displacements remain fixed. We subtract the model's undisplaced forces from every displaced force array. Both sets have net force drift removed before fitting and symmetrizing second-order force constants with phonopy. There is no relaxation or added dipole term. The result measures the local response around the supplied geometry, which may be away from an equilibrium of the model.

At each point of a Γ-centered 5 × 5 × 5 mesh, sort signed frequencies by branch, average absolute errors over branches, then weight points by multiplicity. The summary gives each material the same weight. For the instability counts only, remove the three modes closest to zero at Γ and flag any remaining frequency below −0.1 THz. This separate diagnostic uses a different threshold from the 103-material transport protocol. Both stable and unstable PBE cases are included.

We excluded material IDs in the 103-material set. For each cohort we selected 16 IDs from each compressed-file size range in bytes, [0, 10000), [10000, 20000), [20000, 50000) and [50000, 100000). Cohort A uses the smallest SHA-256 values of `alphanet/0.2.0/<ID>`. Cohort B excludes cohort A and uses `alphanet/0.2.0/repeat/<ID>`. This procedure favors smaller calculations. Cohort A was inspected during development. File identifiers do not rule out overlap with pretraining or chemically similar structures. Treat these as diagnostics on the named files.

## Validation and background

[The regression test](../tests/test_bloch.py) compares both implementations with explicit supercell differentiation on a triclinic two-species crystal with unequal masses. It checks complex matrix entries, $\Gamma$ translations, $D(-q)=D(q)^*$, periodicity and the optional anisotropy energy. Run `JAX_ENABLE_X64=1 python -m pytest tests/test_bloch.py` with the JAX extra installed to exercise both backends.

For related methods see [da Silva, Wang and Marques, primitive-cell linear response](https://arxiv.org/abs/2610.23545). For supervised correction of a potential's second derivatives, see [Koker et al., PFT](https://proceedings.mlr.press/v306/koker26a.html).
