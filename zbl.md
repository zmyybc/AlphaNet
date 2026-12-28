# Smoothness and short-range repulsion

The [four-layer training configuration](examples/config_pretrained.json) uses a C∞ continuation for the scalar angle, neighbor cutoff and normalization floors. Forces and stress follow from the same scalar energy. The [derivation and tests](docs/phase.md) specify the domain of this guarantee.

| Embedded setting | Value | Role |
| --- | --- | --- |
| `cinf` | `true` | Flatten joins to all orders |
| `phase_width` | 0.5 radians | Half-width of the angular transition |
| `smooth_cutoff` | `true` | Weight the local frame and both message types |
| `smooth_angle` | `false` | Preserve the trained scalar channel count |
| `moment_strength`, `moment_l3`, `moment_l4` | 0.02 eV/Å² each | Add fixed angular terms of orders 2, 3 and 4 |
| `zbl` | `true` | Load the six constant buffers |
| `apply_zbl` | `false` | Exclude explicit screened repulsion from the energy |

The buffers are present for state compatibility. The training configuration leaves the ZBL energy off. Validate short-range collisions separately.

## ZBL term

The available ZBL switch is C¹ at its outer boundary. The configuration rejects `apply_zbl=true` with `cinf=true`. For a separate fit with this short-range term, set the three moment coefficients to zero, `cinf=false`, `zbl=true` and `apply_zbl=true` from the start. This registers the buffers and adds a screened Coulomb interaction with a cosine switch to zero at 1 Å. The full directed neighbor graph counts each pair twice. The implementation assigns half of the pair energy to each direction, and differentiates the resulting total for forces and stress.

This option requires additive single-target energy, a cutoff of at least 1 Å, and no sigmoid. Use native PyTorch, JAX or native ML-IAP. Domain inference and the accelerated ML-IAP modes reject the explicit term. The [implementation](alphanet/models/zbl.py) validates nonnegative normalized weights, positive exponents and positive screening constants.

## Check a model

Use a [compatible local OMat24 checkpoint](docs/MODEL_CARDS.md) with the smooth profile above.

```bash
export ALPHANET_CHECKPOINT=weights/alphanet-omat24.safetensors
python scripts/check_cutoff.py --output cutoff.json
python scripts/check_continuity.py --refine 22 --output continuity.json
```

## Reading the results

The first diagnostic moves one Si neighbor through 5 Å. It compares a rebuilt graph with a fixed graph retaining that pair. The two directed edges are removed together. Check that the energy and force differences decrease with the displacement and that retaining a pair at the cutoff agrees with deleting it. Use double precision to separate a discontinuity from floating-point noise.

The second check scans water in a periodic box. It compares the energy increment against the integral of the force, tracks neighbor changes and refines the worst interval in each group. The [benchmark report](docs/benchmarks.md) explains what the residual measures.
