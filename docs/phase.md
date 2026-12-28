# Smooth energy, forces and higher derivatives

The [training examples](training.md) use the same scalar continuation. The copper example produces a small standalone model for the checks below.

```python
from alphanet.checkpoints import load_model

model, cfg = load_model("runs/cu.safetensors", precision="64")
assert cfg.cinf and cfg.phase_width == 0.5 and cfg.smooth_cutoff
assert not cfg.smooth_angle and not cfg.apply_zbl
assert cfg.normalized_fte
assert cfg.moment_strength == cfg.moment_l3 == cfg.moment_l4 == 0.02
```

**What C∞ means here.** In real arithmetic the model energy is infinitely differentiable with respect to positions and continuous cell deformations, including when a neighbor crosses the cutoff. Its forces are the negative energy gradient. This statement assumes a fixed finite composition, distinct nuclei including periodic images, a nonsingular periodic cell, evaluation mode and complete neighbor lists. Never prune to a fixed number of nearest neighbors. A change in composition, an unconverged relaxation or an external force requires its own analysis.

Floating-point evaluations have roundoff. Domain decomposition can change summation order. Low-rank projections and mixed precision can change the computed potential or its derivatives. Use the unfused FP64 implementation for derivative checks. Smoothness alone gives no bound on the magnitude of a derivative or the sign of a Hessian eigenvalue.

## Normalized feature interactions

All training examples use `normalized_fte=true`. The [interaction](../alphanet/models/fte.py) acts on each atom separately. It has no learned scales, chemical rules, data statistics or extra losses.

Let $H$ be the hidden width. Project the vector state into two banks $a,b$ of $H$ three-vectors each. A squared length enters the scalar network, a dot product enters the scalar residual, and a gate multiplies $b$ for the vector residual. With raw inputs a vector of size $r$ can contribute terms of order $r^2$ to the scalar and $r^3$ to the next vector. The next layer can multiply these terms again. Scalar channels also have a feedback path when the vector vanishes.

For a bank $z$ of $n$ real components define

$$
q_n(z)=\frac{\lVert z\rVert_2^2}{n}, \qquad
N_n(z)=\frac{z}{(1+q_n(z)^2/H)^{1/4}}.
$$

The scale uses only squared norms. Rotations and reflections commute with the map. The denominator is positive even at zero. For $t=q_n(z)^2/H$, the tangential and radial derivatives are $(1+t)^{-1/4}$ and $(1+t)^{-5/4}$. Both lie in $(0,1]$. The output length increases strictly along every ray. The leading correction near zero is fifth order. There is no clipping point.

1. Sum all incoming vector messages for the atom, including all tiles, then apply $N_{3H}$ before the residual addition.
2. Use $(a',b')=N_{6H}((a,b))$ before computing any squared length or dot product. The scalar network receives the current scalar state and the channelwise squared lengths of $a'$.
3. Denote the three scalar network outputs by $u,v,g$. Update each channel $j$ with

$$
\Delta x_j = [N_H((u+v)/\sqrt{2})]_j + \frac{a'_j\cdot b'_j}{\sqrt{2H}}, \qquad
\Delta V_j = [N_H(g)]_j\, b'_j.
$$

**Bound per atom.** Write $B=H^{1/4}$. The mean square after normalization is $q/\sqrt{1+q^2/H}<B^2$. Hence $\lVert a'\rVert_F^2+\lVert b'\rVert_F^2\le 6HB^2$. By Cauchy–Schwarz, the Euclidean norm of the vector of channelwise dot products is at most $\lVert a'\rVert_F\lVert b'\rVert_F\le 3HB^2$. The feature interaction therefore satisfies

$$
\lVert\Delta x\rVert_\infty \le \lVert\Delta x\rVert_2
\le H^{3/4}+3H/\sqrt{2}, \qquad
\frac{\lVert\Delta V\rVert_F}{\sqrt{3H}}\le \sqrt{2H}\,B^2 .
$$

At $H=176$ the largest absolute scalar increment from this interaction is below 422, regardless of the incoming features and finite weights in real arithmetic. The bound applies to the increment, so an existing large residual can persist.

The scalar message has a separate residual addition. With `has_norm_before_flag=true`, LayerNorm over $D$ channels uses $\epsilon=1/D$. Before the learned affine transform this maps the centered message $c$ to $\sqrt{D}\,c/\sqrt{1+\lVert c\rVert^2}$. The learned affine scale and bias set a finite bound for that addition. Without joint LayerNorm the scalar message uses $N_H$ directly. Thus successive layers add bounded increments. This argument gives no bound on physical forces, floating-point overflow or the error in an extrapolated energy.

A missing `normalized_fte` field preserves the existing checkpoint formula. To change only the interaction and message normalization, call `load_model(path, normalized_fte=True)` or explicitly [migrate a checkpoint](training.md#switch-a-scalar-checkpoint-to-the-continuous-phase).

## Third and fourth derivatives

Use `precision="64"` and unfused PyTorch operations when differentiating the potential more than twice. The FP64 implementation of [layer normalization](../alphanet/models/alphanet.py) computes the mean and variance in the computation graph. This keeps their derivatives available for repeated differentiation. Single-precision training retains the native normalization kernel for energies, forces, stresses and their parameter gradients. Limit this path to first and second derivatives.

The order of an angular moment describes the geometry entering the energy. It does not specify the number of times the energy is differentiated. Adding the three moment terms leaves the training objective and the number of differentiation steps unchanged.

The [regression tests](../tests/test_higher_derivatives.py) check the first five derivatives of normalization against an independent power series and the first four derivatives of a model energy against finite differences. To check a local four-layer model at an actual angular crossing, run the following command from the checkout.

```bash
python scripts/check_phase_crossing.py --models omat24 --derivatives --output high-order.json
```

The displacement parameter $s$ is in Å. The largest atomic displacement along the path is $|s|$. In `directional_derivatives`, `center` stores energy followed by its first four derivatives in eV/Å$^k$ for order $k$. At each offset $h$, the left and right values test continuity. The central difference of each derivative estimates the next order at the center. Compare each error with its corresponding scale at several offsets. Repeated differentiation needs substantially more memory than a force evaluation.

## Reuse a checkpoint

For a trusted scalar checkpoint with a compatible architecture, save a new file containing the smooth phase, radial cutoff, normalized interactions and angular moment settings.

```bash
alpha-freeze -m runs/last.ckpt -o runs/smooth.safetensors \
  --smooth-cutoff --phase-width 0.5 --cinf --normalized-fte \
  --moment-strength 0.02 --moment-l3 0.02 --moment-l4 0.02
alpha-predict crystal.cif -m runs/smooth.safetensors --stress -o predictions.extxyz
```

A plain state dictionary needs the original architecture in `-c training.json`. Keep the source for resuming training. The conversion preserves all learned tensors. **It changes the potential.** Compare energies, forces, stress and vibrational stability on representative structures. Changing a hard cutoff also changes the neighbor mean and the weighting of messages. To update the parameters, follow [fine-tuning or resume](training.md#switch-a-scalar-checkpoint-to-the-continuous-phase).

- `cinf=true` needs a scalar phase with $0<\delta\le\pi/2$, `smooth_cutoff=true`, sum aggregation, sum readout and `apply_zbl=false`.
- `smooth_angle=true` uses two channels per phase and has different parameter shapes. Its name alone says nothing about radial or normalization joins.
- `phase_width` alone sets the angular half-width. A positive width with `cinf=false` uses the earlier quintic polynomial and cosine cutoff for compatibility. The cosine joined to zero is only C¹. A width of zero with `smooth_angle=false` recovers the conventional scalar angle.

## Why the joins are flat

The [shared implementation](../alphanet/models/phase.py) uses the smooth step $S(t)$. Define $A(t)=\exp(-1/t)$ for $t>0$ and $A(t)=0$ otherwise. Then $S(t)=A(t)/(A(t)+A(1-t))$. At zero all derivatives of $A$ vanish because the exponential decays faster than any power of $t$. Thus $S$ goes from zero to one with all derivatives flat at both ends. Inactive branches receive regular arguments so that automatic differentiation never needs a division by zero.

### Scalar angle

Let the phase input be $x+iy$. For $x\ge 0$ the outer solution is the usual $\operatorname{atan2}(y,x)$. For $x<0$, set $a=\operatorname{atan2}(y,-x)$, $u=a/\delta$ and $v=|u|$. Use $\pi h(u)-a$ in place of the wrapped angle. The release uses $\delta=0.5$ radians.

For $v\le 1/2$ the central polynomial is

$$h_0(u)=\frac{15}{8}u-\frac{5}{4}u^3+\frac38 u^5.$$

For $1/2<v<1$ define

$$
m(v)=10^{-4}\,\frac{\exp(2-1/(v-1/2))}{(1-v)^2},
\qquad h(u)=\operatorname{sign}(u)\big[1-P(v)e^{-m(v)}\big],
$$

where $P(v)=1-h_0(v)=(1-v)^3(1+9v/8+3v^2/8)$. The factored form avoids subtracting two nearly equal values. The modification is flat at $v=1/2$ and the residual is flat at $v=1$. For $v\ge1$, $h(u)=\operatorname{sign}(u)$, giving the ordinary angle. This restores the usual smooth angle across $x=0$ away from the origin. The sign function is only used outside the central polynomial.

At the origin, multiply the entire angle by $S((x^2+y^2-2.5\times10^{-13})/(7.5\times10^{-13}))$. The result vanishes on a disk of radius $5\times 10^{-7}$ and equals the outer solution from radius $10^{-6}$ onward. The inner disk is evaluated without calling `atan2(0,0)`. In particular, a scalar phase that used to wrap through $2\pi$ now passes continuously through zero. The slope inside the wedge can be large.

### Cutoff

For $0<r<R$, put $b=\sin^2(\pi(R-r)/(2R))$ and $c=(0.001\pi)^2$. The radial weight is

$$W(r)=F(b)=b\exp[-c(1/b-1)].$$

Set $W=0$ at and beyond $R$. All derivatives vanish there. Inside the cutoff, $0\le b-F(b)\le c$ and

$$F'(b)=\exp[-c(1/b-1)]\,(1+c/b),\qquad F''(b)=\exp[-c(1/b-1)]c^2/b^3.$$

Consequently $0\le F'(b)\le 1+c$. The bound applies only to the envelope. In code the ratio is evaluated by dividing by the sine before squaring. This avoids an overflowing reciprocal derivative in FP32 very close to $R$.

Neighbor embeddings, the vector encoder, the frame mean and **both** scalar and vector messages use this weight. This matters because biased linear layers can create a nonzero value from a zero input. Removing an edge leaves every aggregate and all its derivatives unchanged at the boundary. Iterating over the finite message layers preserves this property.

### Normalization

A hard floor in a denominator would create another join. For a nonnegative quantity $s<\epsilon$, use $s+(\epsilon/3)\exp(-3z/(1-z))$ with $z=s/\epsilon$. This function stays positive and meets the identity with all derivatives at $s=\epsilon$. The model uses it for the sum of frame weights with $\epsilon=10^{-9}$ and for the squared complex amplitude before the square root with $\epsilon=10^{-18}$. Layer normalization has positive variance regularization. The remaining operations are smooth on the specified domain.

### Optional shell energy

The second angular moment penalizes anisotropy through an additive energy $\lambda\Vert Q_i\Vert_F^2/2$ per atom. For relative positions $d$ and $r=|d|$, use $w=(1-r^2/R^2)^3 S((R-r)/(0.01R))$ and

$$
Q_i=\frac{\sum_j w_{ij}(d_{ij}d_{ij}^\top-r_{ij}^2 I/3)}
{R(0.05+\sum_j w_{ij})}.
$$

The denominator is positive, the radial weights are flat at the cutoff and a rotation conjugates the tensor. An isotropic shell gives zero energy. A shear can still produce a restoring force. The [implementation](../alphanet/models/moment.py) differentiates all weights and the denominator. A nonzero coefficient in eV/Å² changes the material response and must be calibrated and validated separately.

A symmetric 3 × 3 matrix with zero trace has five independent entries. The implementation stores the six distinct matrix entries and accumulates one scalar weight per atom. The work scales linearly with the directed edge count and atom count. The tensor is computed once and does not become a feature in each message layer. See the [timing protocol](benchmarks.md#cost-of-the-optional-shell-energy) for the paired measurement procedure.

To test the term, export a **separate** candidate. The value below illustrates the file format. Select and validate a coefficient for the application before using it in a trajectory.

```bash
alpha-freeze -m weights/alphanet-omat24.safetensors \
  -o shell-test.safetensors --moment-strength 0.02 --moment-l3 0 --moment-l4 0
python scripts/check_elastic.py --model shell-test.safetensors \
  --input relaxed.cif --output shell-elastic.json
```

Omitting the option preserves the embedded setting. An explicit `--moment-strength 0` disables the term in a fresh export. A positive coefficient can change equilibrium geometries and frequencies. Recheck the original cell at fixed geometry and repeat the relaxation with the candidate before comparing phonons.

### Third and fourth moments

Angular order describes how a neighborhood changes when a bond rotates. It is independent of the number of derivatives of the energy. All active orders here use the same flat radial weight and the same denominator. With $\mathrm{STF}$ denoting the symmetric trace-free part, define

$$
M_i^{(\ell)}=
\frac{\sum_j w_{ij}\,\mathrm{STF}(d_{ij}^{\otimes\ell})}
{R^{\ell-1}(0.05+\sum_j w_{ij})},\qquad
E_{\rm shell}=\frac12\sum_i\sum_{\ell=2}^4\lambda_\ell\|M_i^{(\ell)}\|_F^2.
$$

An order-$\ell$ tensor transforms with the bonds. Its squared norm is invariant under rotations, reflections and permutations of the neighbors. Each $M_i^{(\ell)}$ has units of length. For fixed composition and finite coefficients these terms have bounded energies. Their curvatures can have either sign.

| Order | Configuration | Export flag | Local information |
| --- | --- | --- | --- |
| 2 | `moment_strength` | `--moment-strength` | Anisotropy of the second moment, including sensitivity to shear in a single octahedral shell |
| 3 | `moment_l3` | `--moment-l3` | Broken inversion symmetry, including a distinction between a triangular prism and an octahedron with identical second moments |
| 4 | `moment_l4` | `--moment-l4` | Higher angular structure even with inversion symmetry, for example a cuboctahedron versus an icosahedron at the same radius |

The implementation uses seven real solid harmonics at order 3 and nine at order 4. With orders 2, 3 and 4 enabled together, **one neighbor sum** collects 23 values per site including the weight. The code forms no pair list of neighbors of a common center. It uses Cartesian polynomials and introduces no angular cut or polar singularity. The channels are independent of chemical identity except through the geometry. They provide a small additive energy with fixed coefficients outside the learned message layers.

For an independent check, contract two Cartesian tensors with the [addition theorem](https://dlmf.nist.gov/14.30.E9). The contraction of the two unnormalized STF powers is $\ell! (rs)^\ell P_\ell(\cos\theta)/(2\ell-1)!!$, where $r$ and $s$ are bond lengths. The [tests](../tests/test_moment.py) compare this double sum with the linear-time implementation through three derivatives. For a broader use of local tensors in potentials see [Shapeev, Moment Tensor Potentials](https://arxiv.org/abs/1512.06054).

**The training examples set all three coefficients to 0.02 eV/Å².** Older checkpoints with missing fields resolve them to zero. The order-2 coefficient is nonnegative. Orders 3 and 4 accept signed coefficients. These are fixed energy coefficients. A positive fourth-order coefficient can lower a shear stiffness because a perfect octahedron has a nonzero fourth moment. A nonzero third-order coefficient has no homogeneous elastic effect when opposite neighbors remain exactly paired. Finite-wave-vector displacements can break those pairs.

These commands isolate a single moment in each new file. They leave the input unchanged. The coefficients below only demonstrate the file format.

```bash
alpha-freeze -m weights/alphanet-omat24.safetensors \
  -o third.safetensors --moment-strength 0 --moment-l3 0.02 --moment-l4 0
alpha-freeze -m weights/alphanet-omat24.safetensors \
  -o fourth.safetensors --moment-strength 0 --moment-l3 0 --moment-l4 0.02
```

## Reproduce the checks

```bash
python -m pytest -q tests/test_cinf.py tests/test_phase.py tests/test_moment.py tests/test_bloch.py tests/test_higher_derivatives.py
python scripts/check_phase_training.py --output conversion.json
python scripts/check_cutoff.py --output cutoff.json
python scripts/check_phase_crossing.py --output crossings.json
python scripts/check_continuity.py --refine 22 --output continuity.json
python scripts/check_phase_dynamics.py --case si --output silicon.json
python scripts/check_phase_dynamics.py --case co-pt --output co-pt.json
python scripts/plot_phase_dynamics.py silicon.json co-pt.json --output dynamics.png
```

Run `python scripts/check_phase_dynamics.py --case nacl --output nacl.json` for MPtrj+sAlex or use `--case benzene --output benzene.json` for OMC25. The plotting script above uses the Si and CO/Pt pair.

The conversion and crossing checks require [local four-layer inputs](MODEL_CARDS.md). Use AQCat25 data only under the applicable terms. The 100 fs examples start from 300 K velocities with seed 277 and use velocity Verlet without a thermostat. See [the validation protocol](benchmarks.md) and [harmonic response](phonons.md) for assumptions and limitations.
