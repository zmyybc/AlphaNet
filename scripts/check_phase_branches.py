"""Check the same narrow displacement intervals on different evaluators.

Generate input with check_continuity.py --refine 22 --output scan.json.
For the supplied local model the default compares rebuilt and cached
neighbor lists. Optionally change the second calculation's phase width.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from benchmark_ops import checkpoint_path
from check_continuity import test_systems

from alphanet._files import same_input
from alphanet.infer.calc import AlphaNetCalculator
from alphanet.infer.domains import DomainPotential, DomainSettings


def check(path, scan, width, cpu):
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if scan.get("checkpoint_sha256") != digest:
        raise ValueError("The scan and test must use the same checkpoint")
    if not scan.get("brackets") or scan.get("smooth_angle"):
        raise ValueError("Use a refined scan of a scalar phase model")
    original = float(scan.get("phase_width", 0.0))
    if width is None:
        width = original or 0.5
    if not 0 < width <= math.pi / 2:
        raise ValueError("Use a positive phase width no greater than pi/2")
    base = test_systems()["water64"]
    reference = AlphaNetCalculator(
        path,
        device="cpu",
        precision="64",
        use_fused_ops=False,
        use_cuda_graph=False,
        phase_width=original,
        reuse_neighbors=False,
    )
    if reference.config.cinf != scan.get("cinf", False):
        raise ValueError("Scan and model disagree on the C∞ setting")
    continued = AlphaNetCalculator(
        path,
        device="cpu",
        precision="64",
        phase_width=width,
        use_fused_ops=False,
        use_cuda_graph=False,
        reuse_neighbors=True,
        skin=0.3,
    )
    modes = (
        {}
        if cpu
        else {
            name: DomainPotential(
                path, settings=DomainSettings(preset=name, block=len(base)), phase_width=original
            )
            for name in ("fast", "fp32" if original else "refined")
        }
    )
    results = []
    for item in scan["brackets"]:
        records = []
        for x in (item["left_A"], item["right_A"]):
            atoms = base.copy()
            atoms.positions[30, 0] += x
            atoms.calc = reference
            energy = float(atoms.get_potential_energy())
            force = atoms.get_forces()
            atoms.calc = continued
            frame = dict(
                displacement_A=x,
                native64_eV=energy,
                native64_Fx=float(force[30, 0]),
                continued_eV=float(atoms.get_potential_energy()),
                continued_Fx=float(atoms.get_forces()[30, 0]),
            )
            if width == original:
                np.testing.assert_allclose(energy, frame["continued_eV"], atol=1.0e-9, rtol=1.0e-12)
                np.testing.assert_allclose(force, atoms.get_forces(), atol=1.0e-8, rtol=1.0e-10)
            for key, run in modes.items():
                e, f, _ = run(atoms.numbers, atoms.positions, atoms.cell.lengths())
                stage = run.engine.profile[-1]
                frame[key] = dict(
                    energy_eV=float(e.sum(dtype=np.float64)),
                    dF_max_eV_A=float(np.abs(f - force).max()),
                    phase_queries=stage.get("phase_queries", 0),
                    phase_corrections=stage.get("phase_corrections", 0),
                )
            records.append(frame)
        left, right = records
        dx = right["displacement_A"] - left["displacement_A"]
        diff, residual = {}, {}
        for key in ("native64", "continued"):
            diff[key] = (right[key + "_eV"] - left[key + "_eV"]) * 1000
            work = 0.5 * dx * (right[key + "_Fx"] + left[key + "_Fx"]) * 1000
            residual[key] = abs(diff[key] + work)
        for key in modes:
            diff[key] = (right[key]["energy_eV"] - left[key]["energy_eV"]) * 1000
        print("ΔE (meV)", diff, flush=True)
        results.append(
            dict(
                interval=item["interval"],
                endpoints=records,
                delta_energy_meV=diff,
                residual_meV=residual,
            )
        )
    return dict(
        checkpoint_sha256=digest,
        cinf=reference.config.cinf,
        native_phase_width=original,
        phase_width=width,
        cached_neighbors=continued.neighbor_cache_stats,
        intervals=results,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu", action="store_true", help="Skip the additional CUDA branch checks")
    p.add_argument("--phase-width", type=float, help="Override the second half-width in radians")
    p.add_argument("--ckpt", type=Path, help="Use the file from the continuity scan")
    p.add_argument("--scan", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    path = args.ckpt or checkpoint_path()
    if same_input(args.output, path, args.scan):
        p.error("Use a new output path")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    results = check(path, json.loads(args.scan.read_text(encoding="utf-8")), args.phase_width, args.cpu)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
