"""One-rank LAMMPS NVE on rattled Si using a local OMat24 checkpoint.

Choose a preset for fix external. Use --repeat 3 for a small native comparison
and --repeat 108 for 10,077,696 atoms. The separate ML-IAP route may require
the linear-memory lmp_firstneigh patch for large systems.
"""

import argparse
import importlib
import json
import pathlib
import resource
import time

import lammps
import numpy as np
import torch
from ase import Atoms
from ase.build import bulk
from bench_mliap_edges import wrapper
from benchmark_ops import check_report, checkpoint_digest, checkpoint_path
from mpi4py import MPI

from alphanet.infer._accelerated.lammps_host import HostPotential


class TimedPotential(HostPotential):
    calls = 0

    def compute_forces(self, data):
        start = time.perf_counter()
        self.shape_last = [int(data.nlocal), int(data.ntotal), int(data.npairs)]
        result = super().compute_forces(data)
        self.calls += 1
        self.callback_s = time.perf_counter() - start
        return result


def initialize(lmp, repeat, lattice, binwidth, external=None):
    n = 8 * repeat**3
    box = repeat * lattice
    lmp.commands_string(f"""
units metal
atom_style atomic
boundary p p p
atom_modify map array sort 100 {binwidth}
newton on
lattice diamond {lattice}
region cell block 0 {box} 0 {box} 0 {box} units box
create_box 1 cell
create_atoms 1 box
mass 1 28.0855
""")
    if lmp.get_natoms() != n:
        raise RuntimeError("Unexpected number of Si atoms")
    # Match ASE bulk(...).repeat(repeat).rattle(0.02, seed=4) exactly,
    # without 10M Python objects or a second complete coordinate array.
    basis = bulk("Si", "diamond", lattice, cubic=True).positions
    rng = np.random.RandomState(4)
    x = lmp.numpy.extract_atom("x")[:n]
    tags = lmp.numpy.extract_atom("id")[:n]
    for start in range(0, n, 65536):
        out = x[start : start + 65536]
        idx = np.arange(start, start + len(out))
        if not np.array_equal(tags[start : start + len(out)], idx + 1):
            raise RuntimeError("Initial tag order is not sequential")
        cell = idx // 8
        out[:, 0] = cell // (repeat * repeat)
        out[:, 1] = cell // repeat % repeat
        out[:, 2] = cell % repeat
        out *= lattice
        out += basis[idx % 8]
        out += rng.normal(0.0, 0.02, out.shape)
        np.remainder(out, box, out=out)
    # ML-IAP requests REQ_FULL (no ghost centers) and needs both directions.
    # Smaller skin keeps the 5.435-A shell out of the CPU Verlet list.
    if external is not None:
        external.install()
    else:
        lmp.commands_string("""
pair_style mliap unified EXISTS 0
pair_coeff * * Si
neighbor 0.2 bin
neigh_modify delay 0 every 1 check yes one 128 page 131072
""")
    lmp.commands_string("""
timestep 0.0005
fix int all nve
compute pa all pe/atom
compute sumsite all reduce sum c_pa
compute vir all pressure NULL virial
thermo_style custom step pe ke etotal pxx pyy pzz pxy pxz pyz c_sumsite c_vir[*]
thermo 1
""")


def snapshot(lmp, model, n, box, step, extra=0, *, phase_width, cinf, reference_device):
    local, total, pairs = model.shape_last
    if (
        lmp.get_natoms() != n
        or local != n
        or total < n
        or not 0 < pairs <= 128 * n
        or pairs % 2
        or model.calls != step + 1
        or int(lmp.get_thermo("step")) != step
    ):
        raise RuntimeError(f"Invalid callback count or graph at step {step}: {model.shape_last}")
    # Current local order after LAMMPS spatial sorting, no gather or ID remap.
    x = lmp.numpy.extract_atom("x")[:n]
    force = lmp.numpy.extract_atom("f")[:n]
    site = lmp.numpy.extract_compute("pa", 1, 1)[:n]  # per-atom vector
    pressure = lmp.numpy.extract_compute("vir", 0, 1).copy()
    energy = float(lmp.get_thermo("pe"))
    site_sum = float(lmp.extract_compute("sumsite", 0, 0))
    net = force.sum(axis=0, dtype=np.float64)
    rms = float(np.sqrt(np.einsum("ij,ij->", force, force) / (3 * n)))
    row = dict(
        step=step,
        force_calls=model.calls,
        callback_s=model.callback_s,
        dimensions=model.shape_last,
        pairs=pairs,
        edges_per_atom=pairs / n,
        potential_eV=energy,
        potential_eV_atom=energy / n,
        total_eV_atom=float(lmp.get_thermo("etotal")) / n,
        kinetic_eV_atom=float(lmp.get_thermo("ke")) / n,
        dSiteSum_atom=abs(energy - site_sum) / n,
        virial_pressure_bar=pressure.tolist(),
        net_force_eV_A=net.tolist(),
        force_rms_eV_A=rms,
        force_max_component_eV_A=float(max(force.max(), -force.min())),
        nbuild=int(lmp.get_thermo("nbuild")),
    )
    ids = lmp.numpy.extract_atom("id")[:n]
    mid = int(round((n // 8) ** (1 / 3)))
    center = mid // 2
    row["samples"] = []
    checks = [1, n, 8 * ((center * mid + center) * mid + center) + 4, n * 37 // 101 + 1]
    if extra and not step:
        checks.extend(np.random.RandomState(28713).randint(1, n + 1, size=extra).tolist())
    for tag in dict.fromkeys(checks):
        loc = np.flatnonzero(ids == tag)
        if len(loc) != 1:
            raise RuntimeError("Expected unique atom ID")
        ix = int(loc[0])
        row["samples"].append(
            dict(id=tag, x_A=x[ix].tolist(), site_eV=float(site[ix]), f_eV_A=force[ix].tolist())
        )
    if (
        force.shape != (n, 3)
        or site.shape != (n,)
        or not np.isfinite(rms)
        or rms <= 0
        or abs(net).max() / n > 1.0e-5
        or row["dSiteSum_atom"] > 1.0e-5
        or not np.isfinite(x.min() + x.max() + site.min() + site.max())
        or (step and row["kinetic_eV_atom"] <= 0)
    ):
        raise RuntimeError(f"Invalid physical observables: {row}")
    if n < 5000:
        from check_kokkos import reference

        atoms = Atoms(numbers=np.full(n, 14), positions=x, cell=[box] * 3, pbc=True)
        # Match the actual potential, including opt-in phase continuation.
        # The independent reference is outside the timed region. When the GPU
        # allocator is capped, keep its dense workspaces entirely on the CPU.
        ref, count = reference(atoms, "native", phase_width=phase_width, device=reference_device)
        row["native_device"] = reference_device
        row["native_phase_width"] = phase_width
        row["native_cinf"] = cinf
        strain = ref["strain_deriv_per_vol"].numpy()
        p = -strain[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]] * 1.6021765e6
        err = dict(
            dE_atom=abs(energy / n - ref["e_per_atom"].item()),
            dF_max=float(abs(force - ref["force"].numpy()).max()),
            dP_bar=float(abs(pressure - p).max()),
            dSite_max=float(abs(site - ref["site_energy"].numpy().reshape(n)).max()),
        )
        if (
            count != pairs
            or err["dE_atom"] > 1.0e-5
            or err["dF_max"] > 1.0e-4
            or err["dP_bar"] > 0.5
            or err["dSite_max"] > 1.0e-4
        ):
            raise RuntimeError(f"Native check failed at {step}: {count} vs {pairs}, {err}")
        row["native"] = err
        del ref
        torch.cuda.empty_cache()
    return row


def apply_preset(a, parser):
    from alphanet.infer.domains import MODES, refinement_options

    if a.mode is not None or a.engine is not None or a.options or a.block is not None:
        parser.error("Use either --preset or the low-level --mode/--engine/--options/--block flags")
    a.engine = "_accelerated.domains:DeviceEngine"
    a.external = a.velocity_first = True
    if a.preset in ("native", "native64"):
        # An independent control on a diamond cell whose 28-neighbor
        # stencil remains complete under the chosen displacements.
        if a.repeat < 3:
            parser.error("The crystal check needs --repeat >= 3")
        upper = 9 if a.preset == "native64" else 12
        side = max(i for i in range(1, upper + 1) if a.repeat % i == 0)
        a.engine = "_accelerated.crystal_reference:CrystalCheck"
        a.block = 8 * side**3
        a.options = {"side": side, "remat": 4, "tile": 32768}
        a.mode = a.preset
        return
    a.mode = MODES["fast" if a.preset == "low-memory" else a.preset]
    a.block = {"fp32": 13824, "balanced": 23328, "fast": 62986, "refined": 62986, "low-memory": 864}[
        a.preset
    ]
    a.options = {"shift": [0.13, 0.31, 0.57]}
    if a.preset != "fp32":
        a.options.update(lattice="bcc")
    if a.preset == "refined":
        a.options.update(refine=refinement_options())
    if a.preset in ("fast", "refined") and a.repeat == 108:
        a.options.update(grid=[5, 4, 4])
    if a.preset in ("fast", "refined") and a.repeat == 234:
        a.block = 70304
        a.options.update(grid=[9, 9, 9], shift=[0.679375] * 3, window=3)
    if a.preset == "low-memory":
        a.options.update(window=3, replay=True, shift=[0.679375] * 3)
        if a.repeat == 108:
            a.options.update(grid=[18, 18, 18])
        if a.torch_cap_gib is None:
            a.torch_cap_gib = 2.75


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--lattice", type=float, default=5.435)
    p.add_argument("--block", type=int)
    p.add_argument(
        "--phase-width",
        type=float,
        help="Scalar phase half-width in radians. Use identical settings for controls.",
    )
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--binwidth", type=float, default=5.0)
    p.add_argument("--engine")
    p.add_argument(
        "--preset",
        choices=["native", "native64", "fp32", "balanced", "fast", "refined", "low-memory"],
        help="Use fix external with a tested domain schedule and velocities before step 0",
    )
    p.add_argument("--options", type=json.loads, default={})
    p.add_argument("--external", action="store_true")
    p.add_argument("--steps", type=int, default=1)
    p.add_argument(
        "--velocity-first",
        action="store_true",
        help="Assign 100 K velocities by ID before run 0 for a valid NVE baseline",
    )
    p.add_argument(
        "--extra-samples",
        type=int,
        default=0,
        help="Additional seeded IDs for the independent initial-frame check",
    )
    p.add_argument("--save-reference", type=pathlib.Path)
    p.add_argument("--compare-reference", type=pathlib.Path)
    p.add_argument(
        "--save-first",
        type=pathlib.Path,
        help="Optional step 1 frame for the paired Verlet test, outside MD timing",
    )
    p.add_argument(
        "--save-last",
        type=pathlib.Path,
        help="Export the last complete step in creation ID order outside MD timing",
    )
    p.add_argument("--mode")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--screen", action="store_true")
    p.add_argument(
        "--monitor-ms",
        type=int,
        default=0,
        help="Optional NVML v2 memory sampling. Use one full GPU UUID and a fresh output.",
    )
    p.add_argument("--output", type=pathlib.Path, required=True)
    p.add_argument(
        "--torch-cap-gib",
        type=float,
        help="Optional PyTorch caching allocator limit. Excludes other CUDA allocations.",
    )
    a = p.parse_args()
    check_report(p, a.output, a.save_reference, a.save_first, a.save_last, a.compare_reference)
    if a.preset:
        apply_preset(a, p)
    else:
        a.mode = a.mode or "fp3+gate+rank+jac+lut+tune+seg+pack+joint"
        a.engine = a.engine or "_accelerated.layer_tiles:LayerEngine"
        a.block = 8192 if a.block is None else a.block
    n = 8 * a.repeat**3
    if a.save_last is not None and (
        not a.steps or a.save_last.exists() or a.save_last == a.save_reference
    ):
        p.error("Use at least one integration step and a fresh output path for --save-last")
    if a.save_first is not None and (
        not a.steps
        or a.save_first.exists()
        or a.save_first.resolve()
        in [
            v.resolve()
            for v in (a.save_last, a.save_reference, a.output, a.compare_reference)
            if v is not None
        ]
    ):
        p.error("Choose a fresh, distinct --save-first archive and integrate at least once")
    if a.extra_samples < 0 or a.extra_samples > 1024:
        p.error("Use between 0 and 1024 extra samples")
    # ML-IAP stores a single int32 neighbor list. With fix external and
    # spatial windows, LAMMPS receives only atom-indexed arrays. Each
    # window checks its true edge count in int64 before creating int32 CSR.
    # Keep a separate conservative host bound for vector lengths and tags.
    windowed = (
        a.external
        and a.engine == "_accelerated.domains:DeviceEngine"
        and isinstance(a.options, dict)
        and a.options.get("window") is not None
    )
    factor = 16 if windowed else 128
    if (
        a.repeat < 1
        or a.steps < 0
        or a.block < 1
        or not np.isfinite(a.lattice)
        or a.lattice <= 0
        or factor * n > 2**31 - 1
    ):
        p.error("Require positive repeat/block/lattice, steps >= 0 and safe per-array indices")
    if MPI.COMM_WORLD.size != 1 or not torch.cuda.is_available():
        p.error("Use one MPI rank with a CUDA device")
    torch.cuda.set_device(0)
    cap = None
    if a.torch_cap_gib is not None:
        import memory_cap

        cap = memory_cap.configure(a.torch_cap_gib)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    start = time.perf_counter()
    args = ["-log", "none"] + ([] if a.screen else ["-screen", "none"])
    lmp = lammps.lammps(cmdargs=args, comm=MPI.COMM_WORLD)
    trace = None
    try:
        if not a.external:
            import lammps.mliap as api

            api.activate_mliappy(lmp)
        mod, cls = a.engine.split(":")
        eng = getattr(importlib.import_module("alphanet.infer." + mod), cls)
        engine = eng(block=a.block, verbose=a.verbose, **a.options)
        wrapped = wrapper(a.mode, phase_width=a.phase_width)
        if a.external:
            from alphanet.infer._accelerated.lammps_external import ExternalPotential

            model = ExternalPotential(lmp, wrapped, engine)
        else:
            model = TimedPotential(wrapped, lmp, engine)
            api.load_unified(model)
        torch.set_num_threads(a.threads)
        initialize(lmp, a.repeat, a.lattice, a.binwidth, model if a.external else None)
        torch.cuda.synchronize()
        rows = []
        metrics = dict(
            atoms=n,
            checkpoint=checkpoint_path().name,
            checkpoint_sha256=checkpoint_digest(),
            cinf=wrapped.cinf,
            phase_width=wrapped.phase_width,
            repeat=a.repeat,
            lattice=a.lattice,
            seed=4,
            rattle_A=0.02,
            block=a.block,
            mode=a.mode,
            preset=a.preset,
            ranks=1,
            gpus=1,
            gpu=torch.cuda.get_device_name(),
            lammps=lmp.version(),
            threads=a.threads,
            sort_bin=a.binwidth,
            engine=a.engine,
            options=a.options,
            external=a.external,
            torch=torch.__version__,
            setup_s=time.perf_counter() - start,
            velocity_first=a.velocity_first,
            extra_samples=a.extra_samples,
            velocity_seed=472613,
            target_K=100.0,
            dt_fs=0.5,
            requested_steps=a.steps,
            rows=rows,
        )
        if cap is not None:
            memory_cap.check(cap)
            metrics["torch_cap"] = cap
        a.output.parent.mkdir(exist_ok=True, parents=True)
        if a.monitor_ms:
            from gpu_monitor import Trace

            trace = Trace(a.output.with_suffix(".nvml.csv"), a.monitor_ms)
        print("READY", json.dumps(metrics), flush=True)
        for step in range(a.steps + 1):
            if step == 0 and a.velocity_first:
                lmp.command("velocity all create 100.0 472613 loop all mom yes rot no dist gaussian")
            elif step == 1 and not a.velocity_first:
                lmp.command("velocity all create 100.0 472613 loop local mom yes rot no dist gaussian")
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            if trace is not None:
                trace.begin()
            begin = time.perf_counter()
            lmp.command("run 1 pre no post no" if step else "run 0 post no")
            if a.external:
                model.check()
            torch.cuda.synchronize()
            wall = time.perf_counter() - begin
            if cap is not None:
                memory_cap.check(cap)
            measured = dict(
                wall_s=wall,
                atoms_per_s=n / wall,
                allocated_MiB=torch.cuda.max_memory_allocated() / 2**20,
                reserved_MiB=torch.cuda.max_memory_reserved() / 2**20,
                host_peak_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
            )
            if trace is not None:
                measured["memory_trace"] = trace.end(step)
            row = snapshot(
                lmp,
                model,
                n,
                a.lattice * a.repeat,
                step,
                a.extra_samples,
                cinf=wrapped.cinf,
                phase_width=wrapped.phase_width,
                reference_device="cpu" if cap is not None else "cuda",
            )
            if a.velocity_first:
                if not step and not np.isclose(lmp.get_thermo("temp"), 100.0, rtol=1.0e-5):
                    raise RuntimeError("Incorrect initial temperature")
                row["drift_meV_atom"] = 1.0e3 * (
                    row["total_eV_atom"] - (rows[0] if step else row)["total_eV_atom"]
                )
            if not step and (a.save_reference or a.compare_reference):
                from frame_io import audit

                if a.compare_reference:
                    row["audit"] = audit(lmp, metrics, row, None, a.compare_reference)
                if a.save_reference:
                    row["saved" if a.compare_reference else "audit"] = audit(
                        lmp, metrics, row, a.save_reference, None
                    )
            if step == 1 and a.save_first is not None:
                from frame_io import audit

                row["saved_first"] = audit(lmp, metrics, row, a.save_first, None)
            if step == a.steps and a.save_last is not None:
                from frame_io import audit

                row["saved_last"] = audit(lmp, metrics, row, a.save_last, None)
            if step and row["force_rms_eV_A"] == rows[-1]["force_rms_eV_A"]:
                raise RuntimeError("Unchanged forces after NVE integration")
            row.update(measured)
            row.update(stages=engine.profile, halo_ratio=engine.halo_ratio)
            rows.append(row)
            tmp = a.output.with_suffix(a.output.suffix + ".tmp")
            tmp.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
            tmp.replace(a.output)
            print(json.dumps(row, allow_nan=False), flush=True)
        print("PASS", a.output, flush=True)
    finally:
        lmp.close()
        if trace is not None:
            trace.close()


if __name__ == "__main__":
    main()
