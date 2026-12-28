"""LAMMPS ML-IAP/Kokkos periodic single- or multi-rank force and NVE check.

Requires the Python module from the matching GPU LAMMPS build, mpich/mpi4py,
CuPy and one visible GPU per rank. Use the same GPU list for all local ranks.
"""

import argparse
import json
import os
import pathlib
import time

import lammps
import lammps.mliap as api
import numpy as np
import torch
from ase.build import bulk
from bench_mliap_edges import outputs, wrapper
from benchmark_ops import check_report, checkpoint_digest, make_model
from matscipy.neighbours import neighbour_list
from mpi4py import MPI

from alphanet.infer.lammps_mliap_alphanet import LAMMPS_MLIAP_ALPHANET


class Instrumented(LAMMPS_MLIAP_ALPHANET):
    def compute_forces(self, data):
        self.dimensions = [data.nlocal, data.ntotal, data.npairs]
        if hasattr(self, "edge_counts"):
            self.edge_counts.append(int(data.npairs))
        return super().compute_forces(data)


def reference(atoms, mode, *, phase_width=None, device="cuda"):
    # Construct an independent graph in double precision before rounding
    # image displacements. LAMMPS positions are also stored as doubles.
    i, j, dr = neighbour_list("ijD", atoms, 5.0)
    data = dict(
        positions=torch.tensor(atoms.positions, device=device, dtype=torch.float32),
        node_attrs=torch.tensor(atoms.numbers, device=device, dtype=torch.long),
        edge_index=torch.tensor(np.stack((j, i)), device=device, dtype=torch.long),
        vectors=torch.tensor(dr, device=device, dtype=torch.float32),
        natoms=(len(atoms), len(atoms)),
    )
    # make_model sets a global default dtype for the chosen precision.
    # Avoid changing a caller's subsequent double-precision MD steps.
    dtype = torch.get_default_dtype()
    try:
        w = wrapper(mode, phase_width=phase_width, device=device)
        return outputs(data, atoms.get_volume(), w(data)), len(i)
    finally:
        torch.set_default_dtype(dtype)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--phase-width", type=float, help="Scalar phase half-width in radians")
    p.add_argument(
        "--lattice",
        type=float,
        default=5.435,
        help="Use 5.0 to deliberately move a Si shell across the cutoff",
    )
    p.add_argument("--mode", default="fp3+graph")
    p.add_argument("--io", default="local", choices=["local", "device", "host"])
    p.add_argument("--tile", type=int, default=0)
    p.add_argument(
        "--reference",
        default="native",
        choices=["native", "folded:32768"],
        help="Use the previous tiled model when native reference exceeds memory",
    )
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--output", type=pathlib.Path, required=True)
    p.add_argument("--screen", action="store_true")
    p.add_argument("--share-gpu", action="store_true", help="MPI correctness only, ranks share one GPU")
    a = p.parse_args()
    check_report(p, a.output)
    comm = MPI.COMM_WORLD
    rank, size = comm.rank, comm.size
    if size > 1 and a.io == "local":
        raise ValueError("local remapping is single-rank only")
    ngpu = 1 if a.share_gpu else size
    if size > 1:
        if os.environ.get("ALPHANET_HOST_STAGE") != "1":
            raise RuntimeError("Install the matching LAMMPS host-staging patch before MPI tests")
        os.environ["PMI_LOCAL_RANK"] = str(rank)
    if ngpu > torch.cuda.device_count():
        raise RuntimeError("Need one GPU per MPI rank on the same node")
    torch.cuda.set_device(rank % ngpu)
    import cupy

    cupy.cuda.Device(rank % ngpu).use()
    os.environ["ALPHANET_MLIAP_MODE"] = a.mode
    os.environ["ALPHANET_MLIAP_IO"] = a.io
    os.environ["ALPHANET_MLIAP_TILE"] = str(a.tile)
    atoms = bulk("Si", "diamond", a.lattice, cubic=True).repeat(a.repeat)
    atoms.rattle(0.02, seed=4)
    atoms.wrap()
    n = len(atoms)
    args = [
        "-log",
        "none",
        "-k",
        "on",
        "g",
        str(ngpu),
        "-sf",
        "kk",
        "-pk",
        "kokkos",
        "neigh",
        "half",
        "newton",
        "on",
        "gpu/aware",
        "off",
    ]
    if not a.screen:
        args += ["-screen", "none"]
    lmp = lammps.lammps(cmdargs=args, comm=comm)
    api.activate_mliappy_kokkos(lmp)
    m, cfg = make_model(phase_width=a.phase_width)
    model = Instrumented(m)
    api.load_unified_kokkos(model)
    box = atoms.cell.lengths()[0]
    lmp.commands_string(f"""
units metal
atom_style atomic
boundary p p p
atom_modify map array sort 0 0.0
newton on
region cell block 0 {box} 0 {box} 0 {box} units box
create_box 1 cell
mass 1 28.0855
""")
    lmp.create_atoms(n, list(range(1, n + 1)), [1] * n, atoms.positions.flatten().tolist())
    torch.cuda.reset_peak_memory_stats()
    lmp.commands_string("""
pair_style mliap/kk unified EXISTS 0
pair_coeff * * Si
neighbor 0.5 bin
neigh_modify delay 0 every 1 check no
timestep 0.0005
fix int all nve
compute pa all pe/atom
compute sumsite all reduce sum c_pa
thermo_style custom step pe ke etotal pxx pyy pzz pxy pxz pyz c_sumsite
thermo 1
run 0
""")
    if int(lmp.get_natoms()) != n:
        raise RuntimeError("Inconsistent LAMMPS atom count")
    # gather_atoms sorts by atom ID. LAMMPS pressure is positive in compression.
    f = np.ctypeslib.as_array(lmp.gather_atoms("f", 1, 3)).copy().reshape(n, 3)
    pressure = np.array([lmp.get_thermo(k) for k in ("pxx", "pyy", "pzz", "pxy", "pxz", "pyz")])
    e = float(lmp.get_thermo("pe"))
    site_sum = float(lmp.extract_compute("sumsite", 0, 0))
    init_peak = torch.cuda.max_memory_allocated() / 2**20
    ref, edge_count = reference(atoms, a.reference, phase_width=cfg.phase_width)
    strain = ref["strain_deriv_per_vol"].numpy()
    expected_p = -strain[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]] * 1.6021765e6
    errors = dict(
        dE_atom=abs(e / n - ref["e_per_atom"].item()),
        dF_max=float(abs(f - ref["force"].numpy()).max()),
        dP_bar=float(abs(pressure - expected_p).max()),
        dSiteSum_atom=abs(e - site_sum) / n,
    )
    dims = comm.allgather(model.dimensions)
    if sum(row[2] for row in dims) != edge_count:
        raise RuntimeError("LAMMPS and reference edge counts differ")
    if rank == 0:
        print("initial", dims, e, errors, "P", pressure, "ref", expected_p, flush=True)
    if (
        not all(np.isfinite(list(errors.values())))
        or errors["dF_max"] > 1e-4
        or errors["dE_atom"] > 1.0e-5
        or errors["dP_bar"] > 0.5
        or errors["dSiteSum_atom"] > 1.0e-5
    ):
        raise RuntimeError(f"Initial comparison failed: {errors}")
    del ref
    torch.cuda.empty_cache()
    lmp.commands_string("velocity all create 100.0 472613 mom yes rot no dist gaussian\nrun 2")
    torch.cuda.reset_peak_memory_stats()
    times = []
    energies = [lmp.get_thermo("etotal") / n]
    steps0 = model.step
    model.edge_counts = []
    hits0 = getattr(model.model, "_graph_hits", 0)
    rebuilt = []
    builds0 = int(lmp.get_thermo("nbuild"))
    for _ in range(a.blocks):
        torch.cuda.synchronize()
        comm.Barrier()
        t = time.perf_counter()
        lmp.command(f"run {a.steps} pre no post no")
        torch.cuda.synchronize()
        wall = (time.perf_counter() - t) * 1000 / a.steps
        times.append(comm.allreduce(wall, op=MPI.MAX))
        energies.append(lmp.get_thermo("etotal") / n)
        builds = int(lmp.get_thermo("nbuild"))
        rebuilt.append(builds - builds0)
        builds0 = builds
    if model.step - steps0 != a.steps * a.blocks or not np.all(np.isfinite(energies)):
        raise RuntimeError("Missing force calls or invalid energies")
    mem = comm.allgather(
        [init_peak, torch.cuda.max_memory_allocated() / 2**20, torch.cuda.max_memory_reserved() / 2**20]
    )
    final_force = np.ctypeslib.as_array(lmp.gather_atoms("f", 1, 3)).copy().reshape(n, 3)
    atoms.positions = np.ctypeslib.as_array(lmp.gather_atoms("x", 1, 3)).copy().reshape(n, 3)
    final_e = float(lmp.get_thermo("pe"))
    final_site = float(lmp.extract_compute("sumsite", 0, 0))
    last, _ = reference(atoms, a.reference, phase_width=cfg.phase_width)
    last_error = dict(
        dE_atom=abs(final_e / n - last["e_per_atom"].item()),
        dSiteSum_atom=abs(final_e - final_site) / n,
        dF_max=float(abs(final_force - last["force"].numpy()).max()),
    )
    if (
        not all(np.isfinite(list(last_error.values())))
        or last_error["dF_max"] > 1e-4
        or max(last_error["dE_atom"], last_error["dSiteSum_atom"]) > 1e-5
    ):
        raise RuntimeError(f"Final comparison failed: {last_error}")
    metrics = dict(
        mode=a.mode,
        checkpoint_sha256=checkpoint_digest(),
        phase_width=cfg.phase_width,
        io=a.io,
        tile=a.tile,
        atoms=n,
        ranks=size,
        dimensions=dims,
        reference=a.reference,
        lattice=a.lattice,
        edge_counts=model.edge_counts,
        graph_hits=getattr(model.model, "_graph_hits", 0) - hits0,
        buffer_size=getattr(model.model, "_buffer_size", None),
        gpus=ngpu,
        init_allocated_MiB=init_peak,
        timed_allocated_MiB=mem[rank][1],
        timed_reserved_MiB=mem[rank][2],
        memory_by_rank_MiB=mem,
        final=last_error,
        steps_per_block=a.steps,
        ms_per_step=times,
        median_ms=float(np.median(times)),
        initial=errors,
        initial_e=e,
        etotal_per_atom=energies,
        neighbor_builds=rebuilt,
        lammps=lmp.version(),
        torch=torch.__version__,
        force_calls=model.step - steps0,
    )
    if rank == 0:
        a.output.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
        print("PASS", metrics, flush=True)
    lmp.close()
    lmp.lib.lammps_kokkos_finalize()


if __name__ == "__main__":
    main()
