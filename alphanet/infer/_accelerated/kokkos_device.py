"""Opt-in direct GPU ML-IAP bridge for LAMMPS stable_22Jul2025_update4.

Use 'device' for the standard feature exchanges. 'local' is restricted to
verified single-rank invocations. Never reuse this mode on a decomposed box.
"""

import torch

from alphanet.infer._checks import checked_total


def _view(arr):
    if not hasattr(arr, "__cuda_array_interface__"):
        raise RuntimeError("Direct ML-IAP IO needs Kokkos CUDA arrays")
    return torch.as_tensor(arr, device=torch.device("cuda", torch.cuda.current_device()))


def _local_sources(data, n, total, j):
    if n == total:
        return j
    # Re-evaluate the map on every step, also after migration, sorting or
    # neighbor rebuilding. LAMMPS keeps the original image displacement.
    owners = torch.full((total, 1), -1.0, device=j.device, dtype=torch.float64)
    owners[:n, 0] = torch.arange(n, dtype=torch.float64, device=j.device)
    out = torch.empty_like(owners)
    torch.cuda.current_stream().synchronize()
    data.forward_exchange(owners, out, 1)
    torch.cuda.synchronize()
    sources = out.view(-1).index_select(0, j)
    if not bool(((sources >= 0) & (sources < n) & (sources == sources.trunc())).all()):
        raise RuntimeError("Invalid local ghost mapping")
    return sources.long()


def run(bridge, data):
    n, total = int(data.nlocal), int(data.ntotal)
    if bridge.device.type != "cuda" or bridge.dtype != torch.float32:
        raise RuntimeError("Device IO requires CUDA FP32")
    if n == 0 or data.npairs == 0:
        raise ValueError("Device IO requires atoms and pairs on every rank")
    if bridge._io_mode == "local":
        from mpi4py import MPI

        if MPI.COMM_WORLD.Get_size() != 1:
            raise RuntimeError("Ghost remapping requires exactly one MPI rank")
    torch.cuda.synchronize()
    i = _view(data.pair_i).long()
    j = _view(data.pair_j).long()
    if bridge._io_mode == "local":
        j = _local_sources(data, n, total, j)
        total = n
    species = _view(data.elems)[:total].long() + 1
    vec = _view(data.rij).float().requires_grad_()
    batch = dict(
        positions=vec.new_empty(total, 3),
        vectors=vec,
        node_attrs=species,
        edge_index=torch.stack((j, i)),
        natoms=(n, total),
        lammps_ptr=data if total > n else None,
    )
    energy, sites, pairs = bridge.model(batch)
    value = checked_total(energy, sites[:n], pairs)
    if data.eflag:
        ids = _view(data.iatoms)[: data.nlistatoms].long()
        _view(data.eatoms).copy_(sites.detach().index_select(0, ids))
    force = pairs.detach().double().contiguous()
    data.energy = value
    # The Kokkos function consumes a raw pointer on its own execution space.
    torch.cuda.current_stream().synchronize()
    data.update_pair_forces_gpu(force)
    torch.cuda.synchronize()
    bridge.step += 1
