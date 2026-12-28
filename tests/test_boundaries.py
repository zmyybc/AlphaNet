"""Boundary cases for the energy and derivative entry points."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from alphanet.config import AlphaConfig
from alphanet.infer.lammps_mliap_alphanet import LAMMPS_MLIAP_ALPHANET
from alphanet.models.model import AlphaNetWrapper


def small_model(use_pbc=False):
    torch.manual_seed(22)
    cfg = AlphaConfig(
        hidden_channels=32,
        num_layers=2,
        num_radial=8,
        dtype="64",
        compute_forces=True,
        use_pbc=use_pbc,
        has_dropout_flag=False,
    )
    return AlphaNetWrapper(cfg).double().eval()


def test_isolated_native_mliap_includes_site_energy():
    model = small_model()
    bridge = LAMMPS_MLIAP_ALPHANET(model)
    bridge.device = torch.device("cpu")
    bridge.initialized = True
    bridge._io_mode = "host"
    data = SimpleNamespace(
        nlocal=2,
        ntotal=2,
        npairs=0,
        elems=np.array([0, 5]),
        eatoms=np.zeros(2),
        eflag=True,
    )
    bridge.compute_forces(data)
    x = torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=torch.double)
    energy, forces, _, sites = model(
        x, torch.tensor([1, 6]), torch.tensor([0, 0]), torch.tensor([2]), return_atom_energy=True
    )
    assert data.energy == pytest.approx(energy.item(), abs=1e-10)
    np.testing.assert_allclose(data.eatoms, sites.detach().numpy(), atol=1e-10)
    torch.testing.assert_close(forces, torch.zeros_like(forces))


def test_batch_without_cell_matches_separate_molecules():
    model = small_model()
    x = torch.tensor([[0, 0, 0], [0.8, 0, 0], [-1, 0, 0], [0.3, 0, 0]], dtype=torch.double)
    z = torch.tensor([1, 1, 6, 8])
    batch, counts = torch.tensor([0, 0, 1, 1]), torch.tensor([2, 2])
    energy, forces, _ = model(x, z, batch, counts)
    for k in (0, 1):
        mask = batch == k
        ref, f, _ = model(x[mask], z[mask], torch.zeros(2, dtype=torch.long), counts[:1])
        torch.testing.assert_close(energy[k], ref)
        torch.testing.assert_close(forces[mask], f)
    with pytest.raises(ValueError, match="cell"):
        model(x, z, batch, counts, compute_stress=True)
    with pytest.raises(ValueError, match="cell"):
        small_model(True)(x, z, batch, counts)
