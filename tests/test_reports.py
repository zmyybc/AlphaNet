"""Timing, memory and reference comparison semantics for domain benchmarks."""

import pytest

from scripts.summarize_domains import summarize


def report():
    return dict(
        checkpoint="fixture",
        checkpoint_sha256="a" * 64,
        preset="fp32",
        gpu="fixture",
        gpus=1,
        ranks=1,
        atoms=8,
        requested_steps=2,
        velocity_first=True,
        rows=[
            dict(
                step=i,
                force_calls=i + 1,
                dimensions=[8, 8, 32],
                pairs=32,
                wall_s=t,
                drift_meV_atom=i * 0.1,
                allocated_MiB=1024 if not i else 512,
                reserved_MiB=1536,
                host_peak_GiB=4,
                memory_trace=dict(samples=3, device_peak_bytes=2**31),
            )
            for i, t in enumerate([30.0, 1.0, 3.0])
        ],
    )


def test_run0_excluded_from_md_but_included_in_memory():
    data = report()
    result = summarize(data)
    assert result["median_s_per_step"] == result["mean_s_per_step"] == 2.0
    assert result["median_atoms_per_s"] == 4.0
    assert result["peak_live_GiB"] == 1 and result["peak_device_sample_GiB"] == 2
    assert result["max_abs_drift_meV_per_atom"] == pytest.approx(0.2)
    data["requested_steps"] = 0
    data["rows"] = data["rows"][:1]
    data["rows"][0].pop("memory_trace")
    result = summarize(data)
    assert result["median_s_per_step"] is None
    assert result["peak_device_sample_GiB"] is None


def test_unfinished_results_or_changed_weights_are_rejected():
    data = report()
    data["rows"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        summarize(data)
    data = report()
    data["rows"][0]["audit"] = dict(
        operation="compared", passed=True, components=24, reference=dict(checkpoint_sha256="b" * 64)
    )
    with pytest.raises(ValueError, match="weights"):
        summarize(data)
    data = report()
    del data["rows"][0]["memory_trace"]
    with pytest.raises(ValueError, match="NVML"):
        summarize(data)


def test_summary_rejects_inconsistent_phase_settings():
    data = report()
    data["phase_width"] = 0.2
    row = data["rows"][0]
    row.update(native={"dF_max": 0.0})
    with pytest.raises(ValueError, match="Native control.*phase_width"):
        summarize(data)
    row["native_phase_width"] = 0.2
    assert summarize(data)["phase_width"] == 0.2
    row["audit"] = dict(
        operation="compared",
        passed=True,
        components=24,
        reference=dict(checkpoint_sha256=data["checkpoint_sha256"], phase_width=0.0),
    )
    with pytest.raises(ValueError, match="archive.*phase_width"):
        summarize(data)


def test_frame_audit_records_outliers_and_rejects_mismatches(tmp_path):
    import json

    import numpy as np

    from scripts.frame_io import HEADER, compare_archives, compare_initial

    ref = tmp_path / "ref.dat"
    candidate = tmp_path / "sample.dat"
    info = dict(
        format="AlphaNet-Si-initial-v1",
        columns=["x", "y", "z", "fx", "fy", "fz", "site"],
        atoms=8,
        repeat=1,
        lattice=5.435,
        rattle_A=0.02,
        seed=4,
        pairs=32,
        checkpoint_sha256="a" * 64,
        mode="fixture",
        pressure_bar=[0.0] * 6,
        pe_atom_eV=-1.0,
    )
    values = np.zeros((8, 7), dtype="<f8")
    values[:, 0] = np.arange(8) * 0.25
    values[:, 6] = -1.0

    def save(path, data, header):
        path.write_bytes(json.dumps(header).encode().ljust(HEADER, b" ") + data.tobytes())

    save(ref, values, info)
    rev = values[::-1].copy()
    rev[:, 1] += 5.435
    online = compare_initial(ref, info, rev[:, :3], rev[:, 3:6], rev[:, 6], np.arange(8, 0, -1))
    assert online["passed"]
    values[4, 4] = 1.01e-4
    values[6, 6] += 1.1e-4
    save(candidate, values, info)
    result = compare_archives(ref, candidate)
    assert not result["passed"]
    assert result["dF_id"] == 5 and result["dF_axis"] == "y" and result["dSite_id"] == 7
    assert result["first_outlier_ids"] == [5, 7]
    assert result["sites_above_1e_minus_4"] == result["force_components_above_1e_minus_4"] == 1
    save(candidate, values, dict(info, cinf=True))
    with pytest.raises(ValueError, match="cinf"):
        compare_archives(ref, candidate)
    save(candidate, values, dict(info, phase_width=0.2))
    with pytest.raises(ValueError, match="phase_width"):
        compare_archives(ref, candidate)
    save(candidate, values, dict(info, checkpoint_sha256="b" * 64))
    with pytest.raises(ValueError, match="checkpoint_sha256"):
        compare_archives(ref, candidate)
