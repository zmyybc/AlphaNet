"""Full frame export and initial-frame oracle for the one-rank Si test.

Write one fixed-size header and 7 little-endian doubles per atom, sorted by
creation ID. Compare in chunks and require the same box and identical positions.
Account for periodic images, but reject any other change to the coordinates.
"""

import json

import numpy as np

HEADER = 8192
STRIDE = 65536


def audit(lmp, metrics, row, save, compare, *, physical=None):
    n = metrics["atoms"]
    if row["step"] < 0 or (compare is not None and row["step"]) or (save is None) == (compare is None):
        raise ValueError("Choose one frame export or initial-frame comparison")
    ids = lmp.numpy.extract_atom("id")[:n]
    x = lmp.numpy.extract_atom("x")[:n]
    # Split integrators have an impulse in atom->f. Only accept their
    # actual AlphaNet force at a matched outer boundary in that case.
    if physical is None and metrics.get("integration") == "split":
        raise ValueError("A split archive requires the physical outer force")
    force = lmp.numpy.extract_atom("f")[:n] if physical is None else physical
    if force.shape != (n, 3) or force.dtype != np.float64:
        raise ValueError("Expected one FP64 vector per atom")
    pe = lmp.numpy.extract_compute("pa", 1, 1)[:n]
    if ids.min() != 1 or ids.max() != n or not np.all(np.bincount(ids)[1:] == 1):
        raise ValueError("Expected unique one-based IDs")
    info = {
        key: metrics[key]
        for key in (
            "atoms",
            "checkpoint_sha256",
            "repeat",
            "lattice",
            "rattle_A",
            "seed",
            "mode",
            "engine",
            "options",
            "block",
            "external",
        )
    }
    info.update(
        format="AlphaNet-Si-initial-v1",
        cinf=metrics.get("cinf", False),
        phase_width=metrics.get("phase_width", 0.0),
        columns=["x", "y", "z", "fx", "fy", "fz", "site"],
        pairs=row["pairs"],
        pressure_bar=row["virial_pressure_bar"],
        pe_atom_eV=row["potential_eV_atom"],
    )
    if physical is not None:
        info.update(
            integration=metrics["integration"],
            outer_fs=metrics["outer_fs"],
            substeps=metrics["substeps"],
            quantity="physical AlphaNet force",
        )
    if row["step"]:
        info.update(
            format="AlphaNet-Si-frame-v1",
            step=row["step"],
            dt_fs=metrics["dt_fs"],
            initial_velocity=metrics["velocity_first"],
            velocity_seed=metrics["velocity_seed"],
        )
    if save:
        data = json.dumps(info, allow_nan=False).encode()
        if len(data) >= HEADER:
            raise ValueError("Header too long")
        save.parent.mkdir(exist_ok=True, parents=True)
        with save.open("xb+") as f:
            f.truncate(HEADER + 56 * n)
            buf = np.memmap(f, dtype="<f8", mode="r+", offset=HEADER, shape=(n, 7))
            for start in range(0, n, STRIDE):
                u = slice(start, start + STRIDE)
                loc = ids[u] - 1
                buf[loc, :3] = x[u]
                buf[loc, 3:6] = force[u]
                buf[loc, 6] = pe[u]
            buf.flush()
            del buf
            f.seek(0)
            f.write(data.ljust(HEADER, b" "))
        return dict(operation="saved", name=save.name, bytes=save.stat().st_size, **info)
    result = compare_initial(compare, info, x, force, pe, ids)
    if not result["passed"]:
        raise RuntimeError(f"Full graph check failed: {result}")
    return result


def compare_initial(compare, info, x, force, pe, ids=None):
    """Align on creation ID and apply the same thresholds online and offline."""
    n = info["atoms"]
    box = info["lattice"] * info["repeat"]
    if compare.stat().st_size != HEADER + 56 * n:
        raise ValueError("Reference size mismatch")
    with compare.open("rb") as f:
        ref = json.loads(f.read(HEADER))
    if ref.get("cinf", False) != info.get("cinf", False):
        raise ValueError("Reference mismatch for cinf")
    if ref.get("phase_width", 0.0) != info.get("phase_width", 0.0):
        raise ValueError("Reference mismatch for phase_width")
    for key in (
        "format",
        "columns",
        "checkpoint_sha256",
        "atoms",
        "repeat",
        "lattice",
        "rattle_A",
        "seed",
        "pairs",
    ):
        if info[key] != ref.get(key):
            raise ValueError("Reference mismatch for " + key)
    buf = np.memmap(compare, dtype="<f8", mode="r", offset=HEADER, shape=(n, 7))
    high_f = high_e = 0
    flagged = []
    max_x = ss_f = ss_e = ss_ref = 0.0
    max_f = max_e = -1.0
    for start in range(0, n, STRIDE):
        u = slice(start, start + STRIDE)
        loc = ids[u] - 1 if ids is not None else np.arange(start, min(n, start + STRIDE))
        old = buf[loc]
        dx = x[u] - old[:, :3]
        dx -= box * np.rint(dx / box)
        max_x = max(max_x, float(np.abs(dx).max()))
        df = force[u] - old[:, 3:6]
        de = pe[u] - old[:, 6]
        if not (np.isfinite(dx).all() and np.isfinite(df).all() and np.isfinite(de).all()):
            raise FloatingPointError("Nonfinite frame comparison")
        too_large = np.abs(df) > 1.0e-4
        site = np.abs(de) > 1.0e-4
        high_f += int(too_large.sum())
        high_e += int(site.sum())
        if len(flagged) < 32:
            flagged.extend((loc[too_large.any(axis=1) | site][: 32 - len(flagged)] + 1).tolist())
        worst_f = int(np.abs(df).argmax())
        worst_e = int(np.abs(de).argmax())
        if abs(df.flat[worst_f]) > max_f:
            max_f = float(abs(df.flat[worst_f]))
            atom_f, axis = int(loc[worst_f // 3] + 1), "xyz"[worst_f % 3]
        if abs(de[worst_e]) > max_e:
            max_e = float(abs(de[worst_e]))
            atom_e = int(loc[worst_e] + 1)
        ss_f += np.square(df).sum()
        ss_e += np.square(de).sum()
        ss_ref += np.square(old[:, 3:6]).sum()
    del buf
    dp = float(abs(np.subtract(info["pressure_bar"], ref["pressure_bar"])).max())
    dpe = abs(info["pe_atom_eV"] - ref["pe_atom_eV"])
    result = dict(
        operation="compared",
        name=compare.name,
        reference=ref,
        atoms=n,
        components=3 * n,
        dX_max_A=max_x,
        force_components_above_1e_minus_4=high_f,
        sites_above_1e_minus_4=high_e,
        first_outlier_ids=flagged,
        dF_max_eV_A=max_f,
        dF_id=atom_f,
        dF_axis=axis,
        dF_rms_eV_A=float(np.sqrt(ss_f / (3 * n))),
        dF_rel_l2=float(np.sqrt(ss_f / max(ss_ref, 1.0e-60))),
        dSite_max_eV=max_e,
        dSite_id=atom_e,
        dSite_rms_eV=float(np.sqrt(ss_e / n)),
        dP_bar=dp,
        dPE_atom_eV=dpe,
    )
    result["passed"] = (
        max_x <= 1.0e-10 and max_f <= 1.0e-4 and max_e <= 1.0e-4 and dp <= 0.5 and dpe <= 1.0e-5
    )
    return result


def compare_archives(reference, candidate):
    """Compare two saved initial states even if their run timings differ."""
    with candidate.open("rb") as handle:
        info = json.loads(handle.read(HEADER))
    if info.get("format") != "AlphaNet-Si-initial-v1" or info.get("columns") != [
        "x",
        "y",
        "z",
        "fx",
        "fy",
        "fz",
        "site",
    ]:
        raise ValueError("Expected an initial silicon frame")
    n = info["atoms"]
    if n < 1 or n != 8 * info["repeat"] ** 3 or candidate.stat().st_size != HEADER + 56 * n:
        raise ValueError("Candidate size mismatch")
    new = np.memmap(candidate, dtype="<f8", mode="r", offset=HEADER, shape=(n, 7))
    result = compare_initial(reference, info, new[:, :3], new[:, 3:6], new[:, 6])
    result["candidate"] = candidate.name
    result["candidate_mode"] = info["mode"]
    return result


def main():
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(
        description="Compare two ID-ordered initial frame archives. A failed tolerance check returns a nonzero exit code."
    )
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() in (args.reference.resolve(), args.candidate.resolve()):
        parser.error("Use a separate JSON output path")
    result = compare_archives(args.reference, args.candidate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Compared {result['components']} force components and {result['atoms']} site energies")
    print(
        f"Maximum force difference {result['dF_max_eV_A']:.6g} eV/Å, maximum site difference {result['dSite_max_eV']:.6g} eV"
    )
    if not result["passed"]:
        raise SystemExit("Full graph check failed. See the JSON report for outliers.")


if __name__ == "__main__":
    main()
