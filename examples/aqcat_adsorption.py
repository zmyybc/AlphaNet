"""Scan rigid, C-down CO above an atop site on Pt(111) with AQCat25.

All energies are relative to the same slab and molecule separated by 7 Å.
The in-plane cell, bond length and slab coordinates are fixed. AQCat25
weights are for noncommercial use under CC BY-NC-SA 4.0.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import add_adsorbate, fcc111

from alphanet.infer.calc import AlphaNetCalculator
from alphanet.pretrained import local_model


def build_slab():
    atoms = fcc111("Pt", size=(3, 3, 3), a=3.92, vacuum=12)
    co = Atoms("CO", positions=[[0, 0, 0], [0, 0, 1.15]])
    add_adsorbate(atoms, co, 7.0, "ontop", mol_index=0)
    return atoms


def scan(calc, heights):
    atoms = build_slab()
    atoms.calc = calc
    top = atoms.positions[:-2, 2].max()
    reference = atoms.get_potential_energy()
    for h in heights:
        atoms.positions[-2:, 2] = top + np.array([h, h + 1.15])
        energy = atoms.get_potential_energy() - reference
        force = atoms.get_forces()[-2:, 2].sum()
        if not np.isfinite([energy, force]).all():
            raise FloatingPointError(f"Non-finite result at {h} Å")
        yield float(h), float(energy), float(force)


def plot_scan(rows, path):
    """Plot the full energy scan and the force near the sampled minimum."""
    import matplotlib.pyplot as plt

    h, energy, force = np.asarray(rows).T
    low = int(energy.argmin())
    ink, subdued = "#162d43", "#4d6378"
    with plt.rc_context(
        {
            "font.size": 10,
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": subdued,
            "ytick.color": subdued,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#a9b9c7",
            "font.family": "DejaVu Sans",
        }
    ):
        fig, (a, b) = plt.subplots(1, 2, figsize=(10.8, 4.0))
        try:
            fig.subplots_adjust(left=0.075, right=0.976, top=0.78, bottom=0.195, wspace=0.29)
            fig.text(0.058, 0.905, "CO on Pt(111)", weight="bold", fontsize=16)
            fig.text(
                0.975, 0.915, "AQCat25   /   rigid scan   /   atop site", ha="right", color=subdued
            )
            for axis in (a, b):
                axis.grid(axis="y", color="#dae3e9", lw=0.8)
                axis.set_axisbelow(True)
                axis.axhline(0, c="#8aa0b1", lw=1, ls="--")
                axis.tick_params(length=0, pad=7)
                axis.set_xlabel("C height above Pt (Å)", labelpad=9)
            a.set_title("Energy relative to 7 Å (eV)", loc="left", size=11, weight="bold", pad=9)
            a.plot(h, energy, "o-", lw=1.8, ms=4, color="#0c7775")
            a.scatter(h[low], energy[low], s=56, c="#0c7775", edgecolors="white", zorder=3)
            a.annotate(
                f"{energy[low]:.3f} eV at {h[low]:.2f} Å",
                xy=(h[low], energy[low]),
                xytext=(2.10, 1.45),
                color="#075e5d",
                weight="normal",
                arrowprops={"arrowstyle": "-", "color": "#0c7775", "shrinkB": 5},
            )
            a.set_xticks([1.4, 1.9, 2.4, 2.9, 3.4, 3.9])
            a.set_xlim(1.32, 4.08)
            a.set_ylim(-1.56, 5.76)
            b.set_title(
                "Normal force near the minimum (eV/Å)", loc="left", size=11, weight="bold", pad=9
            )
            close = (h >= 1.8) & (h <= 3.2)
            b.plot(h[close], force[close], "o-", lw=1.8, ms=4, color="#b34c25")
            b.set_xlim(1.76, 3.24)
            b.set_xticks(np.arange(1.8, 3.21, 0.2))
            b.set_ylim(min(-2.5, force[close].min() - 0.4), max(3.0, force[close].max() + 0.4))
            b.text(3.17, 1.65, "+ away from Pt", ha="right", color="#9c421e")
            b.text(3.17, -1.85, "− toward Pt", ha="right", color="#9c421e")
            with path.open("xb") as f:
                fig.savefig(f, format="png", dpi=180, facecolor="white")
        finally:
            plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase-width", type=float, help="Optional scalar phase half-width in radians")
    p.add_argument("--device", default="cpu")
    p.add_argument("--directory", type=Path, default=Path("weights"))
    p.add_argument("--checkpoint", type=Path, help="Path to a trusted local surface potential.")
    p.add_argument("--output", type=Path, help="Write a new CSV file")
    p.add_argument(
        "--check-forces", action="store_true", help="Compare forces to centered energy differences"
    )
    p.add_argument("--plot", type=Path, help="Write a new PNG using Matplotlib")
    args = p.parse_args()
    if args.output and args.plot and args.output.resolve() == args.plot.resolve():
        p.error("Use different paths for the CSV and PNG")
    if args.plot and args.plot.suffix.lower() != ".png":
        p.error("Use a .png filename for --plot")
    for path in (args.output, args.plot):
        if path and path.exists():
            p.error(f"Output exists. Choose a new path. {path}")
    try:
        path = args.checkpoint or local_model("aqcat25", args.directory)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    calc = AlphaNetCalculator(path, device=args.device, precision="64", phase_width=args.phase_width)
    rows = list(scan(calc, np.arange(14, 41) * 0.1))
    print("height (Å)    ΔE (eV)    Fz on CO (eV/Å)")
    for h, e, f in rows:
        print(f"{h:10.2f} {e:10.5f} {f:17.5f}")
    h, e, _ = min(rows, key=lambda row: row[1])
    print(f"Lowest sampled energy {e:.5f} eV at {h:.2f} Å")
    if args.check_forces:
        step = 1e-5
        errors = []
        for height in [1.75, 1.90, 2.25, 3.50]:
            left, center, right = scan(calc, [height - step, height, height + step])
            derivative = (right[1] - left[1]) / (2 * step)
            errors.append(abs(center[2] + derivative))
        print(f"Maximum |Fz + dE/dh| at four heights {max(errors):.3e} eV/Å")
        if max(errors) > 1e-5:
            raise RuntimeError("Energy and force disagree on the rigid CO displacement")
    if args.plot:
        plot_scan(rows, args.plot)
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("height_A", "delta_energy_eV", "co_force_z_eV_per_A"))
            writer.writerows(rows)


if __name__ == "__main__":
    main()
