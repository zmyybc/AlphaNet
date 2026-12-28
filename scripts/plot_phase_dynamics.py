"""Plot the output of check_phase_dynamics.py for its two diagnostic cells."""

import argparse
import json
from pathlib import Path

import numpy as np


def render(files, output):
    import matplotlib.pyplot as plt

    from alphanet.models.phase import continued_phase

    series = {}
    for filename in files:
        d = json.loads(filename.read_text(encoding="utf-8"))
        key = d["case"]
        if key in series or len(d["runs"]) != 2 or not d.get("cinf"):
            raise ValueError("Provide two C∞ results with two timesteps each")
        series[key] = d
    widths = {d["phase_width"] for d in series.values()}
    if set(series) != {"si", "co-pt"} or len(widths) != 1 or min(widths) <= 0:
        raise ValueError("Use one Si and one CO/Pt trajectory at the same positive phase width")
    width = widths.pop()
    coarse, smooth, ink = "#98492E", "#086D70", "#152E46"
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelcolor": ink,
            "text.color": ink,
            "axes.edgecolor": "#B4C5D0",
            "xtick.color": "#486075",
            "ytick.color": "#486075",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    ):
        fig, axes = plt.subplots(
            1, 3, figsize=(12, 3.7), gridspec_kw={"width_ratios": [0.93, 1.1, 1.1]}
        )
        fig.subplots_adjust(top=0.73, bottom=0.20, left=0.057, right=0.98, wspace=0.38)
        for ax in axes:
            ax.grid(axis="y", color="#DDE5EB", linewidth=0.7)
            ax.set_axisbelow(True)
            ax.tick_params(length=3)
        p = axes[0]
        t = np.linspace(-1.55 * width, 1.55 * width, 601)
        phase = continued_phase(-np.sin(t), -np.cos(t), width, np, cinf=True)
        p.axvspan(-width, width, color=smooth, alpha=0.08)
        p.axhline(0, color="#B4C5D0", lw=0.7)
        p.plot(t, phase, color=smooth, lw=2.4)
        p.set(
            xlabel="Angle from the cut (rad)",
            ylabel="Scalar phase (rad)",
            yticks=[-np.pi, 0, np.pi],
            yticklabels=["−π", "0", "π"],
            xlim=(t[0], t[-1]),
            xticks=[-width, 0, width],
            ylim=(-3.64, 3.64),
        )
        p.set_title(
            "A   Crossing the phase cut", loc="left", pad=13, fontsize=11, weight="bold", color=ink
        )
        cases = [("si", "B   Si  ·  OMat24"), ("co-pt", "C   CO/Pt(111)  ·  AQCat25")]
        for ax, (case, title) in zip(axes[1:], cases):
            data = series[case]
            for r, color, style in zip(
                sorted(data["runs"], key=lambda r: -r["dt_fs"]),
                [coarse, smooth],
                [(0, (4, 2)), "-"],
                strict=True,
            ):
                step = r["dt_fs"]
                t = np.arange(r["steps"] + 1) * step
                ax.plot(
                    t,
                    np.array(r["delta_total_meV_atom"]) * 1000,
                    color=color,
                    ls=style,
                    lw=1.35,
                    label=f"{step:g} fs",
                )
            ax.set(xlim=(0, t[-1]), xlabel="Time (fs)", ylabel="ΔE (µeV/atom)")
            ax.set_title(title, loc="left", pad=13, fontsize=11, weight="bold", color=ink)
            low, high = ax.get_ylim()
            ax.set_ylim(low, high + 0.15 * (high - low))
            ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=8.5, columnspacing=1.2)
        fig.suptitle(
            "C∞ scalar phase and total energy in NVE dynamics",
            x=0.057,
            y=0.98,
            ha="left",
            color=ink,
            fontsize=14,
            weight="bold",
        )
        fig.savefig(output, dpi=170, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs=2, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.inputs, args.output)
