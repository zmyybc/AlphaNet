"""Summarize completed benchmark_domains.py reports without loading AlphaNet.

Only strictly positive MD steps contribute to integration timing. Memory peaks
include run 0. A sampled NVML peak is a lower bound on device usage.
"""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median


def summarize(data):
    steps, n = data["requested_steps"], data["atoms"]
    rows = data["rows"]
    if not isinstance(steps, int) or steps < 0 or n <= 0 or len(rows) != steps + 1:
        raise ValueError("Incomplete benchmark report")
    cinf = data.get("cinf", False)
    width = data.get("phase_width", 0.0)
    if type(cinf) is not bool or (cinf and not width):
        raise ValueError("Invalid cinf settings")
    if not 0 <= width <= math.pi / 2:
        raise ValueError("Invalid phase_width")
    traced = []
    for step, row in enumerate(rows):
        if row["step"] != step or row["force_calls"] != step + 1:
            raise ValueError("Missing or duplicate force evaluation")
        if row["wall_s"] <= 0 or not math.isfinite(row["wall_s"]):
            raise ValueError("Invalid time")
        if row["dimensions"][0] != n or row["pairs"] <= 0:
            raise ValueError("Unexpected domain size")
        if "native" in row and row.get("native_cinf", False) != cinf:
            raise ValueError("Native control has a different cinf setting")
        if "native" in row and row.get("native_phase_width", 0.0) != width:
            raise ValueError("Native control has a different phase_width")
        trace = row.get("memory_trace")
        if trace is not None:
            if trace.get("error") or trace["samples"] < 1 or trace["device_peak_bytes"] <= 0:
                raise ValueError("Invalid NVML trace")
            traced.append(trace["device_peak_bytes"])
    if traced and len(traced) != len(rows):
        raise ValueError("Incomplete NVML trace")
    audit = rows[0].get("audit", {})
    if audit.get("operation") == "compared" and (
        not audit.get("passed")
        or audit["components"] != 3 * n
        or audit["reference"]["checkpoint_sha256"] != data["checkpoint_sha256"]
    ):
        raise ValueError("Failed reference comparison or incompatible weights")
    if audit.get("operation") == "compared" and audit["reference"].get("cinf", False) != cinf:
        raise ValueError("Reference archive has a different cinf setting")
    if audit.get("operation") == "compared" and audit["reference"].get("phase_width", 0.0) != width:
        raise ValueError("Reference archive has a different phase_width")
    times = [r["wall_s"] for r in rows[1:]]
    return dict(
        checkpoint=data["checkpoint"],
        sha256=data["checkpoint_sha256"],
        preset=data["preset"] or "custom",
        cinf=cinf,
        phase_width=width,
        atoms=n,
        directed_edges_initial=rows[0]["pairs"],
        gpu=data["gpu"],
        gpus=data["gpus"],
        mpi_ranks=data["ranks"],
        run0_s=rows[0]["wall_s"],
        md_steps=steps,
        step_times_s=times,
        median_s_per_step=median(times) if times else None,
        mean_s_per_step=mean(times) if times else None,
        median_atoms_per_s=n / median(times) if times else None,
        peak_live_GiB=max(r["allocated_MiB"] for r in rows) / 1024,
        peak_reserved_GiB=max(r["reserved_MiB"] for r in rows) / 1024,
        peak_device_sample_GiB=max(traced) / 2**30 if traced else None,
        peak_host_GiB=max(r["host_peak_GiB"] for r in rows),
        max_abs_drift_meV_per_atom=(
            max(abs(r["drift_meV_atom"]) for r in rows[1:])
            if times and data["velocity_first"]
            else None
        ),
        initial_comparison=(
            {
                key: audit[key]
                for key in (
                    "components",
                    "dF_max_eV_A",
                    "dF_rms_eV_A",
                    "dSite_max_eV",
                    "dP_bar",
                    "dPE_atom_eV",
                )
            }
            if audit.get("operation") == "compared"
            else None
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, help="Write machine-readable summaries")
    args = parser.parse_args()
    items = []
    for path in args.reports:
        try:
            items.append(summarize(json.loads(path.read_text(encoding="utf-8"))))
        except (ValueError, KeyError, TypeError, OSError) as exc:
            parser.error(f"{path} could not be summarized ({exc})")
    print(
        "| Preset | C∞ | Phase width (rad) | SHA-256 prefix | Atoms | Run 0 (s) | Steps | Median (s/step) | Live (GiB) | Device (GiB) |"
    )
    print("| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for item in items:

        def fmt(key, row=item):
            value = row[key]
            return "—" if value is None else f"{value:.4f}"

        print(
            f"| {item['preset']} | {item['cinf']} | {item['phase_width']:g} | {item['sha256'][:12]} | {item['atoms']:,} | {fmt('run0_s')} | "
            f"{item['md_steps']} | {fmt('median_s_per_step')} | {fmt('peak_live_GiB')} | "
            f"{fmt('peak_device_sample_GiB')} |"
        )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(items, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
