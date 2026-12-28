"""Predict energy, forces and optional stress for a stream of ASE structures."""

from pathlib import Path

import click
import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import iread, write
from ase.io.formats import UnknownFileTypeError

from alphanet.pretrained import MODELS, download_model


def _calculator(path, config, backend, device, precision, preset, block, phase_width=None):
    if backend == "domains":
        from alphanet.infer.domains import DomainCalculator, DomainSettings

        if device == "cpu" or precision != "32":
            raise click.UsageError("Domain inference requires CUDA and precision 32.")
        return DomainCalculator(
            path,
            config,
            phase_width=phase_width,
            settings=DomainSettings(preset=preset or "fp32", block=block or 8192),
        )
    if preset is not None or block is not None:
        raise click.UsageError("--preset and --block require --backend domains.")
    if backend == "jax":
        from alphanet.infer.jax_calc import AlphaNetCalculator
    else:
        from alphanet.infer.calc import AlphaNetCalculator
    return AlphaNetCalculator(
        path, config, device=device or "cpu", precision=precision, phase_width=phase_width
    )


def predict_frames(frames, calculator, handle, *, stress=False):
    """Write unconstrained predictions without copying any input labels."""
    count = 0
    for count, frame in enumerate(frames, 1):
        if not len(frame):
            raise ValueError(f"Frame {count} contains no atoms")
        if stress and (not frame.pbc.any() or frame.cell.rank != 3 or frame.cell.volume <= 0):
            raise ValueError(f"Stress requires a periodic cell with positive volume at frame {count}")
        result = Atoms(numbers=frame.numbers, positions=frame.positions, cell=frame.cell, pbc=frame.pbc)
        result.calc = calculator
        values = {}
        try:
            if stress:
                values["stress"] = result.get_stress()
            values["energy"] = result.get_potential_energy()
            values["forces"] = result.get_forces()
        except FloatingPointError as exc:
            raise ValueError(f"Non-finite prediction at frame {count}. {exc}") from exc
        if not all(np.isfinite(x).all() for x in values.values()):
            raise ValueError(f"Non-finite prediction at frame {count}")
        result.calc = SinglePointCalculator(result, **values)
        write(handle, result, format="extxyz")
    if count == 0:
        raise ValueError("No structures found")
    return count


@click.command()
@click.argument("input_path", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option(
    "--model", type=click.Choice(sorted(MODELS)), help="A release model to download and verify."
)
@click.option(
    "--directory",
    "-d",
    type=click.Path(path_type=Path, file_okay=False),
    default="weights",
    show_default=True,
)
@click.option(
    "--checkpoint",
    "-m",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    help="Local weights instead of --model.",
)
@click.option(
    "--config",
    "-c",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    help="Model JSON for a plain state dictionary.",
)
@click.option(
    "--output",
    "-o",
    required=True,
    type=click.Path(path_type=Path, dir_okay=False),
    help="New extended XYZ file.",
)
@click.option(
    "--format", "input_format", help="ASE input format. The default uses automatic detection."
)
@click.option(
    "--backend", type=click.Choice(["torch", "jax", "domains"]), default="torch", show_default=True
)
@click.option(
    "--device", type=click.Choice(["cpu", "cuda"]), help="Defaults to CPU, or CUDA for domains."
)
@click.option("--precision", type=click.Choice(["32", "64"]), default="32", show_default=True)
@click.option(
    "--phase-width",
    type=float,
    help="Override the scalar phase half-width in radians. Changes the potential.",
)
@click.option("--stress", is_flag=True, help="Also write stress for periodic structures.")
@click.option(
    "--preset",
    type=click.Choice(["fp32", "balanced", "fast", "refined"]),
    help="Domain preset. Defaults to fp32.",
)
@click.option("--block", type=click.IntRange(min=1), help="Owned atoms per domain. Defaults to 8192.")
def main(
    input_path,
    model,
    directory,
    checkpoint,
    config,
    output,
    input_format,
    backend,
    device,
    precision,
    phase_width,
    stress,
    preset,
    block,
):
    """Evaluate all frames of INPUT_PATH. Choose --model or --checkpoint.

    Output retains atomic numbers, positions, cell and PBC. Predictions use
    eV, eV/Å and eV/Å³. Only load trusted local checkpoints and inputs.
    """
    if bool(model) == bool(checkpoint):
        raise click.UsageError("Choose exactly one of --model and --checkpoint.")
    if output.suffix.lower() not in {".xyz", ".extxyz"}:
        raise click.UsageError("Choose an output ending in .xyz or .extxyz.")
    if output.exists():
        raise click.ClickException(f"Output exists. Choose a new file. {output}")
    if model == "aqcat25":
        click.echo("AQCat25 is for noncommercial use under CC BY-NC-SA 4.0.", err=True)
    try:
        path = download_model(model, directory) if model else checkpoint
        calculator = _calculator(path, config, backend, device, precision, preset, block, phase_width)
        frames = iread(input_path, index=":", format=input_format)
        output.parent.mkdir(parents=True, exist_ok=True)
        handle = output.open("x", encoding="utf-8")
        try:
            with handle:
                count = predict_frames(frames, calculator, handle, stress=stress)
        except BaseException:
            output.unlink(missing_ok=True)
            raise
    except (
        ImportError,
        ValueError,
        OSError,
        RuntimeError,
        KeyError,
        IndexError,
        UnknownFileTypeError,
    ) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Wrote {count} frame(s) to {output}")


if __name__ == "__main__":
    main()
