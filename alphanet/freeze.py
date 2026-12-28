"""Export inference-only AlphaNet models."""

from pathlib import Path

import click
import torch

from alphanet._files import atomic_output, same_input
from alphanet.checkpoints import export_model, load_model


@click.command()
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True, dir_okay=False),
    help="Model JSON for a plain state dict",
)
@click.option("--checkpoint", "-m", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--output", "-o", required=True, type=click.Path(dir_okay=False, path_type=Path))
@click.option("--device", default="cpu", show_default=True)
@click.option(
    "--phase-width",
    type=float,
    help="Store a scalar phase half-width in radians. Changes the potential without fitting.",
)
@click.option(
    "--smooth-cutoff",
    is_flag=True,
    default=False,
    help="Enable the radial envelope on all messages, including legacy hard-cutoff models.",
)
@click.option(
    "--cinf",
    is_flag=True,
    help="Use flat joins at all orders. Requires a positive phase width and smooth cutoff.",
)
@click.option(
    "--moment-strength",
    type=float,
    help="Second moment coefficient in eV/Å². A positive value requires C∞.",
)
@click.option("--moment-l3", type=float, help="Signed third moment coefficient in eV/Å². Requires C∞.")
@click.option("--moment-l4", type=float, help="Signed fourth moment coefficient in eV/Å². Requires C∞.")
@click.option(
    "--normalized-fte",
    is_flag=True,
    help="Use normalized feature interactions. Changes the potential without fitting.",
)
@click.option("--force", "-f", is_flag=True, help="Replace an existing output.")
@click.option("--verbose", "-v", is_flag=True)
def freeze_model(
    config,
    checkpoint,
    output,
    device,
    phase_width,
    smooth_cutoff,
    cinf,
    moment_strength,
    moment_l3,
    moment_l4,
    normalized_fte,
    force,
    verbose,
):
    """Drop training state and export a .safetensors file or a .pt tensor bundle."""
    if same_input(output, checkpoint, config):
        raise click.ClickException("Use an output different from the training checkpoint")
    if output.exists() and not force:
        raise click.ClickException(f"{output} already exists. Use --force to overwrite.")
    overrides = dict(
        phase_width=phase_width,
        smooth_cutoff=True if smooth_cutoff else None,
        cinf=True if cinf else None,
        moment_strength=moment_strength,
        moment_l3=moment_l3,
        moment_l4=moment_l4,
        normalized_fte=True if normalized_fte else None,
    )
    if any(value is not None for value in overrides.values()):
        click.echo(
            "Changing model settings can change energies and forces. Validate before MD.",
            err=True,
        )
    try:
        if output.suffix == ".safetensors":
            export_model(checkpoint, output, config, overwrite=force, **overrides)
        elif output.suffix == ".pt":
            model, cfg = load_model(checkpoint, config, device=device, **overrides)
            with atomic_output(output, overwrite=force) as temporary:
                torch.save(
                    {
                        "model": model.cpu().state_dict(),
                        "model_config": cfg.model_dump(exclude={"device"}),
                    },
                    temporary,
                )
        else:
            raise click.ClickException("Choose a .safetensors or .pt extension")
        if verbose:
            click.echo(f"Exported {output.stat().st_size} bytes")
        click.echo(str(output))
    except (OSError, RuntimeError, ValueError) as error:
        raise click.ClickException(str(error)) from error


if __name__ == "__main__":
    freeze_model()
