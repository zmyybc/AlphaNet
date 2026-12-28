"""Command-line training and fine-tuning."""

import click

from alphanet.config import All_Config


@click.command()
@click.argument("config", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--num_devices",
    "--num-devices",
    type=click.IntRange(min=0),
    default=1,
    help="GPUs per node, 0 for CPU",
)
@click.option(
    "--num_nodes", "--num-nodes", type=click.IntRange(min=1), default=1, help="Number of nodes"
)
@click.option("--resume", is_flag=True, help="Restore the full Lightning training state.")
@click.option(
    "--continue-phase",
    is_flag=True,
    help="With --resume, explicitly switch a scalar checkpoint to the positive phase_width in CONFIG.",
)
@click.option(
    "--continue-moments",
    is_flag=True,
    help="With --resume, activate the configured angular moments on a checkpoint with none. Combine with --continue-phase for an uncontinued scalar model.",
)
@click.option(
    "--continue-fte",
    is_flag=True,
    help="With --resume, explicitly enable normalized_fte on an existing unnormalized checkpoint.",
)
@click.option(
    "--ckpt_path",
    "--ckpt-path",
    type=click.Path(exists=True, dir_okay=False),
    help="Checkpoint for --resume",
)
@click.option(
    "--finetune",
    type=click.Path(exists=True, dir_okay=False),
    help="Initialize model weights with a fresh optimizer.",
)
def main(
    config,
    num_nodes,
    num_devices,
    resume,
    ckpt_path,
    finetune,
    continue_phase,
    continue_moments,
    continue_fte,
):
    """Train AlphaNet from a JSON CONFIG with data, model and train sections."""
    if resume != bool(ckpt_path):
        raise click.UsageError("--resume and --ckpt_path must be supplied together")
    if continue_phase and not resume:
        raise click.UsageError("--continue-phase requires --resume and --ckpt_path")
    if continue_moments and not resume:
        raise click.UsageError("--continue-moments requires --resume and --ckpt_path")
    if continue_fte and not resume:
        raise click.UsageError("--continue-fte requires --resume and --ckpt_path")
    if resume and finetune:
        raise click.UsageError("Choose either --finetune or --resume")
    try:
        from alphanet.train import run_training
    except ImportError as error:
        raise click.ClickException(f"Install the train extra before fitting. {error}") from error
    try:
        cfg = All_Config.from_json(config)
        options = dict(
            num_nodes=num_nodes,
            num_devices=num_devices,
            resume=resume,
            continue_phase=continue_phase,
            continue_moments=continue_moments,
            continue_fte=continue_fte,
            ckpt_path=ckpt_path,
            finetune_path=finetune,
        )
        click.echo(
            f"Dataset {cfg.data.dataset_name}, {cfg.train.epochs} epochs, batch size {cfg.train.batch_size}"
        )
        click.echo(
            f"Model with {cfg.model.num_layers} layers, {cfg.model.hidden_channels} channels, "
            f"cutoff {cfg.model.cutoff} Å"
        )
        run_training(cfg, options)
    except (ValueError, OSError) as error:
        raise click.ClickException(str(error)) from error


if __name__ == "__main__":
    main()
