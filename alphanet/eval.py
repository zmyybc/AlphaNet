"""Run inference on each configured split and save metrics and parity plots."""

from pathlib import Path

import click

from alphanet.config import All_Config


def prepare_dataloaders(config, data_root=None, batch_size=None):
    from torch_geometric.loader import DataLoader

    from alphanet.data import get_pic_datasets

    datasets = get_pic_datasets(data_root or config.data.root, config.dataset_name, config)
    return {
        name: DataLoader(
            split,
            batch_size=batch_size or config.train.vt_batch_size,
            num_workers=config.train.num_workers,
            shuffle=False,
        )
        for name, split in zip(("train", "valid", "test"), datasets)
    }


@click.command()
@click.option("--config", "-c", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--checkpoint", "-m", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--device", help="PyTorch device. Uses CUDA when available, otherwise CPU.")
@click.option(
    "--output-dir",
    default="eval_results",
    show_default=True,
    type=click.Path(file_okay=False, path_type=Path),
)
@click.option("--data-root", type=click.Path(exists=True, file_okay=False))
@click.option("--batch-size", type=click.IntRange(min=1), help="Override the validation batch size.")
@click.option("--quiet", is_flag=True, help="Disable progress bars.")
def evaluate(config, checkpoint, device, output_dir, data_root, batch_size, quiet):
    """Compare energies per atom, forces and optional stresses against labels."""
    try:
        import torch

        from alphanet.data import get_pic_datasets  # noqa: F401
        from alphanet.evaler import Evaluator
    except ImportError as error:
        raise click.ClickException(f"Install the train extra before evaluation. {error}") from error
    try:
        cfg = All_Config.from_json(config)
        loaders = prepare_dataloaders(cfg, data_root, batch_size)
        if not any(len(x.dataset) for x in loaders.values()):
            raise click.ClickException(
                "No structures to evaluate. Check dataset names and split sizes."
            )
        evaluator = Evaluator(
            model_path=checkpoint,
            config=cfg,
            device=device or ("cuda" if torch.cuda.is_available() else "cpu"),
        )
        metrics = evaluator.evaluate(loaders, plots_dir=output_dir, disable=quiet)
        for split, quantities in metrics.items():
            for key, info in quantities.items():
                if info["mae"] is not None:
                    click.echo(
                        f"{split} {key} MAE {info['mae']:.6g} {info['unit']}, RMSE {info['rmse']:.6g}"
                    )
        click.echo(f"Analysis saved in {output_dir}")
    except (OSError, ValueError) as error:
        raise click.ClickException(str(error)) from error


if __name__ == "__main__":
    evaluate()
