"""Trace a CPU TorchScript graph for single-structure energies and derivatives."""

import argparse

from alphanet.infer.torchscript import export_graph


def freeze_and_save_model(config_path, checkpoint_path, save_path):
    return export_graph(checkpoint_path, save_path, config_path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", "-c")
    p.add_argument("--checkpoint", "-m", required=True)
    p.add_argument("--output", "-o", required=True)
    p.add_argument("--phase-width", type=float, help="Optional scalar phase half-width in radians")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    print(export_graph(a.checkpoint, a.output, a.config, overwrite=a.force, phase_width=a.phase_width))
