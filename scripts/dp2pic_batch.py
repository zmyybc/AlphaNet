"""Convert deepmd to AlphaNet records. Run with --help for options."""

from pathlib import Path

from alphanet.convert import from_deepmd, main, write_dataset


def convert_deepmd_to_custom(
    deepmd_dir, output_path, chunk_size=10000, *, stress=False, energy_only=False
):
    destination = Path(output_path)
    if destination.parent == Path("."):
        destination = Path("dataset") / destination
    rows = from_deepmd(deepmd_dir, energy_only=energy_only, stress=stress)
    return write_dataset(rows, destination, chunk_size)


if __name__ == "__main__":
    main("deepmd")
