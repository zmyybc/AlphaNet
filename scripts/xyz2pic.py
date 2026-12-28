"""Convert extxyz to AlphaNet records. Run with --help for options."""

from pathlib import Path

from alphanet.convert import from_xyz, main, write_dataset


def convert_xyz_to_custom(xyz_file, output_path, chunk_size=10000, *, stress=False, energy_only=False):
    destination = Path(output_path)
    if destination.parent == Path("."):
        destination = Path("dataset") / destination
    rows = from_xyz(xyz_file, energy_only=energy_only, stress=stress)
    return write_dataset(rows, destination, chunk_size)


if __name__ == "__main__":
    main("extxyz")
