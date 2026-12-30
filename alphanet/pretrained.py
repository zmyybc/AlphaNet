"""Keep local validation inputs separate from verified model downloads."""

from __future__ import annotations

import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import click

RELEASE = "v0.2.1"
BASE_URL = f"https://github.com/zmyybc/AlphaNet/releases/download/{RELEASE}"
# These are the stable local names used by the validation scripts. Publish
# only after pinning the final file size and SHA-256 of each inference file.
MODELS = {
    name: {"filename": f"alphanet-{name}.safetensors", "sha256": None, "bytes": None}
    for name in ("mptrj-salex", "omat24")
}
MODELS["aqcat25"] = {
    "filename": "alphanet-aqcat25.safetensors",
    "sha256": "0d89746b6e607cf467566e9303fbf112f618c56c0b2fcc7cf741b73d6f3e1fc6",
    "bytes": 19365356,
}
MODELS["omc25"] = {
    "filename": "alphanet-omc25.safetensors",
    "sha256": "3184470edc1f1c8098ee3390036b0e2a1b271816174c411cd78b065e6401215d",
    "bytes": 19365356,
}


def _digest(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def local_model(name: str, directory="weights") -> Path:
    """Open a user-supplied validation file. Never download a missing file."""
    if name not in MODELS:
        raise ValueError(f"Choose one of {', '.join(MODELS)}")
    info = MODELS[name]
    path = Path(directory) / info["filename"]
    if not path.is_file():
        raise FileNotFoundError(f"Supply a local {name} inference file at {path}.")
    if info["sha256"] is not None and (
        path.stat().st_size != info["bytes"] or _digest(path) != info["sha256"]
    ):
        raise ValueError(f"Existing file failed verification: {path}")
    return path


def download_model(name: str, directory="weights", *, overwrite=False) -> Path:
    """Reuse a verified file or atomically install one after validation."""
    if name not in MODELS:
        raise ValueError(f"Choose one of {', '.join(MODELS)}")
    info = MODELS[name]
    if info["sha256"] is None or info["bytes"] is None:
        raise ValueError(
            f"No official {name} weights are published for {RELEASE}. "
            "Use alpha-predict with --checkpoint PATH for a trusted local model."
        )
    path = Path(directory) / info["filename"]
    if path.exists() and not overwrite:
        return local_model(name, directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with urlopen(f"{BASE_URL}/{path.name}", timeout=90) as response:
            with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as handle:
                temp = Path(handle.name)
                while block := response.read(1024 * 1024):
                    if handle.tell() + len(block) > info["bytes"]:
                        raise ValueError(f"Unexpected size for {name}")
                    handle.write(block)
        if temp.stat().st_size != info["bytes"] or _digest(temp) != info["sha256"]:
            raise ValueError(f"Truncated or corrupt download for {name}")
        temp.replace(path)
        return path
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


@click.command()
@click.argument("model", required=False, type=click.Choice(sorted(MODELS)))
@click.option(
    "--list", "list_models", is_flag=True, help="Show model availability without downloading."
)
@click.option(
    "--directory", "-d", default="weights", show_default=True, type=click.Path(file_okay=False)
)
@click.option("--force", is_flag=True, help="Replace an existing file only after verification.")
def main(model, directory, force, list_models):
    """Download a verified inference checkpoint. AQCat25 is for non-commercial use."""
    if list_models:
        for name, entry in MODELS.items():
            status = "available" if entry["sha256"] is not None else "pending"
            click.echo(f"{name}  {status}")
        return
    if model is None:
        raise click.UsageError("Choose a model or use --list.")
    if model == "aqcat25":
        click.echo("AQCat25 — CC BY-NC-SA 4.0. See https://www.sandboxaq.com/aqcat25", err=True)
    try:
        path = download_model(model, directory, overwrite=force)
    except (ValueError, OSError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(path)


if __name__ == "__main__":
    main()
