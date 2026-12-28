"""File identity and safe construction of local model exports."""

import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


def same_input(output, *inputs):
    """Match paths, symlinks and hard links. A configuration may be an object."""
    if output is None:
        return False
    target = Path(output)
    for source in inputs:
        if not isinstance(source, (str, os.PathLike)):
            continue
        try:
            if target.samefile(source):
                return True
        except FileNotFoundError:
            if target.resolve() == Path(source).resolve():
                return True
    return False


@contextmanager
def atomic_output(destination, *, overwrite=False):
    """Keep the previous export intact until the new file has been serialized."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite and (destination.exists() or destination.is_symlink()):
        raise FileExistsError(destination)
    with NamedTemporaryFile(
        dir=destination.parent, prefix="alphanet-", suffix=destination.suffix, delete=False
    ) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
        if overwrite:
            temporary.replace(destination)
        elif os.name == "nt":
            # On Windows rename fails if another writer created the target.
            temporary.rename(destination)
        else:
            # A POSIX rename would silently replace a concurrently created target.
            os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
