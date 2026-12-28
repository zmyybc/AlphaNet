"""PyG datasets for trusted, local AlphaNet training records."""

import warnings
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
from torch_geometric.data import Data, InMemoryDataset
from tqdm import tqdm


def split_indices(n, train_size=None, valid_size=None, test_size=None, seed=42):
    """Return disjoint, repeatable splits. Explicit counts are never exceeded."""
    sizes = (train_size, valid_size, test_size)
    if any(size is not None and size < 0 for size in sizes) or sum(x or 0 for x in sizes) > n:
        raise ValueError(f"Invalid split counts {sizes} for {n} structures")
    ids = shuffle(list(range(n)), random_state=seed)
    if all(size is None for size in sizes):
        valid_size = max(1, n // 10) if n >= 2 else 0
        test_size = max(1, n // 10) if n >= 3 else 0
    valid_size = valid_size or 0
    if train_size is None:
        train_size = n - valid_size - (test_size or 0)
    if train_size and valid_size:
        # Preserve the seeded train/validation selection used by existing runs.
        train, valid = train_test_split(
            ids, train_size=train_size, test_size=valid_size, random_state=seed
        )
    else:
        train, valid = ids[:train_size], ids[train_size : train_size + valid_size]
    used = set(train).union(valid)
    test = [key for key in ids if key not in used][:test_size]
    return dict(train=train, valid=valid, test=test)


def get_pic_datasets(root, name, config):
    names = (config.train_dataset, config.valid_dataset, config.test_dataset)
    if all(names):
        if len(set(names)) < 3:
            warnings.warn("Split names overlap. These sets are not independent.", stacklevel=2)
        datasets = []
        for key, count in zip(names, (config.train_size, config.valid_size, config.test_size)):
            data = CustomPickleDataset(name=key, root=root, config=config)
            if count is not None:
                data = data[split_indices(len(data), train_size=count, seed=config.seed)["train"]]
            datasets.append(data)
        return tuple(datasets)
    if any(names):
        raise ValueError("Set all three split dataset names, or use a single dataset_name")
    data = CustomPickleDataset(name=name, root=root, config=config)
    split = split_indices(
        len(data), config.train_size, config.valid_size, config.test_size, config.seed
    )
    return tuple(data[split[part]] for part in ("train", "valid", "test"))


class CustomPickleDataset(InMemoryDataset):
    """Records contain E, F, R, z, cell, natoms and optional ASE Voigt stress.

    Both joblib input and the PyG cache are trusted local Python data. Delete
    the processed directory for this dataset when replacing its raw records.
    """

    def __init__(
        self,
        root="dataset/",
        name="custom",
        transform=None,
        pre_transform=None,
        pre_filter=None,
        config=None,
    ):
        self.name = name
        self.folder = str(Path(root) / name)
        self.precision = torch.float64 if getattr(config, "dtype", "32") == "64" else torch.float32
        self.config = config
        super().__init__(self.folder, transform, pre_transform, pre_filter)
        self.data, self.slices = torch.load(
            self.processed_paths[0], map_location="cpu", weights_only=False
        )

        sample = self.get(0)
        for flag, key in (("compute_forces", "force"), ("compute_stress", "stress")):
            if getattr(config, flag, key == "force") and key not in sample:
                raise ValueError(
                    f"Missing {key} labels in {self.processed_paths[0]}. Check the raw data and rebuild the processed cache."
                )

    @property
    def raw_file_names(self):
        return sorted(
            p.name for p in Path(self.raw_dir).glob("*.p*") if p.suffix in {".pkl", ".pickle"}
        )

    @property
    def processed_file_names(self):
        suffix = "_fp64" if self.precision == torch.float64 else ""
        return f"{self.name}_pyg{suffix}.pt"

    def process(self):
        records = []
        for path in self.raw_paths:
            obj = joblib.load(path)
            keys = {"E", "R", "z", "cell", "natoms"}
            if getattr(self.config, "compute_forces", True):
                keys.add("F")
            if getattr(self.config, "compute_stress", False):
                keys.add("stress")
            missing = keys - obj.keys()
            if missing:
                raise ValueError(f"Missing columns {sorted(missing)} in {path}")
            keys.update({"F", "stress"} & obj.keys())
            count = len(obj["E"])
            if any(len(obj[k]) != count for k in keys):
                raise ValueError(f"Inconsistent record counts in {path}")
            for i in tqdm(range(count), disable=getattr(self.config, "disable_tqdm", False)):

                def tensor(key, dtype=self.precision, *, obj=obj, i=i):
                    return torch.as_tensor(np.asarray(obj[key][i]), dtype=dtype)

                n = int(tensor("natoms", torch.long).item())
                record = Data(
                    z=tensor("z", torch.long).reshape(n),
                    pos=tensor("R").reshape(n, 3),
                    y=tensor("E").reshape(1),
                    cell=tensor("cell").reshape(3, 3),
                    natoms=torch.tensor([n], dtype=torch.long),
                )
                if "F" in obj:
                    record.force = tensor("F").reshape(n, 3)
                if "stress" in obj:
                    stress = tensor("stress")
                    if stress.numel() == 9:
                        stress = stress.reshape(3, 3)[[0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]]
                    record.stress = stress.reshape(6)
                if n < 1 or record.z.min() < 1 or record.z.max() > 94:
                    raise ValueError(f"Invalid atom count or atomic numbers in {path}, frame {i}")
                if not all(torch.isfinite(value).all() for _, value in record):
                    raise ValueError(f"Non-finite values in {path}, frame {i}")
                if not self.pre_filter or self.pre_filter(record):
                    records.append(self.pre_transform(record) if self.pre_transform else record)
        if not records:
            raise ValueError(
                f"No training records. Add trusted .pkl or .pickle files to {self.raw_dir}"
            )
        if len({tuple(sorted(record.keys())) for record in records}) != 1:
            raise ValueError("Force and stress columns must be consistent across input files")
        torch.save(self.collate(records), self.processed_paths[0])

    def get_idx_split(self, data_size, train_size=None, valid_size=None, test_size=None, seed=None):
        """Compatibility helper for callers requesting a single subsample."""
        counts = [x for x in (train_size, valid_size, test_size) if x is not None]
        if len(counts) == 1:
            return split_indices(data_size, train_size=counts[0], seed=seed)["train"]
        return split_indices(data_size, train_size, valid_size, test_size, seed)
