import re
from pathlib import Path

from setuptools import find_packages, setup

root = Path(__file__).resolve().parent
version = re.search(
    r'^__version__ = "(.+)"', (root / "alphanet/__init__.py").read_text(), re.MULTILINE
)[1]

setup(
    name="alphanet",
    version=version,
    description="Graph neural network interatomic potentials for PyTorch, ASE and LAMMPS",
    long_description=(root / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    url="https://github.com/zmyybc/AlphaNet",
    license_files=("LICENSE",),
    packages=find_packages(include=["alphanet", "alphanet.*"]),
    install_requires=[
        "ase>=3.22",
        "click>=8",
        "matscipy>=1.1.1",
        "numpy>=1.24",
        "pydantic>=2",
        "safetensors>=0.4.3",
        "torch>=2.1.2",
        "torch-geometric>=2.5",
    ],
    extras_require={
        "train": [
            "joblib",
            "matplotlib>=3.6",
            "pytorch-lightning>=2.2,<3",
            "scikit-learn",
            "tensorboard",
            "tqdm",
        ],
        "jax": ["jax>=0.4.35"],
        "phonons": ["ase>=3.29", "phono3py==3.31.1", "phonopy==3.5.1", "moyopy>=0.21"],
        "cuda": ["triton>=3.2", "cupy-cuda12x"],
        "test": ["pytest>=7", "ruff"],
        "lammps": ["mpi4py", "cython", "scipy"],
    },
    entry_points={
        "console_scripts": [
            "alpha-train=alphanet.cli:main",
            "alpha-eval=alphanet.eval:evaluate",
            "alpha-conv=alphanet.state_dict:cli",
            "alpha-freeze=alphanet.freeze:freeze_model",
            "alpha-lammps=alphanet.create_lammps_model:main",
            "alpha-download=alphanet.pretrained:main",
            "alpha-predict=alphanet.predict:main",
        ]
    },
    python_requires=">=3.10",
)
