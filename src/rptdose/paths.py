# rptdose v0.1.0 | src/rptdose/paths.py | file v0.1.0 | SPDX-License-Identifier: MIT
"""Environment-aware data/output roots."""
import os, pathlib
from .env import detect

def repo_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parents[2]

def data_root() -> pathlib.Path:
    p = detect()
    if p == "kaggle":
        return pathlib.Path("/kaggle/working/data")
    if p == "colab":
        return pathlib.Path("/content/data")
    return repo_root() / "data"

def output_root() -> pathlib.Path:
    p = detect()
    if p == "kaggle":
        return pathlib.Path("/kaggle/working/outputs")
    if p == "colab":
        return pathlib.Path("/content/outputs")
    return repo_root() / "outputs"

def ensure_dirs():
    for r in (data_root(), output_root()):
        r.mkdir(parents=True, exist_ok=True)
    return {"data": str(data_root()), "output": str(output_root())}
