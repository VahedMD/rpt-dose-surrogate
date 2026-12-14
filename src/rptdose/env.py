# rptdose v0.1.0 | src/rptdose/env.py | file v0.1.0 | SPDX-License-Identifier: MIT
"""Platform detection + hardware/version report (no heavy imports)."""
import os, sys, platform, importlib.metadata as md

def detect() -> str:
    if os.path.exists("/kaggle") or os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return "kaggle"
    if os.path.exists("/content") or os.environ.get("COLAB_GPU") is not None:
        return "colab"
    return "local"

def _ver(pkg):
    try:
        return md.version(pkg)
    except Exception:
        return "not-installed"

def report() -> dict:
    gpu = "none"
    try:
        import torch
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return {
        "platform": detect(), "python": sys.version.split()[0],
        "os": platform.platform(), "cpu_count": os.cpu_count(),
        "numpy": _ver("numpy"), "torch": _ver("torch"),
        "opengate": _ver("opengate"), "opengate_core": _ver("opengate-core"),
        "SimpleITK": _ver("SimpleITK"), "gpu": gpu,
    }

def print_report():
    for k, v in report().items():
        print(f"{k:14s}: {v}")
