# rptdose v0.1.0 | scripts/kaggle_setup.py | file v0.1.0 | SPDX-License-Identifier: MIT
"""Run inside a Kaggle/Colab cell: install MC+base (skip torch), add src to path, report env."""
import sys, subprocess, pathlib

def setup(repo_url=None, install=True):
    if install:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                        "opengate>=10.1.1,<10.2", "SimpleITK>=2.3",
                        "numpy>=1.26,<3", "scipy>=1.11", "pyyaml>=6", "tqdm", "rich"], check=False)
    root = pathlib.Path.cwd()
    if repo_url and not (root / "rpt-dose-surrogate").exists():
        subprocess.run(["git", "clone", "--depth", "1", repo_url], check=False)
    src = root / "rpt-dose-surrogate" / "src"
    if src.exists():
        sys.path.insert(0, str(src))
    return str(src)
