# scripts/patch_v0_7_1.py | project v0.7.1 | file v0.1.0 | SPDX-License-Identifier: MIT
import os, pathlib
ROOT = pathlib.Path(os.environ.get("RPTDOSE_ROOT",
                 pathlib.Path(__file__).resolve().parents[1] if "__file__" in dir() else pathlib.Path.cwd()))
PV = "0.7.1"
p = ROOT/"src/rptdose/uq/predict.py"; t = p.read_text()
old = '''def sigma_eff(res, floor_frac=0.01):
    """Total sigma with a relative floor so scores stay finite when heads are untrained."""
    s = np.sqrt(res["epi_std"] ** 2 + res["ale_std"] ** 2)
    return np.maximum(s, floor_frac * np.maximum(res["mean"], 0.0))'''
new = '''def sigma_eff(res, floor_frac=0.01, use_ale=False):
    """Sigma for conformal scores. Default EPISTEMIC-ONLY: the aleatoric log_var head is
    untrained under mse_balanced, so including it would calibrate against noise.
    Set use_ale=True only after the variance head has been fine-tuned."""
    v = res["epi_std"] ** 2
    if use_ale:
        v = v + res["ale_std"] ** 2
    s = np.sqrt(v)
    return np.maximum(s, floor_frac * np.maximum(res["mean"], 0.0))'''
assert old in t, "sigma_eff marker not found (apply v0.7.0 first)"
p.write_text(t.replace(old, new, 1))
(ROOT/"src/rptdose/_version.py").write_text(
    f"# rptdose v{PV} | src/rptdose/_version.py | file v{PV} | SPDX-License-Identifier: MIT\n"
    f'__version__ = "{PV}"\n')
print("patched to v0.7.1 (epistemic-only sigma default)")