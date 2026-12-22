# scripts/patch_v0_6_3.py | project v0.6.3 | file v0.1.0 | SPDX-License-Identifier: MIT
import os, pathlib
ROOT = pathlib.Path(os.environ.get("RPTDOSE_ROOT",
                 pathlib.Path(__file__).resolve().parents[1] if "__file__" in dir() else pathlib.Path.cwd()))
PV = "0.6.3"
p = ROOT / "scripts/eval_surrogate_anchors.py"; t = p.read_text()
old = '    ap.add_argument("--ckpt", default="best.pt")'
new = '    ap.add_argument("--ckpt", default="best.pt")\n    ap.add_argument("--phantoms", default="")'
assert old in t, "arg marker not found"
t = t.replace(old, new, 1)
old2 = "    split = json.loads((out / \"split.json\").read_text()); allowed = set(split[a.split])"
new2 = ("    split = json.loads((out / \"split.json\").read_text())\n"
        "    if a.phantoms:\n"
        "        allowed = set(s.strip() for s in a.phantoms.split(\",\") if s.strip())\n"
        "        print(\"confirmatory phantoms (override):\", sorted(allowed))\n"
        "    else:\n"
        "        allowed = set(split[a.split])")
assert old2 in t, "allowed marker not found"
t = t.replace(old2, new2, 1)
p.write_text(t)
(ROOT / "src/rptdose/_version.py").write_text(
    f"# rptdose v{PV} | src/rptdose/_version.py | file v{PV} | SPDX-License-Identifier: MIT\n"
    f'__version__ = "{PV}"\n')
print(f"patched to v{PV}")