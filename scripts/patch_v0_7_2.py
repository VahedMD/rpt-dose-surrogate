# scripts/patch_v0_7_2.py | project v0.7.2 | file v0.1.0 | SPDX-License-Identifier: MIT
import os, pathlib
ROOT = pathlib.Path(os.environ.get("RPTDOSE_ROOT",
                 pathlib.Path(__file__).resolve().parents[1] if "__file__" in dir() else pathlib.Path.cwd()))
PV = "0.7.2"

# 1) loader: fall back to seed_result.json (anchors written by run_anchors)
p = ROOT/"src/rptdose/data/dataset.py"; t = p.read_text()
old = '    run = json.loads((d / "run.json").read_text()) if (d / "run.json").exists() else {}'
new = ('    run = {}\n'
       '    for name in ("run.json", "seed_result.json"):\n'
       '        if (d / name).exists():\n'
       '            run = json.loads((d / name).read_text()); break')
assert old in t, "dataset.py marker not found"; p.write_text(t.replace(old, new, 1))

# 2) run_anchors: write run.json for future anchors
p = ROOT/"scripts/run_anchors.py"; t = p.read_text()
if "import argparse, time, pathlib, sys" in t and "import json" not in t.split("def ")[0]:
    t = t.replace("import argparse, time, pathlib, sys", "import argparse, time, pathlib, sys, json", 1)
old2 = '            set_status(con, rid, "done", res.get("runtime_s")); done += 1'
new2 = ('            set_status(con, rid, "done", res.get("runtime_s"))\n'
        '            (od / "run.json").write_text(json.dumps(res, indent=2)); done += 1')
assert old2 in t, "run_anchors marker not found"; p.write_text(t.replace(old2, new2, 1))

# 3) trainer: reproducible torch seed (ensembles) + periodic checkpoints (val-anchor selection)
p = ROOT/"scripts/train_surrogate.py"; t = p.read_text()
old3 = '    model = UNet3D(base=cfg["base"], dropout=cfg["dropout"]).to(dev)'
new3 = ('    ts = int(cfg.get("torch_seed", 0))\n'
        '    torch.manual_seed(ts); np.random.seed(ts)\n'
        '    print("torch_seed:", ts, "| dropout:", cfg["dropout"])\n'
        + old3)
assert old3 in t, "trainer model marker not found"; t = t.replace(old3, new3, 1)
old4 = '    print("done; best COMPOSITE", best)'
new4 = ('        if (ep + 1) % int(cfg.get("save_every_epochs", 10)) == 0:\n'
        '            torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": ep},\n'
        '                       out / f"ckpt_ep{ep:03d}.pt")\n'
        + old4)
assert old4 in t, "trainer end marker not found"; t = t.replace(old4, new4, 1)
p.write_text(t)

(ROOT/"src/rptdose/_version.py").write_text(
    f"# rptdose v{PV} | src/rptdose/_version.py | file v{PV} | SPDX-License-Identifier: MIT\n"
    f'__version__ = "{PV}"\n')
cl = ROOT/"CHANGELOG.md"
entry = (f"\n## [{PV}] - 2026-12-16\n"
         "- UQ dropout-0.1 model REGRESSED on anchors (hot 1.62->5.54%, bone 6.82->8.49%): dropout blurs\n"
         "  sharp peaks; noisy val COMP misleadingly improved. Pivot UQ to deep ensemble of dropout-0 models.\n"
         "- load_map falls back to seed_result.json (fixes KeyError primaries on anchors); run_anchors writes\n"
         "  run.json; trainer adds torch_seed (ensembles) + periodic checkpoints (val-anchor selection).\n")
txt = cl.read_text() if cl.exists() else "# Changelog\n"
if f"[{PV}]" not in txt: cl.write_text(txt.replace("# Changelog\n", "# Changelog\n"+entry, 1))
print("patched to v0.7.2")