# scripts/patch_v0_2_8.py | project v0.2.8 | file v0.1.0 | SPDX-License-Identifier: MIT
import os, pathlib
ROOT = pathlib.Path(os.environ.get("RPTDOSE_ROOT",
                 pathlib.Path(__file__).resolve().parents[1] if "__file__" in dir() else pathlib.Path.cwd()))
PV = "0.2.8"
def hdr(p, fv="0.2.8"): return f"# rptdose v{PV} | {p} | file v{fv} | SPDX-License-Identifier: MIT\n"

TEST = hdr("tests/test_shard.py") + r'''from rptdose.manifest import connect, claim_next, requeue_running, set_status
from rptdose.mc.runner import populate
def test_shard_and_claim(tmp_path):
    db = tmp_path / "s.sqlite"
    n0 = populate(db, phantoms=4, k=2, shard=0, num_shards=2)   # phantoms 0,2
    n1 = populate(db, phantoms=4, k=2, shard=1, num_shards=2)   # phantoms 1,3
    assert n0 == 4 and n1 == 4
    con = connect(db)
    assert claim_next(con) is not None                          # running
    assert claim_next(con) is not None                          # running
    assert requeue_running(con) == 2                            # both -> pending
    r2 = claim_next(con)                                        # running
    r3 = claim_next(con)                                        # running
    set_status(con, r2[0], "done", 1.0)                         # r2 done; r3 still running
    assert requeue_running(con) == 1                            # only r3 requeues
'''

def main():
    p = ROOT / "tests/test_shard.py"; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(TEST)
    (ROOT / "src/rptdose/_version.py").write_text(hdr("src/rptdose/_version.py") + f'__version__ = "{PV}"\n')
    cl = ROOT / "CHANGELOG.md"
    entry = (f"\n## [{PV}] - 2026-12-15\n"
             "- Fix test_shard logic: claim two, mark one done, leave one running so requeue_running==1.\n"
             "  (requeue_running was correct; the test never left a running row.) No production change.\n")
    txt = cl.read_text() if cl.exists() else "# Changelog\n"
    if f"[{PV}]" not in txt:
        cl.write_text(txt.replace("# Changelog\n", "# Changelog\n" + entry, 1))
    print(f"patched to v{PV} at {ROOT}")

if __name__ == "__main__":
    main()