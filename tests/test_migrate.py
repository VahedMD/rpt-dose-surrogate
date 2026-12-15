# rptdose v0.2.4 | tests/test_migrate.py | file v0.2.4 | SPDX-License-Identifier: MIT
from rptdose.manifest import connect, add_run, set_status
from rptdose.mc.runner import migrate_from_single
def test_migrate(tmp_path):
    single = tmp_path / "mc.sqlite"; con = connect(single)
    for p in range(4):
        for j in range(2):
            add_run(con, f"p{p:03d}", f"m{j:03d}", "Lu177", 1000 * p + j, 1000)
    rid = con.execute("SELECT id FROM runs WHERE phantom_id='p000' AND map_id='m000'").fetchone()[0]
    set_status(con, rid, "done", 1.0)
    sout = tmp_path / "batch"; (sout / "p000" / "m000").mkdir(parents=True)
    (sout / "p000" / "m000" / "run.json").write_text("{}")
    sdb = tmp_path / "shard0.sqlite"; sout0 = tmp_path / "batch_shard0"
    migrate_from_single(single, sout, sdb, sout0, shard=0, num_shards=2)  # phantoms 0,2
    c = connect(sdb)
    ph = set(r[0] for r in c.execute("SELECT DISTINCT phantom_id FROM runs"))
    assert ph == {"p000", "p002"}
    st = c.execute("SELECT status FROM runs WHERE phantom_id='p000' AND map_id='m000'").fetchone()[0]
    assert st == "done"
    assert (sout0 / "p000" / "m000" / "run.json").exists()
