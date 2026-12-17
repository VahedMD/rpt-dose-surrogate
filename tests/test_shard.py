# rptdose v0.2.8 | tests/test_shard.py | file v0.2.8 | SPDX-License-Identifier: MIT
from rptdose.manifest import connect, claim_next, requeue_running, set_status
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
