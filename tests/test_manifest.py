# rptdose v0.1.0 | tests/test_manifest.py | file v0.1.0 | SPDX-License-Identifier: MIT
from rptdose.manifest import connect, add_run, next_pending, set_status
def test_manifest(tmp_path):
    con = connect(tmp_path / "m.sqlite")
    add_run(con, "p0", "m0", "Lu177", 1, 1000)
    rows = next_pending(con, 1)
    assert len(rows) == 1
    set_status(con, rows[0][0], "done", 1.2)
    assert next_pending(con, 1) == []
