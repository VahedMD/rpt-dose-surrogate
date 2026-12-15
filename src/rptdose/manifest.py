# rptdose v0.2.5 | src/rptdose/manifest.py | file v0.2.5 | SPDX-License-Identifier: MIT
"""SQLite run-manifest: atomic claim_next + requeue_running for parallel/resume."""
import sqlite3, argparse, json, time, pathlib
SCHEMA = """CREATE TABLE IF NOT EXISTS runs(
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 phantom_id TEXT, map_id TEXT, isotope TEXT, seed INTEGER, primaries INTEGER,
 status TEXT DEFAULT 'pending', out_dir TEXT, runtime_s REAL,
 created_at REAL, notes TEXT);"""

def connect(path):
    p = pathlib.Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(p), timeout=30); con.execute(SCHEMA); con.commit(); return con

def add_run(con, phantom_id, map_id, isotope, seed, primaries, out_dir="", notes=""):
    con.execute("INSERT INTO runs(phantom_id,map_id,isotope,seed,primaries,out_dir,created_at,notes)"
                " VALUES(?,?,?,?,?,?,?,?)",
                (phantom_id, map_id, isotope, seed, primaries, out_dir, time.time(), notes))
    con.commit()

def next_pending(con, limit=1):
    return con.execute("SELECT id,phantom_id,map_id,isotope,seed,primaries,out_dir FROM runs"
                       " WHERE status='pending' ORDER BY id LIMIT ?", (limit,)).fetchall()

def claim_next(con):
    con.execute("BEGIN IMMEDIATE")
    row = con.execute("SELECT id,phantom_id,map_id,isotope,seed,primaries,out_dir FROM runs"
                      " WHERE status='pending' ORDER BY id LIMIT 1").fetchone()
    if row is None:
        con.commit(); return None
    con.execute("UPDATE runs SET status='running' WHERE id=?", (row[0],))
    con.commit(); return row

def requeue_running(con):
    cur = con.execute("UPDATE runs SET status='pending' WHERE status='running'")
    con.commit(); return cur.rowcount

def set_status(con, run_id, status, runtime_s=None):
    con.execute("UPDATE runs SET status=?, runtime_s=? WHERE id=?", (status, runtime_s, run_id))
    con.commit()

def main(argv=None):
    ap = argparse.ArgumentParser(description="manifest CLI")
    ap.add_argument("db"); ap.add_argument("cmd", choices=["init", "add", "list", "next", "requeue"])
    ap.add_argument("--phantom-id", default="p000"); ap.add_argument("--map-id", default="m000")
    ap.add_argument("--isotope", default="Lu177"); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--primaries", type=int, default=2_000_000)
    a = ap.parse_args(argv); con = connect(a.db)
    if a.cmd == "add": add_run(con, a.phantom_id, a.map_id, a.isotope, a.seed, a.primaries)
    elif a.cmd == "list":
        for r in con.execute("SELECT id,phantom_id,map_id,isotope,status FROM runs"): print(r)
    elif a.cmd == "next": print(json.dumps(next_pending(con, 5)))
    elif a.cmd == "requeue": print("requeued", requeue_running(con))
