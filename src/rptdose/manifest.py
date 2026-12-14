# rptdose v0.1.0 | src/rptdose/manifest.py | file v0.1.0 | SPDX-License-Identifier: MIT
"""SQLite run-manifest for session-resumable MC on Kaggle/Colab."""
import sqlite3, argparse, json, time, pathlib

SCHEMA = """CREATE TABLE IF NOT EXISTS runs(
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 phantom_id TEXT, map_id TEXT, isotope TEXT, seed INTEGER, primaries INTEGER,
 status TEXT DEFAULT 'pending', out_dir TEXT, runtime_s REAL,
 created_at REAL, notes TEXT);"""

def connect(path):
    p = pathlib.Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(p)); con.execute(SCHEMA); con.commit(); return con

def add_run(con, phantom_id, map_id, isotope, seed, primaries, out_dir="", notes=""):
    con.execute("INSERT INTO runs(phantom_id,map_id,isotope,seed,primaries,out_dir,created_at,notes)"
                " VALUES(?,?,?,?,?,?,?,?)",
                (phantom_id, map_id, isotope, seed, primaries, out_dir, time.time(), notes))
    con.commit()

def next_pending(con, limit=1):
    cur = con.execute("SELECT id,phantom_id,map_id,isotope,seed,primaries,out_dir FROM runs"
                      " WHERE status='pending' ORDER BY id LIMIT ?", (limit,))
    return cur.fetchall()

def set_status(con, run_id, status, runtime_s=None):
    con.execute("UPDATE runs SET status=?, runtime_s=? WHERE id=?", (status, runtime_s, run_id))
    con.commit()

def main(argv=None):
    ap = argparse.ArgumentParser(description="manifest CLI")
    ap.add_argument("db"); ap.add_argument("cmd", choices=["init", "add", "list", "next"])
    ap.add_argument("--phantom-id", default="p000"); ap.add_argument("--map-id", default="m000")
    ap.add_argument("--isotope", default="Lu177"); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--primaries", type=int, default=10_000_000)
    a = ap.parse_args(argv); con = connect(a.db)
    if a.cmd == "add":
        add_run(con, a.phantom_id, a.map_id, a.isotope, a.seed, a.primaries)
    elif a.cmd == "list":
        for row in con.execute("SELECT id,phantom_id,map_id,isotope,status FROM runs"):
            print(row)
    elif a.cmd == "next":
        print(json.dumps(next_pending(con, 5)))
