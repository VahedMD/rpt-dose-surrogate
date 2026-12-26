# scripts/run_shift_anchors2.py | v0.9.0 | SPDX-License-Identifier: MIT
"""MC anchors for arbitrary perturbations -> error-conditional OOD ground truth.
map id = <kindcode>000 (e.g. lung_colder->lc000). Reuses stress_activity(pid,"s000")."""
import argparse, time, pathlib, sys, json
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from rptdose.manifest import connect, add_run, claim_next, requeue_running, set_status
from rptdose.mc.stress import stress_activity
from rptdose.mc.gate_seed import run as run_map
from rptdose.data.io import write_mhd

CODE={"lung_colder":"lc","bone_hotter":"bh","metal":"mt","act_uniform":"au","act_air":"aa",
      "act_multi":"am","shuffle":"sh","density_mild":"dm","act_shift":"as","act_sparse":"sp"}
def pert(hu,act,kind,roll=3):
    h=hu.copy(); a=act.copy()
    if kind=="lung_colder": h[h<-500]=-950
    elif kind=="bone_hotter": h[h>300]=2500
    elif kind=="metal": h[:,:,30:34]=3000
    elif kind=="act_uniform": a=np.ones_like(a)
    elif kind=="act_air": a=(hu<-900).astype(np.float32)+1e-3
    elif kind=="act_multi":
        a=np.full_like(a,0.05); r=np.random.default_rng(7)
        zz,yy,xx=np.mgrid[0:a.shape[0],0:a.shape[1],0:a.shape[2]]
        for _ in range(12):
            c=r.integers(4,a.shape[0]-4,size=3)
            a+=np.exp(-((xx-c[0])**2+(yy-c[1])**2+(zz-c[2])**2)/(2*1.5**2))
    elif kind=="shuffle": h=np.roll(hu,17,axis=2)
    elif kind=="density_mild": h=np.clip(hu*1.08,-1000,3000)
    elif kind=="act_shift": a=np.roll(act,roll,axis=0)
    elif kind=="act_sparse": a=np.full_like(a,0.05); a[30:34,30:34,30:34]=1.0
    return h,a

ap=argparse.ArgumentParser()
ap.add_argument("--out",default="outputs/anchors_shift2"); ap.add_argument("--phantoms",required=True)
ap.add_argument("--kinds",default=",".join(CODE)); ap.add_argument("--roll",type=int,default=3)
ap.add_argument("--primaries",type=int,default=50_000_000)
ap.add_argument("--shard",type=int,default=0); ap.add_argument("--num-shards",type=int,default=1)
ap.add_argument("--threads",type=int,default=4); ap.add_argument("--budget-h",type=float,default=10.0)
ap.add_argument("--n",type=int,default=64); ap.add_argument("--vox",type=float,default=3.0)
a=ap.parse_args()
pl=[s.strip() for s in a.phantoms.split(",") if s.strip()]
kinds=[s.strip() for s in a.kinds.split(",") if s.strip()]
jobs=[(p,k) for p in pl for k in kinds]
mine=[j for i,j in enumerate(jobs) if i%a.num_shards==a.shard]
root=pathlib.Path(a.out); root.mkdir(parents=True,exist_ok=True)
con=connect(root/"anchors.sqlite")
for pid,kind in mine:
    mid=CODE[kind]+"000"
    if not con.execute("SELECT 1 FROM runs WHERE phantom_id=? AND map_id=?",(pid,mid)).fetchone():
        add_run(con,pid,mid,"Lu177",seed=960000+int(pid[1:])*10+list(CODE).index(kind),
                primaries=a.primaries,notes=f"stress;{kind}")
requeue_running(con); con.commit(); t0=time.time()
while time.time()-t0<a.budget_h*3600:
    row=claim_next(con)
    if row is None: break
    rid,pid,mid,iso,seed,prim,_=row
    kind=[k for k,c in CODE.items() if c==mid[:2]][0]
    od=root/"maps"/pid/mid; od.mkdir(parents=True,exist_ok=True)
    act,hu=stress_activity(pid,"s000",a.n,a.vox); h,aa=pert(hu,act,kind,a.roll)
    write_mhd(od/"phantom.mhd",h,[a.vox]*3); write_mhd(od/"activity.mhd",aa,[a.vox]*3)
    try:
        res=run_map(out=str(od),primaries=prim,threads=a.threads,seed=seed,n=a.n,vox_mm=a.vox,
                    hu_path=str(od/"phantom.mhd"),act_path=str(od/"activity.mhd"))
        set_status(con,rid,"done",res.get("runtime_s"))
        (od/"run.json").write_text(json.dumps(res,indent=2)); print(pid,mid,"done")
    except Exception as e:
        set_status(con,rid,"failed"); print(pid,mid,"FAILED",e)