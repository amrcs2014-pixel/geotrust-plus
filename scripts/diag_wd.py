"""Watchdog diagnostic (revision 2): honest flags in long dense missions under different flag rules.
Usage: PYTHONPATH=. python scripts/diag_wd.py --seeds 3 --workers 3
Writes eval/results/diag_wd.parquet."""
import argparse
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from geotrust.calib import load
from geotrust.runner import run
from scripts.run_grid import MAIN, ZHOU_MAIN

WD2 = dict(wd_win=2.0, wd_hold=30.0, wd_z=3.5, wd_robust=True)    # first revision setting; variants override it

VARIANTS = {"h30": {}, "h0": dict(wd_hold=0.1), "h5": dict(wd_hold=5.0), "k2": dict(wd_k=2), "k3": dict(wd_k=3),
            "z45": dict(wd_z=4.5), "z5": dict(wd_z=5.0), "h10": dict(wd_hold=10.0),
            "z45h10": dict(wd_z=4.5, wd_hold=10.0), "z45h5": dict(wd_z=4.5, wd_hold=5.0), "z45k2": dict(wd_z=4.5, wd_k=2),
            "z5h10": dict(wd_z=5.0, wd_hold=10.0)}
SCEN = {"dense_mission": MAIN.with_(qmin="all", obs="ru", rounds=600, mobility="rpgm", group_r=1.15, traffic="gcs",
                                    **WD2),
        "dense_main": MAIN.with_(qmin="all", obs="ru", rounds=600, **WD2),
        "dense_grey": MAIN.with_(qmin="all", obs="ru", rounds=600, q_drop=0.5, att_frac=0.2, **WD2)}


def job(a):
    sc, var, seed, methods = a
    cfg = SCEN[sc].with_(**VARIANTS[var], seed=seed)
    rows = run(cfg, load()[cfg.key()], methods=methods)
    for r in rows:
        r.update(scen=sc, var=var)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed0", type=int, default=100)      # tuning seeds, disjoint from the campaigns (0-29)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--vars", default=",".join(VARIANTS))
    ap.add_argument("--scen", default="dense_mission")
    ap.add_argument("--methods", default="OLSR-W")
    ap.add_argument("--out", default="eval/results/diag_wd.parquet")
    a = ap.parse_args()
    jobs = [(sc, v, s, tuple(a.methods.split(","))) for sc in a.scen.split(",") for v in a.vars.split(",")
            for s in range(a.seed0, a.seed0 + a.seeds)]
    out = []
    with ProcessPoolExecutor(a.workers) as ex:
        for rows in ex.map(job, jobs):
            out += rows
            print("done", rows[0]["scen"], rows[0]["var"], flush=True)
    d = pd.DataFrame(out)
    d.to_parquet(a.out)
    for w, lo, hi in (("early", 10, 40), ("steady", 200, 600)):
        x = d[(d["round"] >= lo) & (d["round"] < hi)]
        print(w)
        print(x.groupby(["scen", "var", "method"])[["pdr", "fex_wd", "tpr_wd"]].mean().round(4))
