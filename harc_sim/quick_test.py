import pickle, sys, time
import numpy as np
import sim
from sim import run_episode, metrics
M = pickle.load(open("outputs/models.pkl","rb"))
for sc in ["S0","S3","S3n","S3c","S5"]:
    for kind in ["harc","pid_lead"]:
        t=time.time(); o=run_episode(kind, sc, seed=0, models=M, T=12.0, h=0.10); r=metrics(o)
        print(sc, kind, round(r["rmse_tau"],4), "fell", r.get("fell"), f"{time.time()-t:.0f}s", flush=True)
