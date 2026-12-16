"""Ek deneyler: GP/LSTM öğrenme tabanlı baz çizgiler, S3 ayrıştırma (S3n/S3c), sim-to-sim S5.
Çıktı: outputs/results_ext.csv (grup: ext | split | driftext). Mevcut results_main.csv değişmez."""
import os, sys, time, pickle
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
import sim
from sim import run_episode, metrics, TS
OUT = os.path.join(os.path.dirname(__file__), "outputs")
OLD = ["noexo", "pid", "pid_ibw", "pid_lead", "harc", "harc_norls", "harc_h0", "harc_noinv"]
NEW = ["harc_gp", "harc_lstm", "harc_gpinv", "harc_lstminv"]
LOADS = {"S4a": 10.0, "S4b": 20.0}
SEEDS = list(range(10)); T_SIM = 12.0; H = 0.10
M = pickle.load(open(os.path.join(OUT, "models.pkl"), "rb"))
M.update(pickle.load(open(os.path.join(OUT, "models_bl.pkl"), "rb")))


def work(job):
    grp, kind, sc, seed, drift = job
    sim.DRIFT = drift if drift is not None else 0.30
    o = run_episode(kind, sc, seed=seed, load=LOADS.get(sc, 0.0), models=M, T=T_SIM, h=H)
    r = metrics(o)
    r.update(group=grp, kind=kind, scenario=sc, seed=seed, drift=sim.DRIFT)
    if kind.startswith("harc"):
        s = int(round(H / TS)); m = o["t"][:-s] >= 2.0
        r["pred_rmse"] = float(np.sqrt(((o["tau_pred"][:-s] - o["tau_ref"][s:])[m] ** 2).mean()))
    return r


def work_k(job):
    return job, work(job)


def main():
    t0 = time.time()
    jobs = [("ext", k, sc, s, None) for sc in sim.SCENARIOS for k in NEW for s in SEEDS]
    jobs += [("split", k, sc, s, None) for sc in ("S3n", "S3c", "S5") for k in OLD + NEW for s in SEEDS]
    jobs += [("driftext", k, "S1", s, d) for k in NEW for d in (0.0, 0.15, 0.30, 0.45, 0.60) for s in SEEDS[:5]]
    if os.environ.get("ONLY"):
        jobs = [j for j in jobs if j[2] == os.environ["ONLY"] and j[3] == 0][:int(os.environ.get("NMAX", 99))]
    ck = os.path.join(OUT, "ckpt_ext.pkl")
    done = pickle.load(open(ck, "rb")) if os.path.exists(ck) and not os.environ.get("ONLY") else {}
    todo = [j for j in jobs if j not in done]
    print("toplam", len(jobs), "kalan", len(todo), flush=True)
    with Pool(int(os.environ.get("NPROC", 2))) as pool:
        for i, (j, r) in enumerate(pool.imap_unordered(work_k, todo, chunksize=1)):
            done[j] = r
            if os.environ.get("ONLY"): print(j, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, flush=True)
            elif i % 10 == 0:
                pickle.dump(done, open(ck, "wb")); print(i, len(todo), f"{time.time()-t0:.0f}s", flush=True)
    if os.environ.get("ONLY"): return
    pickle.dump(done, open(ck, "wb"))
    df = pd.DataFrame([done[j] for j in jobs]).sort_values(["group", "scenario", "kind", "drift", "seed"])
    df.to_csv(os.path.join(OUT, "results_ext.csv"), index=False)
    print("bitti", time.time() - t0)


if __name__ == "__main__":
    main()
