"""Tüm deneyler: ana ızgara (8 denetleyici x 6 senaryo x 10 test tohumu) + S1 sürüklenme büyüklüğü taraması.
Çıktılar: outputs/results_main.csv, results_drift.csv, series_seed0.npz"""
import os, sys, time, pickle
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
import sim
from sim import run_episode, metrics, TS
OUT = os.path.join(os.path.dirname(__file__), "outputs")
KINDS = ["noexo", "pid", "pid_ibw", "pid_lead", "harc", "harc_norls", "harc_h0", "harc_noinv"]
LOADS = {"S4a": 10.0, "S4b": 20.0}
SEEDS = list(range(10)); T_SIM = 12.0; H = 0.10
M = pickle.load(open(os.path.join(OUT, "models.pkl"), "rb"))
SER_KEYS = ["t", "q", "tau_h", "tau_exo", "tau_ref", "tau_pred", "F", "eps", "p", "p_cmd", "pelvis", "clipped"]


def rolling_rmse(o, win=2.0):
    e = (o["tau_exo"] - o["tau_ref"]); t = o["t"]
    return [float(np.sqrt((e[(t >= a) & (t < a + win)] ** 2).mean())) for a in np.arange(0, T_SIM, win)]


def work(job):
    grp, kind, sc, seed, drift = job
    sim.DRIFT = drift if drift is not None else 0.30
    o = run_episode(kind, sc, seed=seed, load=LOADS.get(sc, 0.0), models=M, T=T_SIM, h=H)
    r = metrics(o)
    r.update(group=grp, kind=kind, scenario=sc, seed=seed, drift=sim.DRIFT, rmse_win=";".join(f"{v:.3f}" for v in rolling_rmse(o)))
    if kind.startswith("harc"):                      # tahminci doğruluğu: tau_pred(t) vs tau_ref(t+h)
        s = int(round(H / TS)); m = o["t"][:-s] >= 2.0
        r["pred_rmse"] = float(np.sqrt(((o["tau_pred"][:-s] - o["tau_ref"][s:])[m] ** 2).mean()))
    ser = None
    if grp == "main" and seed == 0 and sc in ("S0", "S1", "S2", "S4b"):
        ser = {k: o[k][::2].astype(np.float32) for k in SER_KEYS}
    return r, ser


def work_k(job):
    return job, work(job)


def main():
    t0 = time.time()
    jobs = [("main", k, sc, s, None) for sc in sim.SCENARIOS for k in KINDS for s in SEEDS]
    jobs += [("drift", k, "S1", s, d) for k in ("pid_lead", "harc", "harc_norls") for d in (0.0, 0.15, 0.30, 0.45, 0.60) for s in SEEDS[:5]]
    # kontrol noktası: biten işler ckpt.pkl içinde saklanır, yeniden başlatmada atlanır
    ck = os.path.join(OUT, "ckpt.pkl")
    done = pickle.load(open(ck, "rb")) if os.path.exists(ck) else {}
    key = lambda j: (j[0], j[1], j[2], j[3], j[4])
    todo = [j for j in jobs if key(j) not in done]
    print("toplam", len(jobs), "kalan", len(todo), flush=True)
    with Pool(int(os.environ.get("NPROC", 2))) as pool:
        for i, (j, (r, s)) in enumerate(pool.imap_unordered(work_k, todo, chunksize=1)):
            done[key(j)] = (r, s)
            if i % 10 == 0:
                pickle.dump(done, open(ck, "wb")); print(i, len(todo), f"{time.time()-t0:.0f}s", flush=True)
    pickle.dump(done, open(ck, "wb"))
    res, ser = [], {}
    for j in jobs:
        r, s = done[key(j)]; res.append(r)
        if s is not None:
            for k, v in s.items(): ser[f"{r['kind']}|{r['scenario']}|{k}"] = v
    df = pd.DataFrame(res).sort_values(["group", "scenario", "kind", "drift", "seed"])
    df[df.group == "main"].drop(columns="group").to_csv(os.path.join(OUT, "results_main.csv"), index=False)
    df[df.group == "drift"].drop(columns="group").to_csv(os.path.join(OUT, "results_drift.csv"), index=False)
    np.savez_compressed(os.path.join(OUT, "series_seed0.npz"), **ser)
    print("bitti", time.time() - t0)


if __name__ == "__main__":
    main()
