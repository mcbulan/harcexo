"""Duyarlılık analizi (S0 üzerinde): (1) gerçek PAM parametrelerinin sabit çarpanları (denetleyici nominali bilir),
(2) HARC-Exo tasarım hiperparametreleri (tek seferde bir tane). Çıktı: outputs/results_sens.csv"""
import os, sys, time, pickle
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim, controllers
from controllers import Predictor, InverseReservoir, ESN, Learner, NF
from sim import run_episode, metrics
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
M0 = pickle.load(open(os.path.join(OUT, "models.pkl"), "rb"))
SEEDS = list(range(10)); T_SIM = 12.0; H = 0.10
LEVELS = {"Td": [0.5, 0.75, 1.25, 1.5, 2.0], "tau": [0.5, 0.75, 1.25, 1.5, 2.0],
          "A": [0.5, 0.75, 1.25, 1.5], "beta": [0.5, 0.75, 1.25, 1.5], "gamma": [0.5, 0.75, 1.25, 1.5], "kF": [0.5, 0.75, 1.25, 1.5]}
KINDS = ["harc", "pid_lead"]
# hiperparametre varyantları: ad -> (tür, değer)
HYP = {"ref_refit": ("pred", dict(N=200, rho=0.95, lam=1e-2)),
       "pred_N100": ("pred", dict(N=100, rho=0.95, lam=1e-2)), "pred_N400": ("pred", dict(N=400, rho=0.95, lam=1e-2)),
       "pred_rho0.80": ("pred", dict(N=200, rho=0.80, lam=1e-2)), "pred_rho0.99": ("pred", dict(N=200, rho=0.99, lam=1e-2)),
       "pred_lam1e-3": ("pred", dict(N=200, rho=0.95, lam=1e-3)), "pred_lam1e-1": ("pred", dict(N=200, rho=0.95, lam=1e-1)),
       "inv_N50": ("inv", dict(N=50)), "inv_N200": ("inv", dict(N=200)),
       "rls_trust_x0.5": ("rls", dict(th0_max=0.075, th1_max=0.15, dp_max=30.0)), "rls_trust_x2": ("rls", dict(th0_max=0.30, th1_max=0.60, dp_max=120.0)),
       "rls_forget0.999": ("rls", dict(lam_f=0.999)), "rls_forget0.99995": ("rls", dict(lam_f=0.99995))}
VAR = {}


def build_variants():
    d = np.load(os.path.join(OUT, "train_data.npz")); feats = [f for f in d["feats"]]; taus = [t for t in d["taus"]]
    for name, (typ, kw) in HYP.items():
        t0 = time.time(); M = dict(M0)
        if typ == "pred":
            p = Predictor(N=kw["N"], seed=1)
            if kw["rho"] != 0.95: p.esn = ESN(NF, kw["N"], rho=kw["rho"], alpha=0.15, seed=1)
            p.fit(feats, taus, lam=kw["lam"]); M["pred"] = p
        elif typ == "inv":
            inv = InverseReservoir(N=kw["N"]); inv.pretrain(T=120.0, seed=0); M["inv"] = inv
        VAR[name] = (M, kw if typ == "rls" else {})
        print("varyant", name, f"{time.time()-t0:.0f}s", flush=True)


def work(job):
    grp, kind, param, lev, seed = job
    orig = controllers.Learner
    if grp == "pam":
        sim.SENS = {param: lev}; M = M0
    else:
        sim.SENS = {}; M, rk = VAR[param]
        if rk:
            class L2(Learner):
                def __init__(s, inv, P=None, rls=True, **kw): super().__init__(inv, P, rls, **{**rk, **kw})
            controllers.Learner = L2
    o = run_episode(kind, "S0", seed=seed, models=M, T=T_SIM, h=H)
    controllers.Learner = orig
    r = metrics(o); r.update(group=grp, kind=kind, param=param, level=lev, seed=seed)
    return job, r


def main():
    t0 = time.time(); build_variants()
    jobs = [("pam", k, p, f, s) for p, fs in LEVELS.items() for f in fs for k in KINDS for s in SEEDS]
    jobs += [("hyp", "harc", n, 0.0, s) for n in HYP for s in SEEDS]
    print("toplam", len(jobs), flush=True)
    import json
    CK = os.path.join(OUT, "sens_ckpt.jsonl"); res = []; done = set()
    if os.path.exists(CK):
        for ln in open(CK):
            try: r = json.loads(ln); res.append(r); done.add((r["group"], r["kind"], r["param"], float(r["level"]), int(r["seed"])))
            except Exception: pass
    jobs = [j for j in jobs if (j[0], j[1], j[2], float(j[3]), int(j[4])) not in done]
    print("kalan", len(jobs), "tamam", len(done), flush=True)
    with Pool(int(os.environ.get("NPROC", 40))) as pool, open(CK, "a") as fh:
        for i, (j, r) in enumerate(pool.imap_unordered(work, jobs, chunksize=1)):
            res.append(r); fh.write(json.dumps(r, default=float) + "\n"); fh.flush()
            if i % 20 == 0: print(i, len(jobs), f"{time.time()-t0:.0f}s", flush=True)
    pd.DataFrame(res).sort_values(["group", "param", "level", "kind", "seed"]).to_csv(os.path.join(OUT, "results_sens.csv"), index=False)
    print("bitti", time.time() - t0)


if __name__ == "__main__":
    main()
