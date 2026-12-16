"""HARC-Exo eğitim: (1) ters rezervuar bench ön-eğitimi, (2) tahminci ESN ridge eğitimi.
Eğitim tohumları 100-115 (test tohumları 0-9 ile ayrık), nominal PAM, yük 0 kg, pid_lead kapalı çevrim."""
import os, sys, time, pickle
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
from controllers import Predictor, InverseReservoir
from sim import run_episode
OUT = os.path.join(os.path.dirname(__file__), "outputs")
TRAIN_SEEDS = list(range(100, 116)); T_TRAIN = 14.0


def collect(seed):
    o = run_episode("pid_lead", "S0", seed=seed, T=T_TRAIN, want_feat=True)
    return o["feat"], o["tau_ref"], o["fell"]


def main():
    t0 = time.time()
    inv = InverseReservoir(N=100)
    rm = inv.pretrain(T=120.0, seed=0)
    print(f"ters rezervuar bench RMSE = {rm:.1f} kPa  ({time.time()-t0:.0f} s)", flush=True)
    with Pool(min(16, os.cpu_count())) as pool:
        res = pool.map(collect, TRAIN_SEEDS)
    print("koşular bitti", time.time() - t0, "düşme:", sum(r[2] for r in res), flush=True)
    feats = [r[0] for r in res]; taus = [r[1] for r in res]
    pred = Predictor(N=200); pred.fit(feats, taus)
    with open(os.path.join(OUT, "models.pkl"), "wb") as f:
        pickle.dump({"pred": pred, "inv": inv, "bench_rmse_kpa": rm, "train_seeds": TRAIN_SEEDS}, f)
    print("kaydedildi", time.time() - t0)


if __name__ == "__main__":
    main()
