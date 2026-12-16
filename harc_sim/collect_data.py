"""GP/LSTM baz çizgileri için eğitim verisi: ESN tahminci ile AYNI koşular (pid_lead, S0, eğitim tohumları 100-115)."""
import os, sys, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import collect, TRAIN_SEEDS
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")

if __name__ == "__main__":
    t0 = time.time()
    with Pool(16) as pool:
        res = pool.map(collect, TRAIN_SEEDS)
    n = min(len(r[0]) for r in res)
    feats = np.stack([r[0][:n] for r in res]); taus = np.stack([r[1][:n] for r in res])
    np.savez_compressed(os.path.join(OUT, "train_data.npz"), feats=feats, taus=taus, seeds=np.array(TRAIN_SEEDS))
    print("feats", feats.shape, "taus", taus.shape, "düşme", sum(r[2] for r in res), f"{time.time()-t0:.0f}s")
