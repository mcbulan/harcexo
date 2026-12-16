"""GP ve LSTM baz çizgilerinin eğitimi. Hiperparametre/epok seçimi YALNIZCA eğitim tohumlarından ayrılan
doğrulama kümesinde (tohum 112-115; test tohumları 0-9 kullanılmaz). Sonra tüm eğitim verisiyle yeniden uydurulur.
Çıktı: outputs/models_bl.pkl (yalnızca NumPy dizileri), outputs/baseline_train_report.json"""
import os, sys, time, pickle, json
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8"); os.environ.setdefault("OMP_NUM_THREADS", "8")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *
from controllers import NF, Predictor, InverseReservoir, H_LIST
from baselines import *
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
S_H = int(round(0.10 / TS)); WASH = 400
HID = 64
rep = {}


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ veri
D = np.load(os.path.join(OUT, "train_data.npz")); FE, TA = D["feats"], D["taus"]   # (16,T,4,NF), (16,T,4)
TR, VA = list(range(12)), list(range(12, 16))
T = FE.shape[1]


def pred_inputs(F, j):
    """GP girdisi (T,26): anlık özellikler + gecikmeli [q,qd,emg+,emg-] (başta ilk örnekle doldurulur)."""
    X = F[:, j]; cols = [X]
    for l in LAGS:
        idx = np.maximum(np.arange(T) - l, 0); cols.append(X[idx][:, LAG_IDX])
    return np.hstack(cols)


def gp_xy(seeds, js):
    X, y = [], []
    for s in seeds:
        for j in js:
            Xi = pred_inputs(FE[s], j); X.append(Xi[WASH:T - S_H]); y.append(TA[s][WASH + S_H:T, j] / 30.0)
    return np.vstack(X), np.concatenate(y)


# ------------------------------------------------------------------ 1) GP tahminci
def fit_gp_pred(seeds, M):
    gps, info = [], []
    for js in ((0, 1), (2, 3)):
        X, y = gp_xy(seeds, js); g, i = fit_sparse_gp(X, y, M=M, seed=1); gps.append(g); info.append(i)
    return GPPredictor(gps), info


def eval_pred(pred_step_fn, seeds):
    """Açık çevrim doğrulama: tam diziyi sıfır durumdan çalıştır; RMSE [Nm] (k>=WASH)."""
    err = []
    for s in seeds:
        out = pred_step_fn(FE[s])                      # (T,4) Nm
        e = out[WASH:T - S_H] - TA[s][WASH + S_H:T]; err.append(e)
    e = np.vstack(err); return float(np.sqrt((e ** 2).mean()))


def run_gp(p, F):
    p.reset(); return np.array([p.step(F[k], 0.1) for k in range(T)])


t0 = time.time()
log("== ESN tahminci (12 tohumla uydur, 4'te doğrula; karşılaştırma için) ==")
esn = Predictor(N=200); esn.fit([FE[s] for s in TR], [TA[s] for s in TR])
def run_esn(F):
    esn.reset(); return np.array([esn.step(F[k], 0.10) for k in range(T)])
rep["val_rmse_esn_Nm"] = eval_pred(run_esn, VA); log("ESN val RMSE", rep["val_rmse_esn_Nm"], f"{time.time()-t0:.0f}s")

log("== GP tahminci ==")
best = None
for M in (600,):
    gp, info = fit_gp_pred(TR, M); v = eval_pred(lambda F: run_gp(gp, F), VA)
    log("GP M", M, "val RMSE", v, info, f"{time.time()-t0:.0f}s"); rep[f"val_rmse_gp_M{M}_Nm"] = v
    if best is None or v < best[0]: best = (v, M)
rep["gp_pred_M"] = best[1]
gp_pred, info = fit_gp_pred(list(range(16)), best[1]); rep["gp_pred_info"] = info

rep["val_rmse_esn_Nm"] = rep.get("val_rmse_esn_Nm")
pickle.dump({"pred_gp": gp_pred, "rep": rep}, open(os.path.join(OUT, "bl_gp_pred.pkl"), "wb")); log("TAMAM gp_pred", time.time() - t0)
