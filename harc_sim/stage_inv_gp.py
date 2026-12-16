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
import torch
# ------------------------------------------------------------------ 3) Ters model: bench verisi
log("== Ters model (bench) ==")
P = PAMParams(); d = 20  # InverseReservoir varsayılan gecikme
Fm, pm, ea, pc, ns = bench_data(P, 120.0, 0)
Fv, pv, eav, pcv, nsv = bench_data(P, 60.0, 5)         # doğrulama bench (farklı tohum)
vec = InverseReservoir.vec


def inv_seq(Fm, pm, ea, pc, ns):
    """(8,K,5) v, (8,K) p0, (8,K) hedef; K=ns-d"""
    K = ns - d; V = np.stack([vec(Fm[d:d + K, i], Fm[:K, i], pm[:K, i], ea[:K, i]) for i in range(8)])
    p0 = np.stack([ch_inverse(V[i, :, 0] * 500, V[i, :, 3] * 0.25, P) / 400 for i in range(8)])
    Y = np.stack([pc[:K, i] / 400 for i in range(8)]); return V, p0, Y


V, P0, Y = inv_seq(Fm, pm, ea, pc, ns); Vv, P0v, Yv = inv_seq(Fv, pv, eav, pcv, nsv)
# ESN ters rezervuar doğrulama RMSE (karşılaştırma): mevcut modelden
M0 = pickle.load(open(os.path.join(OUT, "models.pkl"), "rb")); inv0 = M0["inv"]
X = np.zeros((8, inv0.esn.N)); res = []
for k in range(Vv.shape[1]):
    X = inv0.esn.step(X, Vv[:, k]); 
    if k > 200: res.append(inv0.phi(X, Vv[:, k], P) @ inv0.w0 - Yv[:, k])
rep["inv_val_rmse_esn_kPa"] = float(np.sqrt((np.concatenate(res) ** 2).mean()) * 400); log("ESN ters val", rep["inv_val_rmse_esn_kPa"], "kPa  (bench eğitim:", M0["bench_rmse_kpa"], ")")


# ------------------------------------------------------------------ 4) GP ters
log("== GP ters ==")
K_ = GPInverse.INV_LAGS


def gpinv_xy(V, P0, Y, start=200):
    Xs, ys = [], []
    for i in range(8):
        K = V.shape[1]; cols = [V[i], P0[i][:, None]]
        for l in K_:
            idx = np.maximum(np.arange(K) - l, 0); cols.append(V[i][idx][:, [1, 2, 3]])
        Xs.append(np.hstack(cols)[start:]); ys.append(Y[i][start:])
    return np.vstack(Xs), np.concatenate(ys)


Xg, yg = gpinv_xy(V, P0, Y); Xgv, ygv = gpinv_xy(Vv, P0v, Yv)
bestg = None
for M in (300, 600):
    g, info = fit_sparse_gp(Xg, yg, M=M, seed=3); v = float(np.sqrt(((np.clip(g.predict(Xgv), 0, 1.05) - ygv) ** 2).mean()) * 400)
    log("GP ters M", M, "val RMSE", v, "kPa", info); rep[f"inv_val_rmse_gp_M{M}_kPa"] = v
    if bestg is None or v < bestg[0]: bestg = (v, M, g, info)
rep["gp_inv_M"] = bestg[1]; rep["gp_inv_info"] = bestg[3]
# son model: tüm bench verisi (eğitim) ile aynı M
g_fin, _ = fit_sparse_gp(Xg, yg, M=bestg[1], seed=3); gp_inv = GPInverse(g_fin)
pickle.dump({"inv_gp": gp_inv, "rep": rep}, open(os.path.join(OUT, "bl_inv_gp.pkl"), "wb")); log("TAMAM inv_gp", time.time() - t0)
