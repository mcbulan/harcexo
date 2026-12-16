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
# ------------------------------------------------------------------ 2) LSTM tahminci
import torch, torch.nn as nn
torch.set_num_threads(16); torch.manual_seed(0)


torch.set_num_threads(4)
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


class InvNet(nn.Module):
    def __init__(self, H):
        super().__init__(); self.rnn = nn.LSTM(5, H, batch_first=True); self.head = nn.Linear(H + 5 + 1, 1)

    def forward(self, v, p0):
        h, _ = self.rnn(v); return self.head(torch.cat([h, v, p0[..., None]], -1))[..., 0]


def train_lstm_inv(iters, with_val, H=HID, win=400, burn=100, bs=64, lr=3e-3, log_every=200):
    Vt = torch.tensor(V, dtype=torch.float32); P0t = torch.tensor(P0, dtype=torch.float32); Yt = torch.tensor(Y, dtype=torch.float32)
    net = InvNet(H); opt = torch.optim.Adam(net.parameters(), lr=lr); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    g = torch.Generator().manual_seed(7); K = V.shape[1]; hist = []
    for it in range(1, iters + 1):
        ii = torch.randint(0, 8, (bs,), generator=g); st = torch.randint(0, K - win, (bs,), generator=g)
        vb = torch.stack([Vt[i, s:s + win] for i, s in zip(ii, st)]); pb = torch.stack([P0t[i, s:s + win] for i, s in zip(ii, st)])
        yb = torch.stack([Yt[i, s:s + win] for i, s in zip(ii, st)])
        loss = ((net(vb, pb)[:, burn:] - yb[:, burn:]) ** 2).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        if with_val and (it % log_every == 0 or it == iters):
            with torch.no_grad():
                o = net(torch.tensor(Vv, dtype=torch.float32), torch.tensor(P0v, dtype=torch.float32)).numpy()
            v = float(np.sqrt(((o[:, 200:] - Yv[:, 200:]) ** 2).mean()) * 400); hist.append((it, v))
            log(f"  LSTM-inv it {it} loss {loss.item():.6f} val {v:.2f} kPa {time.time()-t0:.0f}s")
    return net, hist


def inv_from_net(net):
    r = net.rnn; cell = LSTMCell(r.weight_ih_l0.detach().numpy().astype(float), r.weight_hh_l0.detach().numpy().astype(float),
                                 (r.bias_ih_l0 + r.bias_hh_l0).detach().numpy().astype(float))
    w = net.head.weight.detach().numpy()[0].astype(float); b = float(net.head.bias.detach().numpy()[0])
    return LSTMInverse(cell, np.concatenate([w[:HID], w[HID:HID + 5], [w[HID + 5]], [b]]))   # phi=[h,v,p0,1]


log("== LSTM ters ==")
net, hist = train_lstm_inv(1200, True)
best_it_inv = min(hist, key=lambda z: z[1])[0]; rep["lstm_inv_best_it"] = best_it_inv; rep["inv_val_rmse_lstm_kPa"] = min(z[1] for z in hist)
# NumPy çıkarım doğrulaması (torch ile tutarlı mı)
inv_chk = inv_from_net(net); X = np.zeros((8, 2 * HID)); res = []
for k in range(Vv.shape[1]):
    X = inv_chk.esn.step(X, Vv[:, k])
    if k > 200: res.append(np.clip(inv_chk.phi(X, Vv[:, k], P) @ inv_chk.w0, 0, 1.05) - Yv[:, k])
rep["inv_val_rmse_lstm_numpy_kPa"] = float(np.sqrt((np.concatenate(res) ** 2).mean()) * 400); log("LSTM ters NumPy val", rep["inv_val_rmse_lstm_numpy_kPa"])
pickle.dump({"inv_lstm": inv_chk, "rep": rep, "partial": True}, open(os.path.join(OUT, "bl_inv_lstm.pkl"), "wb"))
net, _ = train_lstm_inv(best_it_inv, False); lstm_inv = inv_from_net(net)

pickle.dump({"inv_lstm": lstm_inv, "rep": rep}, open(os.path.join(OUT, "bl_inv_lstm.pkl"), "wb")); log("TAMAM inv_lstm", time.time() - t0)
