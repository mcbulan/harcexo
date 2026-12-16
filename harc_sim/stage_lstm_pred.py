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


class Net(nn.Module):
    def __init__(self, nin, H):
        super().__init__(); self.rnn = nn.LSTM(nin, H, batch_first=True); self.head = nn.Linear(H, 1)

    def forward(self, x):
        h, _ = self.rnn(x); return self.head(h)[..., 0]


def train_lstm_pred(tp, seeds, iters, val_seeds=None, H=HID, win=400, burn=100, bs=64, lr=3e-3, log_every=200):
    js = (0, 1) if tp == 0 else (2, 3)
    Xs = torch.tensor(np.stack([FE[s][:, j] for s in seeds for j in js]), dtype=torch.float32)       # (n,T,NF)
    Ys = torch.tensor(np.stack([TA[s][:, j] / 30.0 for s in seeds for j in js]), dtype=torch.float32)
    net = Net(NF, H); opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    g = torch.Generator().manual_seed(tp)
    hist = []
    for it in range(1, iters + 1):
        ii = torch.randint(0, Xs.shape[0], (bs,), generator=g)
        st = torch.randint(0, T - S_H - win, (bs,), generator=g)
        xb = torch.stack([Xs[i, s:s + win] for i, s in zip(ii, st)])
        yb = torch.stack([Ys[i, s + S_H:s + S_H + win] for i, s in zip(ii, st)])
        loss = ((net(xb)[:, burn:] - yb[:, burn:]) ** 2).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        if val_seeds is not None and (it % log_every == 0 or it == iters):
            with torch.no_grad():
                vs = []
                for s in val_seeds:
                    for j in js:
                        o = net(torch.tensor(FE[s][:, j][None], dtype=torch.float32))[0].numpy() * 30.0
                        vs.append(o[WASH:T - S_H] - TA[s][WASH + S_H:T, j])
                v = float(np.sqrt((np.concatenate(vs) ** 2).mean()))
            hist.append((it, v)); log(f"  LSTM tip{tp} it {it} loss {loss.item():.5f} val {v:.3f} Nm {time.time()-t0:.0f}s")
    return net, hist


def net_to_cell(net):
    r = net.rnn
    return LSTMCell(r.weight_ih_l0.detach().numpy().astype(float), r.weight_hh_l0.detach().numpy().astype(float),
                    (r.bias_ih_l0 + r.bias_hh_l0).detach().numpy().astype(float))


def head_np(net):
    return np.concatenate([net.head.weight.detach().numpy()[0], net.head.bias.detach().numpy()]).astype(float)


TP = int(sys.argv[1]); torch.set_num_threads(4)
net, hist = train_lstm_pred(TP, TR, 1200, VA)
cell_v, head_v = net_to_cell(net), head_np(net)
best_it = min(hist, key=lambda z: z[1])[0]; log("best_it", best_it)
pickle.dump({"tp": TP, "hist": hist, "best_it": best_it, "cell_v": cell_v, "head_v": head_v, "cell": cell_v, "head": head_v, "partial": True}, open(os.path.join(OUT, f"bl_lstm_pred_tp{TP}.pkl"), "wb"))
net, _ = train_lstm_pred(TP, list(range(16)), best_it, None)
pickle.dump({"tp": TP, "hist": hist, "best_it": best_it, "cell_v": cell_v, "head_v": head_v,
             "cell": net_to_cell(net), "head": head_np(net)}, open(os.path.join(OUT, f"bl_lstm_pred_tp{TP}.pkl"), "wb")); log("TAMAM lstm_pred", TP, time.time() - t0)
