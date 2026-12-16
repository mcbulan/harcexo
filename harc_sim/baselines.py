"""Öğrenme tabanlı baz çizgiler (GP, LSTM): ESN bileşenleriyle AYNI arayüz ve AYNI eğitim verisi.
Çıkarım yalnızca NumPy ile yapılır (eğitim PyTorch/scikit-learn ile, train_baselines.py).
  - GPPredictor / LSTMPredictor : tau_ref(t+h) tahmincisi (ESN Predictor yerine)
  - GPInverse / LSTMInverse     : histerezis-farkında ters model (ters rezervuar yerine); Learner (RLS) arayüzü korunur"""
import numpy as np
from config import *
from controllers import NF, ESN, ridge
from pam import ch_inverse, PAMParams

LAG_IDX = [0, 1, 12, 13]          # q, qd, emg+, emg- (GP tahminci gecikmeli girdileri)
LAGS = [10, 20]                   # 50 ms, 100 ms


def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))


# ------------------------------------------------------------------ seyrek GP (projeksiyon süreci / DTC ortalaması)
class SparseGP:
    """ARD-RBF çekirdek; ortalama: k(x,Z) @ alpha. Hiperparametreler eğitimde (sklearn) bulunur."""

    def __init__(self, Z, ls, sf2, alpha, ymean=0.0, xmu=None, xsd=None):
        self.Z, self.ls, self.sf2, self.alpha, self.ymean = Z, ls, sf2, alpha, ymean
        self.xmu, self.xsd = xmu, xsd
        self.Zs = Z / ls

    def kern(self, X):
        Xs = X / self.ls
        d2 = (Xs ** 2).sum(1)[:, None] + (self.Zs ** 2).sum(1)[None, :] - 2 * Xs @ self.Zs.T
        return self.sf2 * np.exp(-0.5 * np.maximum(d2, 0.0))

    def predict(self, X):
        X = (X - self.xmu) / self.xsd
        return self.kern(X) @ self.alpha + self.ymean

    @property
    def macs(self):
        M, d = self.Z.shape
        return M * (d + 2)


def fit_sparse_gp(X, y, M=400, n_hyp=1500, seed=0, noise0=0.05, kmeans_iter=8):
    """X (n,d) y (n,). Hiperparametre: sklearn GPR (ARD-RBF + White) alt örneklemde; sonra tüm veriyle DTC ortalaması."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, WhiteKernel
    rng = np.random.default_rng(seed)
    xmu, xsd = X.mean(0), X.std(0) + 1e-6
    Xn = (X - xmu) / xsd; ym = float(y.mean()); yc = y - ym
    sub = rng.choice(len(Xn), min(n_hyp, len(Xn)), replace=False)
    k = C(float(yc.var()), (1e-4, 1e2)) * RBF(np.full(X.shape[1], 3.0), (0.3, 50.0)) + WhiteKernel(noise0 ** 2, (1e-6, 1.0))
    gp = GaussianProcessRegressor(k, normalize_y=False, n_restarts_optimizer=0, random_state=seed)
    gp.fit(Xn[sub], yc[sub])
    kk = gp.kernel_
    sf2 = float(kk.k1.k1.constant_value); ls = np.asarray(kk.k1.k2.length_scale, float); sn2 = float(kk.k2.noise_level)
    # indükleme noktaları: k-means (birkaç Lloyd adımı, ölçekli uzayda)
    Z = Xn[rng.choice(len(Xn), M, replace=False)].copy()
    for _ in range(kmeans_iter):
        lab = np.empty(len(Xn), int); zs = Z / ls
        for a in range(0, len(Xn), 20000):
            xs = Xn[a:a + 20000] / ls
            lab[a:a + 20000] = np.argmin((xs ** 2).sum(1)[:, None] + (zs ** 2).sum(1)[None] - 2 * xs @ zs.T, 1)
        for m in range(M):
            s_ = lab == m
            if s_.any(): Z[m] = Xn[s_].mean(0)
    g = SparseGP(Z, ls, sf2, None, ym, np.zeros(X.shape[1]), np.ones(X.shape[1]))
    Kmm = g.kern(Z) + 1e-6 * sf2 * np.eye(M)
    Kmn_Knm = np.zeros((M, M)); Kmn_y = np.zeros(M)
    for a in range(0, len(Xn), 20000):
        Kb = g.kern(Xn[a:a + 20000]); Kmn_Knm += Kb.T @ Kb; Kmn_y += Kb.T @ yc[a:a + 20000]
    Sig = sn2 * Kmm + Kmn_Knm
    alpha = np.linalg.solve(Sig + 1e-8 * np.trace(Sig) / M * np.eye(M), Kmn_y)
    return SparseGP(Z, ls, sf2, alpha, ym, xmu, xsd), dict(sf2=sf2, sn2=sn2, ls_min=float(ls.min()), ls_max=float(ls.max()))


# ------------------------------------------------------------------ GP tahminci (NARX)
class GPPredictor:
    """Eklem tipi başına (kalça/diz) seyrek GP; girdi: anlık 18 özellik + gecikmeli [q,qd,emg+,emg-] (50/100 ms)."""

    def __init__(self, gps):
        self.gp = gps; self.hist = None

    def reset(self):
        self.hist = []

    @staticmethod
    def make_input(cur, past):
        return np.concatenate([cur] + [past[l][LAG_IDX] for l in LAGS])

    def step(self, feat, h):
        self.hist.append(feat.copy()); mx = max(LAGS)
        if len(self.hist) > mx + 1: self.hist.pop(0)
        out = np.empty(4)
        for j in range(4):
            past = {l: (self.hist[-1 - l][j] if len(self.hist) > l else self.hist[0][j]) for l in LAGS}
            x = self.make_input(feat[j], past)[None]
            out[j] = self.gp[0 if j < 2 else 1].predict(x)[0]
        return out * 30.0

    @property
    def macs(self): return 4 * self.gp[0].macs


# ------------------------------------------------------------------ LSTM (NumPy çıkarımı)
class LSTMCell:
    def __init__(self, Wx, Wh, b):
        self.Wx, self.Wh, self.b = Wx, Wh, b; self.H = Wh.shape[1]

    def step(self, h, c, x):
        z = x @ self.Wx.T + h @ self.Wh.T + self.b; H = self.H
        i, f, g, o = sigmoid(z[:, :H]), sigmoid(z[:, H:2 * H]), np.tanh(z[:, 2 * H:3 * H]), sigmoid(z[:, 3 * H:])
        c = f * c + i * g; h = o * np.tanh(c)
        return h, c


class LSTMPredictor:
    """Eklem tipi başına bir LSTM (kalça, diz); girdi 18 özellik; çıkış tau_ref(t+h)/30 (doğrusal başlık)."""

    def __init__(self, cells, heads):
        self.cells, self.heads = cells, heads    # heads: (W (H+1,))
        self.reset()

    def reset(self):
        H = self.cells[0].H
        self.h = [np.zeros((2, H)), np.zeros((2, H))]; self.c = [np.zeros((2, H)), np.zeros((2, H))]

    def step(self, feat, h):
        out = np.empty(4)
        for tp, js in ((0, (0, 1)), (1, (2, 3))):
            x = feat[list(js)]
            self.h[tp], self.c[tp] = self.cells[tp].step(self.h[tp], self.c[tp], x)
            w = self.heads[tp]
            out[list(js)] = self.h[tp] @ w[:-1] + w[-1]
        return out * 30.0

    @property
    def macs(self):
        H = self.cells[0].H; return 4 * (4 * H * (NF + H) + H)


# ------------------------------------------------------------------ Ters model yerine geçenler (Learner arayüzü)
class _State:
    """Learner'ın beklediği 'esn' nesnesi: .N ve .step(X, U)."""
    def __init__(self, N, step): self.N, self.step = N, step


class LSTMInverse:
    """ters rezervuar yerine LSTM: durum X=[h,c]; phi=[h, v, p0, 1]; w0=doğrusal başlık => Phi @ w0 (ESN ile aynı arayüz)."""
    NV = 5
    d = 20

    def __init__(self, cell, w0):
        self.cell, self.w0 = cell, w0; H = cell.H
        self.esn = _State(2 * H, self._step); self.H = H

    def _step(self, X, U):
        H = self.H; h, c = self.cell.step(X[:, :H], X[:, H:], U)
        return np.hstack([h, c])

    vec = staticmethod(lambda Fs, Fm, pm, ea: np.stack([Fs / 500, Fm / 500, pm / 400, ea / 0.25, (Fs - Fm) / 500], -1))

    def phi(self, X, v, P):
        p0 = ch_inverse(v[:, 0] * 500, v[:, 3] * 0.25, P) / 400
        return np.hstack([X[:, :self.H], v, p0[:, None], np.ones((len(X), 1))])

    @property
    def macs(self): H = self.H; return 8 * (4 * H * (self.NV + H) + H + self.w0.size)


class GPInverse:
    """ters rezervuar yerine NARX seyrek GP: girdi [v(5), p0, gecikmeli (Fm,pm,eps_a) 2/5/10 adım]."""
    NV = 5
    d = 20
    INV_LAGS = (2, 5, 10)

    def __init__(self, gp):
        self.gp = gp; self.K = max(self.INV_LAGS) + 1
        self.esn = _State(3 * self.K, self._step)
        self.w0 = None

    def _step(self, X, U):
        new = U[:, [1, 2, 3]]
        return np.hstack([new, X[:, :-3]])

    vec = staticmethod(lambda Fs, Fm, pm, ea: np.stack([Fs / 500, Fm / 500, pm / 400, ea / 0.25, (Fs - Fm) / 500], -1))

    def phi(self, X, v, P):
        p0 = ch_inverse(v[:, 0] * 500, v[:, 3] * 0.25, P) / 400
        lag = np.hstack([X[:, 3 * l:3 * l + 3] for l in self.INV_LAGS])
        return np.hstack([v, p0[:, None], lag])

    def base(self, Phi):
        return self.gp.predict(Phi)

    @property
    def macs(self): return 8 * self.gp.macs


# ------------------------------------------------------------------ ters model bench verisi (InverseReservoir.pretrain ile AYNI üretim)
def bench_data(P=None, T=120.0, seed=0):
    """InverseReservoir.pretrain içindeki veri üretiminin aynısı: dönüş Fm,pm,ea,pc (ns,8) ve ns."""
    from pam import PAMBank
    P = P or PAMParams(); rng = np.random.default_rng(seed)
    n = 8; ns = int(T / TS); sub = CTRL_EVERY
    t = np.arange(ns * sub) * DT
    eps = np.zeros((len(t), n)); pc = np.zeros((ns, n))
    for i in range(n):
        e = 0.12 + rng.uniform(-0.03, 0.03)
        for _ in range(3):
            e = e + rng.uniform(0.01, 0.035) * np.sin(2 * np.pi * rng.uniform(0.3, 2.0) * t + rng.uniform(0, 6.28))
        eps[:, i] = np.clip(e, 0.0, 0.3)
        k = 0; cur = rng.uniform(20, 400)
        while k < ns:
            L = int(rng.uniform(0.1, 1.0) / TS); pc[k:k + L, i] = cur; k += L; cur = rng.uniform(20, 400)
    for k in range(1, ns): pc[k] = pc[k - 1] + 0.15 * (pc[k] - pc[k - 1])
    bank = PAMBank(P, n=n, seed=seed + 1)
    Fm = np.zeros((ns, n)); pm = np.zeros((ns, n)); er = np.zeros((ns, n))
    for k in range(ns):
        for s in range(sub):
            f, p = bank.step(pc[k], eps[k * sub + s])
        Fm[k], pm[k], er[k] = f, p, eps[k * sub + s]
    epsd = np.gradient(er, TS, axis=0); ea = er + epsd * 0.1
    return Fm, pm, ea, pc, ns
