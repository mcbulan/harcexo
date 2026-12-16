"""Denetleyiciler: ESN tahminci, ters rezervuar + RLS, güvenlik filtresi, PID / PID-IBW taban çizgileri."""
import numpy as np
from config import *
from pam import ch_inverse, PAMParams

R_VEC = np.array([R_ARM["hip"], R_ARM["hip"], R_ARM["knee"], R_ARM["knee"]])   # eklem sırası: hipL,hipR,kneeL,kneeR
R8 = np.repeat(R_VEC, 2)                                                       # PAM sırası (+,-)
CAP = np.array([TAU_CAP["hip"], TAU_CAP["hip"], TAU_CAP["knee"], TAU_CAP["knee"]])
NF = 18
H_LIST = [0.0, 0.05, 0.10, 0.15, 0.20]


def build_features(obs):
    """Ham sensörlerden eklem başına özellik vektörü (4, NF). Yalnızca ölçülebilir büyüklükler."""
    q, qd = obs["q"], obs["qd"]
    out = np.zeros((4, NF))
    for j in range(4):
        side = j % 2            # 0=L, 1=R
        ih, ik = side, 2 + side
        ch, ck = 1 - side, 3 - side
        out[j] = [q[j], qd[j] / 5.0, q[ih], q[ik], q[ch], q[ck],
                  obs["gyT"][side] / 5.0, obs["gyS"][side] / 5.0,
                  obs["acT"][side][0] / 10, obs["acT"][side][1] / 10,
                  obs["acS"][side][0] / 10, obs["acS"][side][1] / 10,
                  obs["emg"][j][0], obs["emg"][j][1],
                  obs["F"][2 * j] / 500, obs["F"][2 * j + 1] / 500,
                  obs["p"][2 * j] / 400, obs["p"][2 * j + 1] / 400]
    return out


class ESN:
    """Sızıntılı ESN: x_{k+1} = (1-a) x_k + a tanh(W_in u + W x + b). Toplu (batch) durum desteği."""

    def __init__(self, n_in, N, rho=0.95, alpha=0.15, in_scale=0.8, density=0.1, seed=0):
        r = np.random.default_rng(seed)
        W = r.standard_normal((N, N)) * (r.random((N, N)) < density)
        W *= rho / max(np.abs(np.linalg.eigvals(W)).max(), 1e-9)
        self.W, self.alpha, self.N = W, alpha, N
        self.W_in = (r.random((N, n_in)) * 2 - 1) * in_scale
        self.b = (r.random(N) * 2 - 1) * 0.2

    def step(self, X, U):
        """X: (B,N), U: (B,n_in) -> (B,N)"""
        return (1 - self.alpha) * X + self.alpha * np.tanh(U @ self.W_in.T + X @ self.W.T + self.b)

    def run(self, U):
        """U: (T,n_in) -> (T,N) durumlar (tek dizi)"""
        X = np.zeros((1, self.N)); out = np.empty((len(U), self.N))
        for k in range(len(U)):
            X = self.step(X, U[k:k + 1]); out[k] = X[0]
        return out


def ridge(Phi, Y, lam):
    A = Phi.T @ Phi + lam * np.eye(Phi.shape[1])
    return np.linalg.solve(A, Phi.T @ Y)


# ---------------------------------------------------------------- tahminci
class Predictor:
    """Eklem tipine göre (kalça/diz) paylaşımlı ESN tahminci: tau_ref(t+h) kestirir."""

    def __init__(self, N=200, seed=1):
        self.esn = ESN(NF, N, rho=0.95, alpha=0.15, seed=seed)
        self.Wout = {}          # (tip, h) -> (N+NF+1,)
        self.X = None

    def reset(self):
        self.X = np.zeros((4, self.esn.N))

    def step(self, feat, h):
        self.X = self.esn.step(self.X, feat)
        Phi = np.hstack([self.X, feat, np.ones((4, 1))])
        out = np.empty(4)
        for j in range(4):
            tp = 0 if j < 2 else 1
            out[j] = Phi[j] @ self.Wout[(tp, round(h, 2))]
        return out * 30.0            # [Nm]

    def fit(self, feats, taus, lam=1e-2, wash=400):
        """feats: list (T,4,NF); taus: list (T,4). Tüm h için ridge."""
        for tp, js in ((0, (0, 1)), (1, (2, 3))):
            Phis = {h: [] for h in H_LIST}; Ys = {h: [] for h in H_LIST}
            for F, Y in zip(feats, taus):
                for j in js:
                    S = self.esn.run(F[:, j])
                    Phi = np.hstack([S, F[:, j], np.ones((len(S), 1))])
                    for h in H_LIST:
                        s = int(round(h / TS)); T = len(S) - s
                        Phis[h].append(Phi[wash:T]); Ys[h].append(Y[wash + s:T + s, j] / 30.0)
            for h in H_LIST:
                self.Wout[(tp, round(h, 2))] = ridge(np.vstack(Phis[h]), np.concatenate(Ys[h]), lam)


# ---------------------------------------------------------------- güvenlik filtresi
class Safety:
    def __init__(self, P=None, slew=20.0):
        self.P = P or PAMParams(); self.slew = slew; self.prev = np.full(N_PAM, self.P.p_min)

    def reset(self):
        self.prev = np.full(N_PAM, self.P.p_min)

    def __call__(self, p_cmd, eps, active=None):
        P = self.P
        hi = np.minimum(P.p_max, ch_inverse(P.F_max, eps, P, p_hi=1e4))
        p_amp = np.clip(p_cmd, P.p_min, np.maximum(hi, P.p_min))
        p = np.clip(p_amp, self.prev - self.slew, self.prev + self.slew)
        # 'clipped': aktif kanalda üst basınç/kuvvet sınırı >15 kPa aşıldı (>2 kPa)
        act = np.ones(len(p_cmd), bool) if active is None else active
        clipped = bool(np.any(act & (p_cmd - p_amp > 15.0)))
        self.prev = p
        return p, clipped


# ---------------------------------------------------------------- ters rezervuar (+RLS)
class InverseReservoir:
    """Paylaşımlı W, W_in; 8 ayrı durum; çıkış p_cmd/400. Girdi v=[F*, F_meas, p_meas, eps_a, e]."""
    NV = 5

    def __init__(self, N=100, seed=2, d=20):
        self.esn = ESN(self.NV, N, rho=0.9, alpha=0.3, in_scale=1.0, seed=seed)
        self.d = d
        self.nphi = N + self.NV + 2
        self.w0 = np.zeros(self.nphi)

    @staticmethod
    def vec(Fs, Fm, pm, eps_a):
        return np.stack([Fs / 500, Fm / 500, pm / 400, eps_a / 0.25, (Fs - Fm) / 500], -1)

    def phi(self, X, v, P):
        p0 = ch_inverse(v[:, 0] * 500, v[:, 3] * 0.25, P) / 400
        return np.hstack([X, v, p0[:, None], np.ones((len(X), 1))])

    # ---- bench ön-eğitim (MuJoCo'suz)
    def pretrain(self, P=None, T=120.0, seed=0, lam=1e-3):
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
        # birinci mertebe yumuşatma
        for k in range(1, ns): pc[k] = pc[k - 1] + 0.15 * (pc[k] - pc[k - 1])
        bank = PAMBank(P, n=n, seed=seed + 1)
        Fm = np.zeros((ns, n)); pm = np.zeros((ns, n)); ea = np.zeros((ns, n)); er = np.zeros((ns, n))
        for k in range(ns):
            for s in range(sub):
                f, p = bank.step(pc[k], eps[k * sub + s])
            Fm[k], pm[k], er[k] = f, p, eps[k * sub + s]
        epsd = np.gradient(er, TS, axis=0)
        ea = er + epsd * 0.1
        d = self.d
        Phi, Y = [], []
        X = np.zeros((n, self.esn.N))
        for k in range(ns - d):
            v = self.vec(Fm[k + d], Fm[k], pm[k], ea[k])
            X = self.esn.step(X, v)
            if k > 200:
                Phi.append(self.phi(X, v, P)); Y.append(pc[k] / 400)
        Phi = np.vstack(Phi); Y = np.concatenate(Y)
        self.w0 = ridge(Phi, Y, lam * len(Phi) / 1000)
        res = Phi @ self.w0 - Y
        return float(np.sqrt((res ** 2).mean()) * 400)


class Learner:
    """Çalışma zamanı ters rezervuar + hata-güdümlü RLS düzeltmesi.
    Taban: bench ön-eğitimli ters rezervuar (w0, sabit). Düzeltme: kanal başına
    p = p_base + 400*(th0 + th1*p_base/400). Parametreler, d adım gecikmeli izleme hatasından
    (F*_{k-d} - F_k) türetilen basınç düzeltme hedefine RLS ile uydurulur.
    Kusursuz izlemede hedef sıfır -> kendini referans alan yanlılık yok. Güven bölgesi: |th0|<=th0_max, |th1|<=th1_max."""

    def __init__(self, inv, P=None, rls=True, lam_f=0.9998, P0=0.5, th0_max=0.15, th1_max=0.30, dp_max=60.0):
        self.inv, self.P, self.rls = inv, P or PAMParams(), rls
        self.lam_f, self.P0, self.th0_max, self.th1_max, self.dp_max = lam_f, P0, th0_max, th1_max, dp_max
        self.reset()

    def reset(self):
        self.X = np.zeros((N_PAM, self.inv.esn.N))
        self.th = np.zeros((N_PAM, 2))
        self.Pm = np.tile(np.eye(2) * self.P0, (N_PAM, 1, 1))
        self.hist = []
        self.nupd = 0

    def act(self, Fs, Fm, pm, eps_a):
        v = self.inv.vec(Fs, Fm, pm, eps_a)
        self.X = self.inv.esn.step(self.X, v)
        Phi = self.inv.phi(self.X, v, self.P)
        pb = np.clip(self.inv.base(Phi) if hasattr(self.inv, "base") else Phi @ self.inv.w0, 0, 1.05)   # taban (normalize)
        g = np.stack([np.ones(N_PAM), pb], 1)
        pc = np.clip(pb + (self.th * g).sum(1), 0, 1.05) * 400.0
        s = (ch_inverse(Fs + 10.0, eps_a, self.P) - ch_inverse(np.maximum(Fs - 10.0, 0.0), eps_a, self.P)) / 20.0
        self.last = (g.copy(), Fs.copy(), np.maximum(s, 0.0))
        return pc, None

    def record(self, snap, p_safe, clipped, Fm_now, pm_now):
        self.hist.append((self.last, p_safe.copy(), clipped))
        d = getattr(self, "dl", self.inv.d)
        if len(self.hist) <= d: return
        (g, Fs0, s), ps, clp = self.hist.pop(0)
        if not self.rls or clp: return
        e = Fs0 - Fm_now                                                  # gecikmeli izleme hatası [N]
        dp = np.clip(s * e, -self.dp_max, self.dp_max) / 400.0           # gereken basınç düzeltmesi
        for i in range(N_PAM):
            if Fs0[i] < 30.0 or ps[i] <= self.P.p_min + 5: continue
            ph = g[i]; Pp = self.Pm[i] @ ph
            k = Pp / (self.lam_f + ph @ Pp)
            y = self.th[i] @ ph + dp[i]
            self.th[i] += k * (y - self.th[i] @ ph)
            self.Pm[i] = (self.Pm[i] - np.outer(k, Pp)) / self.lam_f
            tr = np.trace(self.Pm[i])
            if tr > 3 * self.P0: self.Pm[i] *= 3 * self.P0 / tr
            self.th[i, 0] = np.clip(self.th[i, 0], -self.th0_max, self.th0_max)
            self.th[i, 1] = np.clip(self.th[i, 1], -self.th1_max, self.th1_max)
            self.nupd += 1


class RefFilter:
    """Nedensel 2. mertebe Butterworth alçak geçiren (3 Hz, 200 Hz örnekleme): niyet bandı."""

    def __init__(self, fc=3.0):
        from scipy.signal import butter, sosfilt_zi
        self.sos = butter(2, fc / (0.5 / TS), output="sos"); self._zi = sosfilt_zi(self.sos)
        self.reset()

    def reset(self): self.zi = None

    def __call__(self, x):
        from scipy.signal import sosfilt
        x = np.asarray(x, float)
        if self.zi is None: self.zi = np.stack([self._zi * xi for xi in x], 0)
        y = np.empty_like(x)
        for j in range(len(x)):
            o, self.zi[j] = sosfilt(self.sos, [x[j]], zi=self.zi[j]); y[j] = o[0]
        return y


# ---------------------------------------------------------------- yardımcılar
def split_F(tau):
    """Eklem tork referansı (4,) -> PAM kuvvet hedefleri (8,) [N]"""
    Fp = np.maximum(tau, 0) / R_VEC; Fm = np.maximum(-tau, 0) / R_VEC
    out = np.empty(8); out[0::2] = Fp; out[1::2] = Fm
    return np.minimum(out, PAMParams().F_max)


class NomHyst:
    """Nominal Bouc-Wen durum kestiricisi (denetleyici tarafı, nominal parametre)."""

    def __init__(self, P=None):
        self.P = P or PAMParams(); self.z = np.zeros(N_PAM); self.prev = None

    def reset(self): self.z[:] = 0; self.prev = None

    def step(self, eps):
        P = self.P
        ed = np.zeros(N_PAM) if self.prev is None else (eps - self.prev) / TS
        self.prev = eps.copy()
        self.z += TS * (P.A * ed - P.beta * np.abs(ed) * self.z - P.gamma * ed * np.abs(self.z))
        return self.z.copy()


# ek öğrenme tabanlı baz çizgiler: kind -> (tahminci anahtarı, ters model anahtarı)
EXT_KINDS = {"harc_gp": ("pred_gp", "inv"), "harc_lstm": ("pred_lstm", "inv"),
             "harc_gpinv": ("pred", "inv_gp"), "harc_lstminv": ("pred", "inv_lstm")}


class Controller:
    """Ortak arayüz. kind: noexo | pid | pid_ibw | pid_lead | harc | harc_norls | harc_h0 | harc_noinv"""

    def __init__(self, kind, models=None, h=0.10, seed=0):
        self.kind, self.h = kind, h
        self.P = PAMParams()
        self.models = models
        self.saf = Safety(self.P)
        self.filt = RefFilter()
        self.nom = NomHyst(self.P)
        self.Kp, self.Ki = 0.2, 2.0
        self.uses_pred = kind in ("harc", "harc_norls", "harc_h0", "harc_noinv") or kind in EXT_KINDS
        self.uses_inv = kind in ("harc", "harc_norls", "harc_h0") or kind in EXT_KINDS
        if self.uses_pred:
            self.pred = models[EXT_KINDS[kind][0]] if kind in EXT_KINDS else models["pred"]
        if self.uses_inv:
            inv = models[EXT_KINDS[kind][1]] if kind in EXT_KINDS else models["inv"]
            self.lrn = Learner(inv, self.P, rls=(kind != "harc_norls"))
        self.reset()

    def reset(self):
        self.filt.reset(); self.saf.reset(); self.nom.reset()
        self.I = np.zeros(N_PAM); self.tau_hist = []; self.Ffifo = []
        if self.uses_pred: self.pred.reset()
        if self.uses_inv: self.lrn.reset()
        self.last_pred = np.zeros(4); self.macs = 0
        self.prev_ref = None; self.dref = np.zeros(4)

    def macs_per_step(self):
        m = 0
        if self.uses_pred:
            if hasattr(self.pred, "macs"): m += self.pred.macs() if callable(self.pred.macs) else self.pred.macs
            else: m += 200 * 200 * 0.1 * 4 + 200 * NF * 4 + 4 * (200 + NF + 1)
        if self.uses_inv:
            inv = self.lrn.inv
            if hasattr(inv, "macs"): m += inv.macs
            else:
                N = inv.esn.N; m += 8 * (N * N * 0.1 + N * 5) + 8 * inv.nphi
            if self.kind != "harc_norls": m += 8 * 30
        return m

    def act(self, obs):
        """obs -> (p_cmd_safe, info). Her kontrol adımı (200 Hz) çağrılır."""
        eps = obs["eps"]; eps_a = eps + obs["epsd"] * 0.1
        z = self.nom.step(eps)
        tau_ref_now = self.filt(CAP * 0 + KAPPA * obs["tau_net_meas"])         # niyet bandında süzülmüş referans
        tau_ref_now = np.clip(tau_ref_now, -CAP, CAP)
        info = {"tau_ref_meas": tau_ref_now}
        if self.kind == "noexo":
            return np.full(N_PAM, self.P.p_min), False, info
        if self.uses_pred:
            tp = self.pred.step(build_features(obs), 0.0 if self.kind == "harc_h0" else self.h)
            tau_t = np.clip(tp, -CAP, CAP); info["tau_pred"] = tau_t
        elif self.kind == "pid_lead":
            # modelsiz doğrusal ileri-besleme: tau(t+h) ~ tau + h * dtau/dt (10 Hz süzülmüş türev)
            if self.prev_ref is None: self.prev_ref = tau_ref_now.copy()
            d = (tau_ref_now - self.prev_ref) / TS; self.prev_ref = tau_ref_now.copy()
            self.dref += (TS / (TS + 1 / (2 * np.pi * 10))) * (d - self.dref)
            tau_t = np.clip(tau_ref_now + self.h * self.dref, -CAP, CAP)
        else:
            tau_t = tau_ref_now
        Fs = split_F(tau_t)
        s_scale = np.clip(obs["p"] / self.P.p_ref, 0, 1)
        if self.kind == "pid":
            e = split_F(tau_ref_now) - obs["F"]
            self.I = np.clip(self.I + self.Ki * e * TS, -60, 60)
            p = ch_inverse(Fs, eps_a, self.P) + self.Kp * e + self.I
        elif self.kind in ("pid_ibw", "pid_lead"):
            e = Fs - obs["F"]
            self.I = np.clip(self.I + self.Ki * e * TS, -60, 60)
            p = ch_inverse(Fs + z * s_scale, eps_a, self.P) + self.Kp * e + self.I
        elif self.kind == "harc_noinv":
            e = split_F(tau_ref_now) - obs["F"]
            self.I = np.clip(self.I + self.Ki * e * TS, -60, 60)
            p = ch_inverse(Fs, eps_a, self.P) + self.Kp * e + self.I
        else:
            p, snap = self.lrn.act(Fs, obs["F"], obs["p"], eps_a)
        # boşta: hedef çok küçükse basıncı minimuma çek
        idle = Fs < 5.0
        p = np.where(idle, self.P.p_min, p)
        p_safe, clipped = self.saf(p, eps, active=~idle)
        if self.uses_inv:
            self.lrn.record(snap, p_safe, clipped, obs["F"], obs["p"])
        return p_safe, clipped, info
