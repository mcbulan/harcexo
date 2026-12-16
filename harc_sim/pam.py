"""Pnömatik yapay kas (PAM) bankası: Chou-Hannaford statik kuvvet + Bouc-Wen / Prandtl-Ishlinskii
histerezis + vana (saf gecikme + 1. mertebe dinamik + debi sınırı + tedarik gürültüsü).
Tüm vektörler (N_PAM=8,) boyutundadır. Basınçlar gösterge basıncı [kPa], kuvvetler [N]."""
import numpy as np
from config import PAMParams

P_ATM = 101.325  # [kPa]


def ch_force(p, eps, P, kF=1.0):
    """Chou-Hannaford statik çekme kuvveti [N]. p [kPa]."""
    f = P.area * p * 1e3 * (P.a * (1.0 - eps) ** 2 - P.b)
    return kF * np.maximum(f, 0.0)


def ch_inverse(F, eps, P, p_lo=None, p_hi=None):
    """Nominal statik ters model: istenen kuvvet -> basınç [kPa]."""
    g = P.area * 1e3 * (P.a * (1.0 - eps) ** 2 - P.b)
    g = np.maximum(g, 1e-3)
    p = F / g
    return np.clip(p, P.p_min if p_lo is None else p_lo, P.p_max if p_hi is None else p_hi)


def volume(eps, P):
    """McKibben iç hacmi [m^3] (örgü geometrisinden)."""
    B = P.L0 / np.cos(P.theta0)
    n = B * np.sin(P.theta0) / (np.pi * P.D0)
    L = P.L0 * (1.0 - eps)
    return np.maximum((B ** 2 * L - L ** 3) / (4 * np.pi * n ** 2), 1e-7)


class PAMBank:
    """Gerçek ('plant') PAM bankası. mult: parametre çarpanları (S1 kayması); hyst: 'bw' | 'pi'."""

    def __init__(self, P=None, n=8, hyst="bw", seed=0, dt=0.001, noise=True):
        self.P = P or PAMParams()
        self.n, self.hyst, self.dt = n, hyst, dt
        self.rng = np.random.default_rng(seed)
        self.noise = noise
        self.mult = dict(A=1.0, beta=1.0, gamma=1.0, tau=1.0, Td=1.0, kF=1.0)
        self.nbuf = 64
        self.reset()
        self.r_pi = np.linspace(0.002, 0.03, 8)
        self.w_pi = np.full(8, 1.0 / 8)

    def reset(self):
        self.p = np.full(self.n, self.P.p_min)
        self.z = np.zeros(self.n)
        self.y = np.zeros((self.n, 8))
        self.buf = np.full((self.nbuf, self.n), self.P.p_min)
        self.ptr = 0
        self.eta = np.zeros(self.n)       # OU tedarik gürültüsü
        self.eps_prev = None
        self.F = np.zeros(self.n)

    def set_mult(self, **kw):
        self.mult.update(kw)

    def step(self, p_cmd, eps):
        """Bir fizik adımı (dt). Dönüş: F [N], p [kPa]."""
        P, m, dt = self.P, self.mult, self.dt
        # --- vana: saf gecikme (halka tampon) ---
        self.buf[self.ptr % self.nbuf] = np.clip(p_cmd, P.p_min, P.p_max)
        nd = int(round(P.T_d * m["Td"] / dt))
        p_tgt = self.buf[(self.ptr - nd) % self.nbuf]
        self.ptr += 1
        # --- 1. mertebe dinamik, dolum/boşaltım farklı, debi sınırı, OU gürültü ---
        tau = np.where(p_tgt > self.p, P.tau_up, P.tau_down) * m["tau"]
        if self.noise:
            self.eta += (-self.eta / 0.2) * dt + 6.0 * np.sqrt(dt / 0.2) * self.rng.standard_normal(self.n)
        pdot = (-self.p + p_tgt + self.eta) / tau
        pdot = np.clip(pdot, -P.pdot_max, P.pdot_max)
        self.p = np.clip(self.p + pdot * dt, 0.0, P.p_max * 1.05)
        # --- histerezis ---
        epsd = 0.0 if self.eps_prev is None else (eps - self.eps_prev) / dt
        self.eps_prev = eps.copy()
        s = np.clip(self.p / P.p_ref, 0.0, 1.0)
        if self.hyst == "bw":
            A, be, ga = P.A * m["A"], P.beta * m["beta"], P.gamma * m["gamma"]
            self.z += dt * (A * epsd - be * np.abs(epsd) * self.z - ga * epsd * np.abs(self.z))
            zh = self.z
        else:  # Prandtl-Ishlinskii (S2: eğitimde görülmeyen histerezis ailesi)
            self.y = np.clip(self.y, eps[:, None] - self.r_pi, eps[:, None] + self.r_pi)
            zh = P.pi_G * ((eps[:, None] - self.y) * self.w_pi).sum(1)
        F = ch_force(self.p, eps, P, m["kF"]) - zh * s
        self.F = np.maximum(F, 0.0)
        return self.F, self.p


def pneumatic_energy_step(p_prev, p_now, eps_prev, eps_now, P, dead_ml=40.0):
    """Pnömatik enerji vekili artışı [J]: sadece basınç-hacim ürününün artışı sayılır."""
    Vd = dead_ml * 1e-6
    e0 = (p_prev + P_ATM) * (volume(eps_prev, P) + Vd)
    e1 = (p_now + P_ATM) * (volume(eps_now, P) + Vd)
    return np.maximum(e1 - e0, 0.0) * 1e3   # kPa*m^3 = kJ -> J
