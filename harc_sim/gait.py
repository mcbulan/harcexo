"""Parametrik referans yürüyüş (ayak yörüngesi + analitik IK)."""
import numpy as np
from scipy.interpolate import CubicSpline


NH = 6      # korunan yürüyüş harmonik sayısı


def anthropometry(subject):
    """Winter (2009) segment oranları."""
    H, M = subject.height, subject.mass
    a = dict(
        Lt=0.245 * H, Ls=0.246 * H, ha=0.039 * H,
        heel=0.04 * H, toe=0.13 * H,
        m_thigh=0.100 * M, m_shank=0.0465 * M, m_foot=0.0145 * M,
        m_hat=0.678 * M + subject.load,
        trunk_L=0.30 * H,
    )
    a["com_t"], a["com_s"] = 0.433 * a["Lt"], 0.433 * a["Ls"]
    a["rg_t"], a["rg_s"] = 0.323 * a["Lt"], 0.302 * a["Ls"]
    a["foot_len"] = a["heel"] + a["toe"]
    return a


def _minjerk(s):
    s = np.clip(s, 0.0, 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def _leg_phase(phi, an, sub):
    """Tek bacak için faz phi in [0,1) -> (hip, knee, ankle, pelvis_z)."""
    s = sub.height / 1.8
    T = sub.T
    stride = 0.8 * s * sub.stride_ratio
    v = stride / T
    stance = 0.6
    Lleg = an["Lt"] + an["Ls"]
    # pelvis yüksekliği (çift tümsek, tek-destek ortasında en yüksek)
    z0 = an["ha"] + 0.96 * Lleg
    zp = z0 + 0.012 * Lleg * np.cos(2 * np.pi * (2 * phi - 0.6))
    # ayak bileği konumu (pelvise göre)
    sw = _minjerk((phi - stance) / (1 - stance)) * (phi >= stance)
    # stance: +0.3vT -> -0.3vT ; swing: -0.3vT -> +0.3vT (min-jerk)
    xrel = np.where(phi < stance, 0.3 * v * T - v * T * phi, -0.3 * v * T + 0.6 * v * T * sw)
    tau = np.clip((phi - stance) / (1 - stance), 0, 1)
    zl = 0.09 * s * np.sin(np.pi * tau) ** 2 * (phi >= stance)
    za = an["ha"] + zl
    th_f = 0.15 * np.sin(np.pi * tau) * (phi >= stance)
    dx = xrel
    dz = za - zp
    d = np.sqrt(dx**2 + dz**2)
    Lt, Ls = an["Lt"], an["Ls"]
    d = np.minimum(d, 0.999 * (Lt + Ls))
    cos_k = (Lt**2 + Ls**2 - d**2) / (2 * Lt * Ls)
    phi_k = np.pi - np.arccos(np.clip(cos_k, -1, 1))        # diz fleksiyonu
    alpha = np.arctan2(dx, -dz)                              # kalça->ayak bileği doğrultusu
    cos_h = (Lt**2 + d**2 - Ls**2) / (2 * Lt * d)
    beta = np.arccos(np.clip(cos_h, -1, 1))
    th1 = alpha + beta               # uyluk açısı (dikeyden, ileri +)
    th2 = th1 - phi_k                # baldır açısı
    q_hip = th1
    q_knee = phi_k
    q_ank = th_f - th2
    return q_hip, q_knee, q_ank, zp


class Reference:
    """Periyodik referans: ref(t) -> q(6: hipL,hipR,kneeL,kneeR,ankL,ankR), qd, pelvis z, vx."""
    def __init__(self, subject):
        self.sub = subject
        self.an = anthropometry(subject)
        s = subject.height / 1.8
        self.v = 0.8 * s * subject.stride_ratio / subject.T
        self.T = subject.T
        phi = np.linspace(0, 1, 4001)
        h, k, a, z = _leg_phase(phi[:-1], self.an, subject)
        # Fourier alçak geçirme: periyodik harmonikler (NH) korunur -> kinematik sürümlü yürüyüşte
        # gerçekçi (darbe içermeyen) eklem momentleri; NH=6 -> ~6 Hz bant
        def lp(y, nh=NH):
            Y = np.fft.rfft(y); Y[nh + 1:] = 0
            return np.fft.irfft(Y, n=len(y))
        h, k, a = lp(h), lp(k), lp(a)
        pad = lambda y: np.append(y, y[0])
        self.sp = [CubicSpline(phi, pad(y), bc_type="periodic") for y in (h, k, a, z)]

    def _leg(self, phi, deriv=0):
        phi = np.mod(phi, 1.0)
        return np.array([sp(phi, deriv) for sp in self.sp[:3]])

    def q(self, t):
        pL = t / self.T
        L = self._leg(pL); R = self._leg(pL + 0.5)
        return np.array([L[0], R[0], L[1], R[1], L[2], R[2]])

    def qd(self, t):
        pL = t / self.T
        L = self._leg(pL, 1) / self.T; R = self._leg(pL + 0.5, 1) / self.T
        return np.array([L[0], R[0], L[1], R[1], L[2], R[2]])

    def zp(self, t):
        return float(self.sp[3](np.mod(t / self.T, 1.0)))
