"""Tek bölümlük (episode) kapalı çevrim simülasyonu: MuJoCo fiziği + PAM bankası + denetleyici."""
import time
import numpy as np
import mujoco
from config import *
from gait import Reference
from model import build_xml
from pam import PAMBank, pneumatic_energy_step, volume
from controllers import Controller, RefFilter, R_VEC, CAP, R8

QN = ["hipL", "hipR", "kneeL", "kneeR", "ankL", "ankR"]
DRIFT = 0.30
SENS = {}     # duyarlılık analizi: sabit PAM çarpanları (S0 üzerinde), varsayılan boş
NOISE = dict(q=0.002, qd=0.05, gyro=0.03, acc=0.10, F=3.0, p=1.5, eps=0.001, epsd=0.02, tau_a=1.5, tau_r=0.03, emg=0.02)
SCENARIOS = ["S0", "S1", "S2", "S3", "S4a", "S4b"]   # S4a: 10 kg, S4b: 20 kg


def make_subject(seed, load=0.0):
    r = np.random.default_rng(seed)
    return Subject(mass=r.uniform(70, 85), height=r.uniform(1.70, 1.85), stride_ratio=1 + r.uniform(-0.03, 0.03),
                   T=1.0 * (1 + r.uniform(-0.05, 0.05)), load=load, seed=seed)


class Plant:
    def __init__(self, sub, scenario="S0", seed=0, exo=True):
        self.sub, self.sc, self.seed = sub, scenario, seed
        self.m = mujoco.MjModel.from_xml_string(build_xml(sub, exo=exo))
        self.d = mujoco.MjData(self.m)
        self.ref = Reference(sub)
        m = self.m
        self.ia = [m.joint(n).qposadr[0] for n in QN]
        self.iv = [m.joint(n).dofadr[0] for n in QN]
        self.a_h = [m.actuator(n).id for n in ["h_hipL", "h_hipR", "h_kneeL", "h_kneeR", "h_ankL", "h_ankR"]]
        self.kvk = [(170 / 4500)] * 2 + [(130 / 4000)] * 2 + [(40 / 1500)] * 2
        self.a_vx, self.a_pitch = m.actuator("vx").id, m.actuator("hold_pitch").id
        self.a_x = [m.actuator(f"act_{jn}_{s}").id for jn in JOINTS for s in "pm"]
        self.t_x = [m.tendon(f"pam_{jn}_{s}").id for jn in JOINTS for s in "pm"]
        self.coef = np.array([(-1 if s == "p" else 1) * R_VEC[j] for j, jn in enumerate(JOINTS) for s in "pm"])
        self.Q0v = np.array([Q0["hip" if "hip" in jn else "knee"] for jn in JOINTS for _ in "pm"])
        self.P = PAMParams()
        self.gyT = [m.sensor(f"gyT{n}").adr[0] for n in "LR"]; self.gyS = [m.sensor(f"gyS{n}").adr[0] for n in "LR"]
        self.acT = [m.sensor(f"acT{n}").adr[0] for n in "LR"]; self.acS = [m.sensor(f"acS{n}").adr[0] for n in "LR"]
        self.px, self.pz, self.pitch = m.joint("px").qposadr[0], m.joint("pz").qposadr[0], m.joint("pitch").qposadr[0]
        self.z0 = self.ref.an["ha"] + 0.96 * (self.ref.an["Lt"] + self.ref.an["Ls"])
        self.foot_geoms = [m.geom(f"footg{n}").id for n in "LR"]
        if scenario == "S5":      # sim-to-sim fizik uyumsuzluğu: eğitimde görülmeyen model parametreleri
            m.geom_friction[:, 0] *= 0.7; m.dof_damping[:] *= 1.5; m.dof_armature[:] *= 1.3
            m.body_mass[:] *= 1.10; m.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
            mujoco.mj_setConst(m, self.d)
        self.bank = PAMBank(self.P, hyst="pi" if scenario == "S2" else "bw", seed=seed + 7)
        if SENS: self.bank.set_mult(**SENS)     # duyarlılık analizi: sabit parametre çarpanı (denetleyici nominali bilir)
        r = np.random.default_rng(seed + 99)
        self.drift_sign = r.choice([-1.0, 1.0], size=6) if scenario == "S1" else np.zeros(6)
        self.reset()

    def reset(self):
        m, d, ref = self.m, self.d, self.ref
        mujoco.mj_resetData(m, d)
        q, qd = ref.q(0.0), ref.qd(0.0)
        for i in range(6):
            d.qpos[self.ia[i]] = q[i]; d.qvel[self.iv[i]] = qd[i]
        d.qpos[self.pz] = ref.zp(0.0) - self.z0
        d.qvel[m.joint("px").dofadr[0]] = ref.v
        mujoco.mj_forward(m, d)
        self.bank.reset()

    def eps(self):
        Lt = self.d.ten_length[self.t_x]
        return self.P.eps_pre + (self.coef * self.Q0v - Lt) / self.P.L0

    def epsd(self):
        return -self.d.ten_velocity[self.t_x] / self.P.L0

    def grf(self):
        fz = 0.0; f = np.zeros(6)
        for c in range(self.d.ncon):
            mujoco.mj_contactForce(self.m, self.d, c, f); fz += f[0]
        return fz

    def apply_drift(self, frac):
        s = self.drift_sign * DRIFT * frac
        self.bank.set_mult(A=1 + s[0], beta=1 + s[1], gamma=1 + s[2], tau=1 + s[3], Td=1 + s[4], kF=1 + s[5])


def run_episode(kind, scenario="S0", seed=0, load=0.0, models=None, T=12.0, h=0.10, want_feat=False,
                frame_cb=None, frame_dt=1 / 30, quiet_ctrl_seed=0):
    sub = make_subject(seed, load)
    pl = Plant(sub, scenario, seed)
    m, d = pl.m, pl.d
    rng = np.random.default_rng(10_000 + seed)
    nz = {k: v * (3.0 if scenario in ("S3", "S3n") else 1.0) for k, v in NOISE.items()}
    ctrl = Controller(kind, models, h=h)
    ctrl.reset()
    ref_true = RefFilter()
    n = int(round(T / TS)); P = pl.P
    L = {k: [] for k in ["t", "q", "tau_h", "tau_exo", "tau_net", "tau_ref", "tau_pred", "p_cmd", "p", "F", "eps",
                         "clipped", "grf", "E", "pelvis", "tctrl"]}
    feats = []
    emg_buf = [np.zeros((4, 2))] * 6; emg_lp = np.zeros((4, 2))
    # S3: kanal kaybı (EMG: 1 kanal 2 s, IMU: rastgele 1.5 s)
    drop = []
    if scenario in ("S3", "S3c"):
        drop = [("emg", int(rng.integers(0, 4)), rng.uniform(3, 8)), ("imu", int(rng.integers(0, 2)), rng.uniform(3, 8))]
    emg_hold = np.zeros((4, 2)); imu_hold = None
    eps_prev = pl.eps(); p_prev = np.full(8, P.p_min)
    tauh_acc = np.zeros(4); F_acc = np.zeros(8)
    tauh_c = np.zeros(4); Fm = np.zeros(8); pm = np.full(8, P.p_min)
    next_frame = 0.0; fell = False
    for k in range(n):
        t = d.time
        if scenario == "S1": pl.apply_drift(t / T)
        # ---------------- sensörler
        q = np.array([d.qpos[i] for i in pl.ia]); qd = np.array([d.qvel[i] for i in pl.iv])
        sd = d.sensordata
        gyT = np.array([sd[a + 1] for a in pl.gyT]); gyS = np.array([sd[a + 1] for a in pl.gyS])
        acT = [np.array([sd[a], sd[a + 2]]) for a in pl.acT]; acS = [np.array([sd[a], sd[a + 2]]) for a in pl.acS]
        # EMG vekili: a = LP(40 ms)(gecikmeli max(+-tau_h,0)/150)
        act = np.stack([np.maximum(tauh_c, 0), np.maximum(-tauh_c, 0)], 1) / 150.0
        emg_buf = emg_buf[1:] + [act]
        emg_lp += (TS / 0.040) * (emg_buf[0] - emg_lp)
        emg = np.clip(emg_lp * (1 + 0.1 * rng.standard_normal((4, 2))) + nz["emg"] * rng.standard_normal((4, 2)), 0, 2)
        imu_dead = False
        for typ, ch, t0 in drop:
            if typ == "emg" and t0 <= t < t0 + 2.0: emg[ch] = 0
            if typ == "imu" and t0 <= t < t0 + 1.5: imu_dead = True
        eps, epsd = pl.eps(), pl.epsd()
        ob = dict(q=q + nz["q"] * rng.standard_normal(6), qd=qd + nz["qd"] * rng.standard_normal(6),
                  gyT=gyT + nz["gyro"] * rng.standard_normal(2), gyS=gyS + nz["gyro"] * rng.standard_normal(2),
                  acT=[a + nz["acc"] * rng.standard_normal(2) for a in acT], acS=[a + nz["acc"] * rng.standard_normal(2) for a in acS],
                  emg=emg, F=np.maximum(Fm + nz["F"] * rng.standard_normal(8), 0), p=pm + nz["p"] * rng.standard_normal(8),
                  eps=eps + nz["eps"] * rng.standard_normal(8), epsd=epsd + nz["epsd"] * rng.standard_normal(8))
        tn = tauh_c + R_VEC * (Fm[0::2] - Fm[1::2])
        ob["tau_net_meas"] = tn + nz["tau_a"] * rng.standard_normal(4) + nz["tau_r"] * tn * rng.standard_normal(4)
        if imu_dead:
            if imu_hold is None: imu_hold = {kk: ob[kk] for kk in ("gyT", "gyS", "acT", "acS")}
            ob.update(imu_hold)
        else:
            imu_hold = None
        # ---------------- denetleyici
        tc = time.perf_counter()
        p_cmd, clipped, info = ctrl.act(ob)
        tctrl = time.perf_counter() - tc
        if want_feat:
            from controllers import build_features
            feats.append(build_features(ob))
        # ---------------- fizik (5 x 1 ms)
        tauh_acc[:] = 0; F_acc[:] = 0
        for s in range(CTRL_EVERY):
            tt = d.time
            qr, qdr = pl.ref.q(tt), pl.ref.qd(tt)
            for i in range(6):
                d.ctrl[pl.a_h[i]] = qr[i] + pl.kvk[i] * qdr[i]
            d.ctrl[pl.a_vx] = pl.ref.v; d.ctrl[pl.a_pitch] = 0.0
            F, p = pl.bank.step(p_cmd, pl.eps())
            for i in range(8): d.ctrl[pl.a_x[i]] = F[i]
            mujoco.mj_step(m, d)
            tauh_acc += np.array([d.actuator_force[pl.a_h[i]] for i in range(4)]); F_acc += F
        tauh_c = tauh_acc / CTRL_EVERY; Fm = F_acc / CTRL_EVERY; pm = pl.bank.p.copy()
        tau_exo = R_VEC * (Fm[0::2] - Fm[1::2]); tau_net = tauh_c + tau_exo
        tr = ref_true(np.clip(KAPPA * tau_net, -CAP, CAP) * 1.0)
        eps_now = pl.eps(); E = 0.0 if kind == "noexo" else pneumatic_energy_step(p_prev, pm, eps_prev, eps_now, P).sum()
        eps_prev, p_prev = eps_now, pm.copy()
        # ---------------- kayıt
        L["t"].append(d.time); L["q"].append([d.qpos[i] for i in pl.ia]); L["tau_h"].append(tauh_c); L["tau_exo"].append(tau_exo)
        L["tau_net"].append(tau_net); L["tau_ref"].append(tr); L["tau_pred"].append(info.get("tau_pred", np.zeros(4)))
        L["p_cmd"].append(p_cmd); L["p"].append(pm); L["F"].append(Fm); L["eps"].append(eps_now); L["clipped"].append(clipped)
        L["grf"].append(pl.grf()); L["E"].append(E); L["tctrl"].append(tctrl)
        L["pelvis"].append([d.qpos[pl.px], d.qpos[pl.pz] + pl.z0, d.qpos[pl.pitch]])
        if d.qpos[pl.pz] + pl.z0 < 0.6 * pl.z0 or abs(d.qpos[pl.pitch]) > 0.3: fell = True
        if frame_cb is not None and d.time >= next_frame:
            frame_cb(pl, d.time, dict(p=pm, F=Fm, tau_exo=tau_exo, tau_h=tauh_c, tau_ref=tr)); next_frame += frame_dt
    out = {k: np.array(v) for k, v in L.items()}
    out["fell"] = fell; out["kind"] = kind; out["scenario"] = scenario; out["seed"] = seed; out["load"] = load
    out["T"] = sub.T; out["mass"] = sub.mass; out["nupd"] = getattr(getattr(ctrl, "lrn", None), "nupd", 0)
    out["macs"] = ctrl.macs_per_step()
    if want_feat: out["feat"] = np.array(feats)
    return out


def metrics(o, warm=2.0):
    """Tek koşu için ölçüt sözlüğü (ilk 'warm' saniye atılır)."""
    t = o["t"]; s = t >= warm
    e = (o["tau_exo"] - o["tau_ref"])[s]
    r = {}
    r["rmse_tau"] = float(np.sqrt((e ** 2).mean()))
    r["rmse_hip"] = float(np.sqrt((e[:, :2] ** 2).mean())); r["rmse_knee"] = float(np.sqrt((e[:, 2:] ** 2).mean()))
    r["peak_err"] = float(np.abs(e).max())
    # faz gecikmesi: çapraz korelasyon (tüm eklemler birleşik)
    a = (o["tau_exo"][s] - o["tau_exo"][s].mean(0)); b = (o["tau_ref"][s] - o["tau_ref"][s].mean(0))
    lags = np.arange(-40, 41)
    cc = [np.sum(a[max(0, l):len(a) + min(0, l)] * b[max(0, -l):len(b) - max(0, l)]) for l in lags]
    r["lag_ms"] = float(lags[int(np.argmax(cc))] * TS * 1e3)    # (+) = exo referansın gerisinde
    dt_tot = t[s][-1] - t[s][0]
    r["energy_J_per_s"] = float(o["E"][s].sum() / dt_tot)
    dp = np.diff(o["p"][s], axis=0); sw = (np.abs(dp[1:]) > 0.5) & (np.sign(dp[1:]) != np.sign(dp[:-1])) & (np.abs(dp[:-1]) > 0.5)
    r["switch_per_s"] = float(sw.sum() / dt_tot / 8)
    th = o["tau_h"][s]; qd = np.gradient(o["q"][:, [0, 1, 2, 3]], TS, axis=0)[s]
    r["human_rms"] = float(np.sqrt((th ** 2).mean()))
    r["human_pos_work_W"] = float(np.maximum(th * qd, 0).sum() * TS / dt_tot)
    r["clip_rate"] = float(o["clipped"][s].mean())
    r["fell"] = bool(o["fell"])
    r["t_ctrl_ms"] = float(np.mean(o["tctrl"]) * 1e3)
    r["macs"] = float(o["macs"]); r["rls_updates"] = int(o["nupd"])
    r["grf_peak_bw"] = float(o["grf"][s].max() / (o["mass"] * G))
    return r
