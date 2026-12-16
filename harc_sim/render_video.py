"""Görsel gerçekleme: MuJoCo (osmesa) ile video + PNG kareler.
PAM görsel tendonları basınca göre renklenir (mavi=düşük, kırmızı=yüksek basınç).
Kullanım: python render_video.py [hizli]   (macOS'ta ek ayar gerekmez)
Çıktı: outputs/render/*.mp4, *.png"""
import os, sys
# Yalnızca Linux başsız ortamda osmesa kullanılır; macOS/Windows'ta varsayılan (glfw/CGL) kullanılır
if sys.platform.startswith("linux") and "DISPLAY" not in os.environ:
    os.environ.setdefault("MUJOCO_GL", "osmesa"); os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import pickle
import numpy as np
import mujoco
import imageio
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim
from config import *  # noqa: F401,F403

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
RD = os.path.join(OUT, "render"); os.makedirs(RD, exist_ok=True)
M = pickle.load(open(os.path.join(OUT, "models.pkl"), "rb"))
W, H_PX, FPS = 640, 360, 24
P_MIN, P_MAX = 10.0, 500.0


def p_color(p):
    """Basınç (kPa) -> RGBA: mavi (düşük) -> kırmızı (yüksek)."""
    a = float(np.clip((p - P_MIN) / (P_MAX - P_MIN), 0, 1))
    return np.array([0.15 + 0.85 * a, 0.35 * (1 - a) + 0.1, 0.95 * (1 - a) + 0.05, 1.0])


def vis_ids(m):
    """vis_{hip|knee}{L|R}_{p|m} görsel tendonları; PAM sırası [hipL+,hipL-,hipR+,hipR-,kneeL+,...] JOINTS sırasına bağlı."""
    ids = []
    for jn in JOINTS:
        for s in "pm":
            ids.append(m.tendon(f"vis_{jn}_{s}").id)
    return ids


class Recorder:
    def __init__(self, label, extra=""):
        self.frames, self.label, self.extra, self.r, self.vid = [], label, extra, None, None
        self.cam = mujoco.MjvCamera()

    def __call__(self, pl, t, info):
        m, d = pl.m, pl.d
        if self.r is None:
            self.r = mujoco.Renderer(m, H_PX, W); self.vid = vis_ids(m)
            self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE; self.cam.distance = 2.5
            self.cam.azimuth = 90; self.cam.elevation = -6
        for k, i in enumerate(self.vid):
            m.tendon_rgba[i] = p_color(info["p"][k]); m.tendon_width[i] = 0.022
        self.cam.lookat[:] = [d.qpos[pl.px], 0.0, 0.80]
        mujoco.mj_forward(m, d)
        self.r.update_scene(d, self.cam)
        img = Image.fromarray(self.r.render().copy())
        dr = ImageDraw.Draw(img)
        dr.rectangle([0, 0, W, 34], fill=(255, 255, 255))
        dr.text((8, 4), f"{self.label}   t = {t:4.1f} s", fill=(0, 0, 0))
        dr.text((8, 18), self.extra, fill=(60, 60, 60))
        # basınç göstergesi (renk skalası)
        for x in range(120):
            c = (p_color(P_MIN + (P_MAX - P_MIN) * x / 119)[:3] * 255).astype(int)
            dr.line([(W - 130 + x, H_PX - 18), (W - 130 + x, H_PX - 8)], fill=tuple(int(v) for v in c))
        dr.text((W - 130, H_PX - 32), "PAM pressure 10-500 kPa", fill=(0, 0, 0))
        self.frames.append(np.asarray(img))


def render(kind, sc, seed=1, load=0.0, T=8.0, label=None):
    rec = Recorder(label or f"{kind} | {sc}", f"seed {seed}, load {load:g} kg")
    o = sim.run_episode(kind, sc, seed=seed, load=load, models=M, T=T, frame_cb=rec, frame_dt=1 / FPS)
    r = sim.metrics(o)
    return rec.frames, r


def save_mp4(frames, path):
    w = imageio.get_writer(path, fps=FPS, codec="libx264", quality=7, macro_block_size=1)
    for f in frames: w.append_data(f)
    w.close()


def still(frames, idx, path):
    Image.fromarray(frames[idx]).save(path)


def main(fast=False):
    T = 4.0 if fast else 8.0
    # 1) S0: PID+lead (baz çizgi) ve HARC yan yana
    fa, ra = render("pid_lead", "S0", T=T, label="PID + lead (baseline)")
    fb, rb = render("harc", "S0", T=T, label="HARC-Exo")
    n = min(len(fa), len(fb))
    side = [np.hstack([fa[i], fb[i]]) for i in range(n)]
    save_mp4(side, os.path.join(RD, "S0_pidlead_vs_harc.mp4"))
    still(side, n // 2, os.path.join(RD, "S0_pidlead_vs_harc_frame.png"))
    print("S0", ra["rmse_tau"], rb["rmse_tau"], flush=True)
    # 2) yük senaryoları (Figür 1): 10 kg ve 20 kg
    for sc, ld in (("S4a", 10.0), ("S4b", 20.0)):
        f, r = render("harc", sc, load=ld, T=T, label=f"HARC-Exo | {ld:g} kg payload")
        save_mp4(f, os.path.join(RD, f"{sc}_harc_{int(ld)}kg.mp4"))
        still(f, len(f) // 2, os.path.join(RD, f"{sc}_harc_{int(ld)}kg_frame.png"))
        print(sc, r["rmse_tau"], flush=True)
    # 3) kareler şeridi (yürüyüş döngüsü) — 20 kg
    f, _ = render("harc", "S4b", load=20.0, T=T, label="HARC-Exo | 20 kg")
    idx = np.linspace(len(f) // 4, len(f) - 1, 5).astype(int)
    Image.fromarray(np.hstack([f[i] for i in idx[:3]])).save(os.path.join(RD, "strip_20kg.png"))
    # 4) S1 sürüklenme (kontrolsüz baz çizgi vs HARC) son kare karşılaştırması
    fa, _ = render("pid_lead", "S1", T=T, label="PID + lead | S1 drift")
    fb, _ = render("harc", "S1", T=T, label="HARC-Exo | S1 drift")
    save_mp4([np.hstack([fa[i], fb[i]]) for i in range(min(len(fa), len(fb)))], os.path.join(RD, "S1_drift_compare.mp4"))
    print("tamam", os.listdir(RD))


if __name__ == "__main__":
    main(fast=len(sys.argv) > 1)
