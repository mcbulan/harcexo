"""Şekiller (İngilizce başlık/etiket). Girdi: outputs/results_*.csv, series_seed0.npz. Çıktı: outputs/fig_*.png
fig_drift.png   : (a) sürüklenme büyüklüğü vs RMSE, (b) S1'de 2 s pencere RMSE evrimi   [makale Şekil 1]
fig_tracking.png: tork izleme zaman serisi + hata                                          [ek / isteğe bağlı]
fig_hysteresis.png: PAM kuvvet–gerinim histerezis döngüsü                                  [ek / isteğe bağlı]
fig_ablation.png: ablasyon çubukları (senaryo ortalaması)                                  [Tablo 2'yi görselleştirir; ek]"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
main = pd.read_csv(os.path.join(OUT, "results_main.csv"))
drift = pd.read_csv(os.path.join(OUT, "results_drift.csv"))
ser = np.load(os.path.join(OUT, "series_seed0.npz"))
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150, "savefig.dpi": 300})
COL = {"pid": "#999999", "pid_ibw": "#CC79A7", "pid_lead": "#E69F00", "harc": "#0072B2", "harc_norls": "#56B4E9",
       "harc_h0": "#D55E00", "harc_noinv": "#009E73", "noexo": "#000000"}
NAME = {"pid": "PID", "pid_ibw": "PID + IBW", "pid_lead": "PID + lead", "harc": "HARC-Exo", "harc_norls": "HARC w/o RLS",
        "harc_h0": "HARC h=0", "harc_noinv": "HARC w/o inverse", "noexo": "no exo"}


def fig_drift():
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for k in ("pid_lead", "harc_norls", "harc"):
        d = drift[drift.kind == k].groupby("drift")["rmse_tau"].agg(["mean", "std"])
        ax[0].errorbar(d.index, d["mean"], d["std"], marker="o", ms=3, capsize=2, color=COL[k], label=NAME[k])
    ax[0].set_xlabel("Parameter drift magnitude (fraction)"); ax[0].set_ylabel("Torque RMSE (Nm)"); ax[0].set_title("(a) Drift magnitude", fontsize=9)
    ax[0].legend(frameon=False, fontsize=7)
    for k in ("pid_lead", "harc_norls", "harc"):
        w = np.array([[float(v) for v in s.split(";")] for s in main[(main.kind == k) & (main.scenario == "S1")].rmse_win])
        t = 1 + 2 * np.arange(w.shape[1])
        ax[1].errorbar(t, w.mean(0), w.std(0) / np.sqrt(len(w)), marker="o", ms=3, capsize=2, color=COL[k], label=NAME[k])
    ax[1].set_xlabel("Time (s, window centre)"); ax[1].set_ylabel("Windowed torque RMSE (Nm)"); ax[1].set_title("(b) S1 drift ramp, time evolution", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_drift.png")); plt.close(fig)


def g(k, sc, f):
    return ser[f"{k}|{sc}|{f}"]


def fig_tracking():
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 3.8), sharex=True)
    t = g("harc", "S0", "t"); m = (t >= 5) & (t <= 9)
    ref = g("harc", "S0", "tau_ref")[:, 0]
    ax[0].plot(t[m], ref[m], "k", lw=1.2, label="reference")
    for k in ("pid_lead", "harc"):
        ax[0].plot(t[m], g(k, "S0", "tau_exo")[m, 0], color=COL[k], lw=1, label=NAME[k])
        ax[1].plot(t[m], (g(k, "S0", "tau_exo")[:, 0] - ref)[m], color=COL[k], lw=1, label=NAME[k])
    ax[0].set_ylabel("Left hip torque (Nm)"); ax[1].set_ylabel("Tracking error (Nm)"); ax[1].set_xlabel("Time (s)")
    ax[0].legend(frameon=False, ncol=3, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_tracking.png")); plt.close(fig)


def fig_hyst():
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for a, sc, ttl in zip(ax, ("S0", "S2"), ("(a) Bouc-Wen plant (S0)", "(b) Prandtl-Ishlinskii plant (S2)")):
        for k in ("pid_lead", "harc"):
            eps, F, t = g(k, sc, "eps")[:, 0], g(k, sc, "F")[:, 0], g(k, sc, "t")
            m = t >= 4
            a.plot(100 * eps[m], F[m], color=COL[k], lw=0.7, label=NAME[k])
        a.set_xlabel("PAM contraction ratio (%)"); a.set_ylabel("PAM force (N)"); a.set_title(ttl, fontsize=9)
    ax[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_hysteresis.png")); plt.close(fig)


def fig_ablation():
    ks = ["pid_lead", "harc_h0", "harc_noinv", "harc_norls", "harc"]
    d = main[main.kind.isin(ks)].groupby(["kind"])["rmse_tau"].agg(["mean", "std"]).reindex(ks)
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    ax.bar([NAME[k] for k in ks], d["mean"], yerr=d["std"], color=[COL[k] for k in ks], capsize=2)
    ax.set_ylabel("Torque RMSE (Nm)\nmean over S0-S4b"); plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_ablation.png")); plt.close(fig)


if __name__ == "__main__":
    for f in (fig_drift, fig_tracking, fig_hyst, fig_ablation):
        try:
            f(); print("ok", f.__name__)
        except Exception as e:
            print("HATA", f.__name__, repr(e))
