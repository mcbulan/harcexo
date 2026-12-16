"""Ek analiz: 12 denetleyici (GP/LSTM baz çizgiler dahil), S3 ayrıştırma, S5 sim-to-sim.
Girdi: results_main.csv, results_drift.csv, results_ext.csv.  Çıktı: outputs/ext_*.csv|md"""
import os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
main = pd.read_csv(os.path.join(OUT, "results_main.csv")); ext = pd.read_csv(os.path.join(OUT, "results_ext.csv"))
drift = pd.concat([pd.read_csv(os.path.join(OUT, "results_drift.csv")), ext[ext.group == "driftext"].drop(columns="group")])
al = pd.concat([main, ext[ext.group != "driftext"].drop(columns="group")], ignore_index=True)
KINDS = ["noexo", "pid", "pid_ibw", "pid_lead", "harc", "harc_norls", "harc_h0", "harc_noinv", "harc_gp", "harc_lstm", "harc_gpinv", "harc_lstminv"]
NEW = ["harc_gp", "harc_lstm", "harc_gpinv", "harc_lstminv"]
SC = ["S0", "S1", "S2", "S3", "S4a", "S4b", "S3n", "S3c", "S5"]
rng = np.random.default_rng(0)
def boot_ci(d, n=5000):
    idx = rng.integers(0, len(d), (n, len(d))); return np.percentile(d[idx].mean(1), [2.5, 97.5])
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o): run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj
g = al.groupby(["scenario", "kind"]); mu, sd = g["rmse_tau"].mean(), g["rmse_tau"].std()
piv = pd.DataFrame({sc: {k: f"{mu[(sc,k)]:.2f} ± {sd[(sc,k)]:.2f}" for k in KINDS if (sc, k) in mu.index} for sc in SC}).reindex(KINDS)
piv.to_csv(os.path.join(OUT, "ext_rmse_pivot.csv")); open(os.path.join(OUT, "ext_rmse_pivot.md"), "w").write(piv.to_markdown())
falls = al.groupby("kind")["fell"].sum().reindex(KINDS)
pairs = [("harc", n) for n in NEW] + [(n, "pid_lead") for n in NEW]
rows = []
for sc in SC:
    for a, b in pairs:
        A = al[(al.scenario == sc) & (al.kind == a)].set_index("seed"); B = al[(al.scenario == sc) & (al.kind == b)].set_index("seed")
        for m in ["rmse_tau", "lag_ms", "human_rms", "energy_J_per_s"]:
            d = (A[m] - B.loc[A.index, m]).values
            try: p = wilcoxon(d).pvalue
            except ValueError: p = 1.0
            lo, hi = boot_ci(d)
            rows.append(dict(scenario=sc, a=a, b=b, metric=m, mean_a=A[m].mean(), mean_b=B[m].mean(), diff=d.mean(), ci_lo=lo, ci_hi=hi, p=p,
                             rel_pct=100 * d.mean() / max(abs(B[m].mean()), 1e-9)))
st = pd.DataFrame(rows); st["p_holm"] = np.nan
for (sc_, m, b_), ix in st.groupby(["scenario", "metric", st.b.eq("pid_lead")]).groups.items():
    st.loc[ix, "p_holm"] = holm(st.loc[ix, "p"].values)
st.round(4).to_csv(os.path.join(OUT, "ext_stats_paired.csv"), index=False)
cost = al[al.scenario == "S0"].groupby("kind")[["t_ctrl_ms", "macs", "rls_updates", "energy_J_per_s", "pred_rmse"]].mean().reindex(KINDS)
cost["falls_all"] = falls; cost.round(3).to_csv(os.path.join(OUT, "ext_cost.csv"))
# S3 ayrıştırma ve S5 bozulma (S0'a göre %)
m0 = mu.xs("S0", level="scenario")
dec = pd.DataFrame({sc: {k: 100 * (mu[(sc, k)] - m0[k]) / m0[k] for k in KINDS} for sc in ["S3n", "S3c", "S3", "S5"]}).reindex(KINDS)
dec.round(1).to_csv(os.path.join(OUT, "ext_degradation_pct.csv"))
# sürüklenme
dr = drift.groupby(["kind", "drift"])["rmse_tau"].mean().unstack().round(3); dr.to_csv(os.path.join(OUT, "ext_drift.csv"))
pd.set_option("display.width", 250)
print(piv.to_string(), "\n\nfalls\n", falls.to_string(), "\n\n", cost.round(3).to_string(), "\n\nbozulma % (S0'a göre)\n", dec.round(1).to_string(), "\n\ndrift\n", dr.to_string())
print("\n", st[(st.metric == "rmse_tau") & (st.b == "harc") | (st.metric == "rmse_tau") & (st.a == "harc")].round(3).to_string())
