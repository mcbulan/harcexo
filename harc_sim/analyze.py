"""Sonuç analizi: ana tablo, eşleştirilmiş bootstrap %95 GA, Wilcoxon + Holm, maliyet tablosu, sürüklenme özeti.
Girdi: outputs/results_main.csv, results_drift.csv   Çıktı: outputs/table_*.csv, table_*.md, stats_paired.csv"""
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
main = pd.read_csv(os.path.join(OUT, "results_main.csv"))
drift = pd.read_csv(os.path.join(OUT, "results_drift.csv"))
SC = ["S0", "S1", "S2", "S3", "S4a", "S4b"]
KINDS = ["noexo", "pid", "pid_ibw", "pid_lead", "harc", "harc_norls", "harc_h0", "harc_noinv"]
rng = np.random.default_rng(0)


def boot_ci(d, n=5000):
    idx = rng.integers(0, len(d), (n, len(d)))
    return np.percentile(d[idx].mean(1), [2.5, 97.5])


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


# 1) ana tablo: ortalama ± SD
cols = ["rmse_tau", "lag_ms", "human_rms", "energy_J_per_s", "clip_rate"]
g = main.groupby(["scenario", "kind"])[cols]
mu, sd = g.mean(), g.std()
tab = mu.copy()
for c in cols:
    tab[c] = [f"{a:.2f} ± {b:.2f}" for a, b in zip(mu[c], sd[c])]
tab["falls"] = main.groupby(["scenario", "kind"])["fell"].sum().astype(int)
tab.to_csv(os.path.join(OUT, "table_main_meansd.csv"))
piv = pd.DataFrame({sc: {k: tab.loc[(sc, k), "rmse_tau"] for k in KINDS} for sc in SC})
piv.to_csv(os.path.join(OUT, "table_main_rmse_pivot.csv"))
open(os.path.join(OUT, "table_main_rmse_pivot.md"), "w").write(piv.to_markdown())

# 2) eşleştirilmiş karşılaştırmalar
pairs = [("harc", "pid"), ("harc", "pid_ibw"), ("harc", "pid_lead"), ("harc", "harc_norls"), ("harc", "harc_h0"), ("harc", "harc_noinv")]
metrics_t = ["rmse_tau", "lag_ms", "human_rms", "energy_J_per_s"]
rows = []
for sc in SC:
    for a, b in pairs:
        A = main[(main.scenario == sc) & (main.kind == a)].set_index("seed")
        B = main[(main.scenario == sc) & (main.kind == b)].set_index("seed")
        for m in metrics_t:
            d = (A[m] - B.loc[A.index, m]).values
            try:
                p = wilcoxon(d).pvalue
            except ValueError:
                p = 1.0
            lo, hi = boot_ci(d)
            rows.append(dict(scenario=sc, a=a, b=b, metric=m, mean_a=A[m].mean(), mean_b=B[m].mean(), diff=d.mean(),
                             ci_lo=lo, ci_hi=hi, p=p, rel_pct=100 * d.mean() / max(abs(B[m].mean()), 1e-9)))
st = pd.DataFrame(rows)
st["p_holm"] = np.nan
# Holm ailesi: her (senaryo, metrik) için 6 karşılaştırma (n=10 çiftli tohumda Wilcoxon tam testin en küçük p'si ~0.002)
for (sc_, m), ix in st.groupby(["scenario", "metric"]).groups.items():
    st.loc[ix, "p_holm"] = holm(st.loc[ix, "p"].values)
st.round(4).to_csv(os.path.join(OUT, "stats_paired.csv"), index=False)

# 3) maliyet tablosu (S0)
cost = main[main.scenario == "S0"].groupby("kind")[["t_ctrl_ms", "macs", "rls_updates", "energy_J_per_s", "pred_rmse"]].mean().reindex(KINDS)
cost.round(3).to_csv(os.path.join(OUT, "table_cost.csv"))

# 4) sürüklenme özeti
dr = drift.groupby(["kind", "drift"])["rmse_tau"].agg(["mean", "std"])
dr.round(3).to_csv(os.path.join(OUT, "table_drift_summary.csv"))

print(piv.to_string(), "\n")
print(cost.round(3).to_string(), "\n")
print(dr.round(3).to_string(), "\n")
print("düşme:", int(main.fell.sum()), "NaN:", int(main[cols].isna().sum().sum()))
k = st[st.metric == "rmse_tau"][["scenario", "a", "b", "mean_a", "mean_b", "rel_pct", "ci_lo", "ci_hi", "p_holm"]].round(3)
print(k.to_string(index=False))
