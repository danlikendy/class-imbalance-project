"""Validate saved results and print tables for the risk experiment."""
import pandas as pd

r = pd.read_csv("results/risk.csv")
c = pd.read_csv("results/leakage.csv")
assert len(r) == 200 and len(c) == 40
assert (r.groupby(["model","method"]).seed.nunique() == 10).all()
assert (r.cost == r.fn * 5 + r.fp).all()
assert (r.recall - (1 - r.fn / (1200*r.prevalence))).abs().max() < 1e-10
assert r[["mean_p","mean_cal","recall","brier","calibrated","ap"]].apply(
    lambda s: s.between(0,1).all()).all()
r["hit"] = r.recall >= .75
r["half_hit"] = r.half_recall >= .75
print(r.groupby(["model","method"])[["cost","hit","recall","mean_p","mean_cal","brier","calibrated","ap"]].mean().round(4).to_string())
print(r.groupby("model")[["ms","rss_mib","growth_mib"]].median().round(2))
print(r.groupby("method")[["hit","half_hit","cost","half_cost"]].mean())
print(c.groupby(["sampler","before_cv"]).ba.agg(["mean","min","max"]))
assert (r.guard_cost == 5*r.guard_fn + r.guard_fp).all()
assert (r.guard_fp >= r.fp).all() and (r.guard_fn <= r.fn).all()
for prefix in ("", "guard_"):
    ok = r[prefix+"recall"] >= .75
    print(prefix, ok.sum(), ok.groupby(r.seed).sum().tolist())
    print(r[[prefix+k for k in ("fn","fp","cost","recall")]].mean())
