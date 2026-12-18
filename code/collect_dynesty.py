"""collect_dynesty.py -- combine the two nested-sampling runs of the demo event.

Run after `evaluate.py demo` (rwalk run), `dyn2.py` (rslice run) and `demo_more_is.py`.
Writes ../data/results/demo_dynesty.npz (both runs, equal total weight) and adds the entries
"dynesty_runs" and het_400k["p_cos_pos"] to ../data/results/demo.json.
"""
import json, numpy as np
R = "../data/results/"
res = json.load(open(R + "demo.json"))
runs = [("rwalk, walks=100", np.load(R + "demo_dynesty_robust.npz")), ("rslice, slices=20", np.load(R + "demo_dynesty_rslice.npz"))]
res["dynesty_runs"] = [dict(sampler=name, logZ=float(r["logZ"]), dlogZ=float(r["dlogZ"]), time=float(r["time"]), ncall=int(r["ncall"]),
                            p_cos_pos=float(r["weights"][r["theta"][:, 3] > 0].sum())) for name, r in runs]
np.savez(R + "demo_dynesty.npz", theta=np.concatenate([r["theta"] for _, r in runs]),
         weights=np.concatenate([r["weights"] / r["weights"].sum() / len(runs) for _, r in runs]))
if "het_400k" in res:
    he = np.load(R + "demo_het.npz")
    res["het_400k"]["p_cos_pos"] = float(he["weights"][he["theta"][:, 3] > 0].sum())
json.dump(res, open(R + "demo.json", "w"), indent=1)
for r in res["dynesty_runs"]: print(r)
