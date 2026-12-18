"""More importance samples for the demo event (8 x 50k, in chunks to save memory)."""
import numpy as np, json, torch, infer, toybns as t
torch.set_num_threads(4); torch.manual_seed(1)
R = "../data/results/"; d = torch.tensor(np.load(R + "demo_data.npy")); res = json.load(open(R + "demo.json"))
m = infer.load("het"); th = []; lw = []; tt = 0
for i in range(8):
    r = infer.importance_sample(m, "het", d, res["mct_scan"], n=50000); th.append(r["theta"]); lw.append(r["logw"]); tt += r["t_total"]
th = np.concatenate(th); lw = np.concatenate(lw); n = len(lw)
w = np.exp(lw - lw.max()); neff = w.sum() ** 2 / (w ** 2).sum()
res["het_400k"] = dict(n=n, neff=float(neff), eff=float(neff / n), logZ=float(lw.max() + np.log(w.mean())),
                       dlogZ=float(np.sqrt((1 - neff / n) / neff)), t_total=tt)
print(res["het_400k"])
np.savez(R + "demo_het.npz", theta=th, weights=w / w.sum()); json.dump(res, open(R + "demo.json", "w"), indent=1)
