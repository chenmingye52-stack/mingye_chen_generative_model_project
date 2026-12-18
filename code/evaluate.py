"""evaluate.py -- all quantitative results of the toy reproduction.
Writes ../data/results/*.json|npz which the figure scripts read."""
import json, time, sys, numpy as np, torch
import toybns as t, npe, infer
torch.set_num_threads(4)
OUT = "../data/results/"
import os; os.makedirs(OUT, exist_ok=True)
what = sys.argv[1:] or ["demo", "population", "premerger"]
models = {m: infer.load(m) for m in ["het", "raw"]}

DEMO = np.array([1.1975, 0.8, 40., -0.87, 1.0, 0.01])     # "GW170817-like" toy injection

if "demo" in what:
    rng = np.random.default_rng(2025)
    d, snr = infer.make_data(DEMO, rng)
    np.save(OUT + "demo_data.npy", d.numpy())
    t0 = time.time(); mct = infer.chirp_mass_scan(models["het"], "het", d); t_scan = time.time() - t0
    res = {"snr": snr, "mct_scan": mct, "t_scan": t_scan}
    for m in ["het", "raw"]:
        r = infer.importance_sample(models[m], m, d, mct, n=50000)
        res[m] = {k: float(r[k]) for k in ["eff", "neff", "logZ", "dlogZ", "t_net", "t_total"]}
        np.savez(OUT + f"demo_{m}.npz", theta=r["theta"], weights=r["weights"])
        # also time a pure 10k-sample draw (what the network alone costs)
        t0 = time.time(); infer.sample(models[m], m, d, mct, t.F_HI, 10000); res[m]["t_10k"] = time.time() - t0
        print(m, res[m], flush=True)
    import baseline_dynesty as bd
    b = bd.run(d.numpy(), mct)
    # first nested-sampling run (rwalk); dyn2.py adds a second one (rslice) and collect_dynesty.py merges them
    np.savez(OUT + "demo_dynesty_robust.npz", theta=b["theta"], weights=b["weights"], logZ=b["logZ"], dlogZ=b["dlogZ"],
             time=b["time"], ncall=b["ncall"])
    res["dynesty"] = {k: float(b[k]) for k in ["logZ", "dlogZ", "time", "ncall", "neff"]}
    print(res, flush=True)
    json.dump(res, open(OUT + "demo.json", "w"), indent=1)

if "population" in what:
    # Prior-conditioned test set: Mc~ ~ hyperprior, theta ~ local prior, full signal.
    rng = np.random.default_rng(7)
    N = int(os.environ.get("NPOP", 200))
    mcts = rng.uniform(*t.MC_HYPER, N)
    thetas = t.sample_prior(N, mcts, rng)
    rows = []
    for i in range(N):
        d, snr = infer.make_data(thetas[i], rng)
        row = dict(snr=snr)
        for m in ["het", "raw"]:
            r = infer.importance_sample(models[m], m, d, mcts[i], n=5000)
            th = r["theta"]
            # network-only percentiles of the truth (P-P test)
            row[m + "_pp"] = [float(np.mean(th[:, k] < thetas[i, k])) for k in range(6)]
            row[m + "_eff"] = float(r["eff"])
            row[m + "_std"] = [float(s) for s in th.std(0)]
            row[m + "_t"] = r["t_net"]
        if i < 60:
            row["mc_scan_err"] = float(infer.chirp_mass_scan(models["het"], "het", d) - thetas[i, 0])
        rows.append(row)
        if i % 20 == 0: print(i, row["snr"], row["het_eff"], row["raw_eff"], flush=True)
    json.dump(dict(rows=rows, theta=thetas.tolist(), mct=mcts.tolist()), open(OUT + "population.json", "w"))

if "premerger" in what:
    d = torch.tensor(np.load(OUT + "demo_data.npy"))
    mct = json.load(open(OUT + "demo.json"))["mct_scan"]
    out = []; times = []
    for tau in [20, 15, 10, 7, 5, 3, 2, 0]:
        fmax = t.F_HI if tau == 0 else float(t.f_at_time_before_merger(tau, DEMO[0]))
        fk = npe.kept_fmax(fmax)
        tau_eff = 0.0 if tau == 0 else float(t.time_to_merger(fk, DEMO[0]))
        h = t.waveform_torch(torch.tensor(DEMO[None]))[0]
        snr = float(torch.sqrt((h.abs() ** 2)[torch.as_tensor(t.FREQS <= fk)].sum()))
        r = infer.importance_sample(models["het"], "het", d, mct, fmax=fmax, n=60000)
        times.append(r["t_total"])
        w, th = r["weights"], r["theta"]
        mu = (w[:, None] * th).sum(0); sd = np.sqrt((w[:, None] * (th - mu) ** 2).sum(0))
        out.append(dict(tau=tau_eff, fmax=fk, snr=snr, eff=r["eff"], logZ=r["logZ"], mean=mu.tolist(), std=sd.tolist()))
        np.savez(OUT + f"pm_{tau}.npz", theta=th, weights=w)
        print(out[-1], flush=True)
    json.dump(out, open(OUT + "premerger.json", "w"), indent=1)
    json.dump(dict(t=float(np.mean(times))), open(OUT + "premerger_time.json", "w"))
