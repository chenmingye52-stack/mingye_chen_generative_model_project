"""evaluate_diff.py -- evaluate the diffusion-style posteriors and compare with the flow.
  python evaluate_diff.py demo fm|edm       demo event: timing, IS, evidence (n=20k, 32 and 64 ODE steps)
  python evaluate_diff.py pop  fm|edm|nsf   first NPOP population events: IS efficiency (n=2000) + P-P on all 200
"""
import sys, os, json, time, numpy as np, torch
import toybns as t, npe, infer, diffusion as df
torch.set_num_threads(int(os.environ.get("NTHREADS", 2)))
task, kind = sys.argv[1], sys.argv[2]
R = "../data/results/"
STEPS = 32


def load(kind):
    if kind == "nsf":
        return infer.load("het")
    m = df.DiffPE(npe.n_inputs("het"), kind); m.load_state_dict(torch.load(f"model_{kind}.pt")); m.eval(); return m


@torch.no_grad()
def draw(model, d, mct, n, with_logq=True, steps=STEPS, fmax=t.F_HI):
    """n samples (theta-space) and log q for one event, any model kind."""
    if kind == "nsf":
        return infer.sample(model, "het", d, mct, fmax, n)
    x = npe.preprocess(torch.as_tensor(d)[None], np.array([mct]), np.array([fmax]), "het")
    c = torch.tensor(npe.context_vec(np.array([mct]), np.array([fmax]))).float()
    z, lq = model.sample(model.ctx(x, c), n, n_steps=steps, with_logq=with_logq)
    th = npe.net_to_theta(z.double().numpy(), mct)
    return th, (lq.double().numpy() - infer.LOG_JAC if with_logq else None)


def is_stats(th, lq, d, mct):
    lw = t.log_likelihood(th, d) + infer.log_prior_norm(th, mct) - lq
    lw[~np.isfinite(lw)] = -np.inf
    w = np.exp(lw - lw.max()); n = len(w); neff = w.sum() ** 2 / (w ** 2).sum()
    return dict(eff=float(neff / n), neff=float(neff), logZ=float(lw.max() + np.log(w.mean())),
                dlogZ=float(np.sqrt((1 - neff / n) / neff)), p_cos_pos=float(w[th[:, 3] > 0].sum() / w.sum())), w / w.sum()


model = load(kind)
if task == "demo":
    d = torch.tensor(np.load(R + "demo_data.npy")); mct = json.load(open(R + "demo.json"))["mct_scan"]
    out = {}
    t0 = time.time(); draw(model, d, mct, 10000, with_logq=False); out["t_10k"] = time.time() - t0
    for steps in ([32, 64] if kind != "nsf" else [0]):
        torch.manual_seed(5)
        t0 = time.time(); th, lq = draw(model, d, mct, 20000, steps=steps); tq = time.time() - t0
        s, w = is_stats(th, lq, d, mct); s["t_sample_logq_20k"] = tq; out[f"steps{steps}"] = s
        print(kind, steps, s, flush=True)
        np.savez(R + f"demo_{kind}.npz" if kind != "nsf" else R + "demo_nsf20k.npz", theta=th, weights=w)
    json.dump(out, open(R + f"demo_{kind}.json", "w"), indent=1)

if task == "pop":
    rng = np.random.default_rng(7); N = 200                   # identical events to evaluate.py population
    mcts = rng.uniform(*t.MC_HYPER, N); thetas = t.sample_prior(N, mcts, rng)
    NP = int(os.environ.get("NPOP", 80)); rows = []
    for i in range(N):
        d, snr = infer.make_data(thetas[i], rng); torch.manual_seed(1000 + i)
        row = dict(snr=snr)
        if i < NP:
            th, lq = draw(model, d, mcts[i], 2000)
            s, _ = is_stats(th, lq, d, mcts[i]); row["eff"] = s["eff"]
        else:
            th, _ = draw(model, d, mcts[i], 1000, with_logq=False)
        row["pp"] = [float(np.mean(th[:, k] < thetas[i, k])) for k in range(6)]
        rows.append(row)
        if i % 10 == 0: print(i, row, flush=True)
        json.dump(rows, open(R + f"pop_{kind}.json", "w"))
