"""Validation -log q(theta_true | d) on the same 1000 fresh simulations for all three estimators."""
import json, numpy as np, torch, npe, infer, diffusion as df
torch.set_num_threads(4); torch.manual_seed(77)
x, c, z = npe.simulate_batch(1000, "het", np.random.default_rng(77))
out = {}
with torch.no_grad():
    m = infer.load("het"); out["nsf"] = float(-m.log_prob(z, x, c).mean())
    for k in ["edm", "fm"]:
        m = df.DiffPE(npe.n_inputs("het"), k); m.load_state_dict(torch.load(f"model_{k}.pt")); m.eval()
        cond = m.ctx(x, c)
        out[k] = float(-m.log_prob(z, cond, n_steps=32).mean()); out[k + "_64steps"] = float(-m.log_prob(z, cond, n_steps=64).mean())
print(out); json.dump(out, open("../data/results/compare_nll.json", "w"), indent=1)

# ---- timing on one event, 4 CPU threads, run one model at a time
import time, toybns as t
d = torch.tensor(np.load("../data/results/demo_data.npy")); mct = json.load(open("../data/results/demo.json"))["mct_scan"]
xx = npe.preprocess(d[None], np.array([mct]), np.array([t.F_HI]), "het")
cc = torch.tensor(npe.context_vec(np.array([mct]), np.array([t.F_HI]))).float()
T = {}
with torch.no_grad():
    m = infer.load("het"); dist = m.flow(m.ctx(xx, cc))
    t0 = time.time(); dist.sample((10000,)); a = time.time() - t0
    t0 = time.time(); dist.rsample_and_log_prob((10000,)); b = time.time() - t0
    T["nsf"] = dict(sample=a, sample_logq=b)
    for k in ["edm", "fm"]:
        m = df.DiffPE(npe.n_inputs("het"), k); m.load_state_dict(torch.load(f"model_{k}.pt")); m.eval(); cond = m.ctx(xx, cc)
        t0 = time.time(); m.sample(cond, 10000, n_steps=32); a = time.time() - t0
        t0 = time.time(); m.sample(cond, 10000, n_steps=32, with_logq=True); b = time.time() - t0
        T[k] = dict(sample=a, sample_logq=b)
out["timing_10k"] = T; print(T); json.dump(out, open("../data/results/compare_nll.json", "w"), indent=1)
