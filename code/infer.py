"""infer.py -- amortized inference with a trained model: chirp-mass scan,
sampling, and importance sampling (DINGO-IS) against the exact likelihood."""
import time, numpy as np, torch
import toybns as t, npe

LOG_JAC = np.sum(np.log(npe.THETA_SCALE[1:])) + np.log(npe.THETA_SCALE[0] * t.DMC)


def load(mode):
    m = npe.NPE(npe.n_inputs(mode))
    m.load_state_dict(torch.load(f"model_{mode}.pt", map_location="cpu"))
    m.eval()
    return m


def log_prior_norm(theta, mct):
    """Normalized log density of the local prior p_{Mc~}(theta)."""
    lp = t.log_prior(theta, mct)
    norm = (np.log(2 * t.DMC) + np.log(t.Q_RANGE[1] - t.Q_RANGE[0]) +
            np.log((t.DL_RANGE[1] ** 3 - t.DL_RANGE[0] ** 3) / 3) + np.log(2) + np.log(2 * np.pi) +
            np.log(t.TC_RANGE[1] - t.TC_RANGE[0]))
    return lp - norm


@torch.no_grad()
def sample(model, mode, d, mct, fmax, n):
    """Draw n samples theta ~ q(theta | d, Mc~, fmax) and return their log q (theta-space)."""
    x = npe.preprocess(torch.as_tensor(d)[None], np.array([mct]), np.array([fmax]), mode)
    c = torch.tensor(npe.context_vec(np.array([mct]), np.array([fmax]))).float()
    dist = model.flow(model.ctx(x, c))
    z, lq = dist.rsample_and_log_prob((n,))
    z = z[:, 0].double().numpy(); lq = lq[:, 0].double().numpy()
    return npe.net_to_theta(z, mct), lq - LOG_JAC


@torch.no_grad()
def sample_many_centres(model, mode, d, mcts, fmax, n_each):
    x = npe.preprocess(torch.as_tensor(d)[None].repeat(len(mcts), 1), mcts, np.full(len(mcts), fmax), mode)
    c = torch.tensor(npe.context_vec(mcts, np.full(len(mcts), fmax))).float()
    z = model.flow(model.ctx(x, c)).sample((n_each,))  # (n_each, n_c, 6)
    th = np.stack([npe.net_to_theta(z[:, j].double().numpy(), mcts[j]) for j in range(len(mcts))], 0)
    return th


def chirp_mass_scan(model, mode, d, fmax=t.F_HI, n_each=10):
    """Paper's 'sweep the hyperprior' estimate of Mc~ (Methods, eq. 3)."""
    mcts = np.arange(t.MC_HYPER[0], t.MC_HYPER[1] + 1e-9, t.DMC)
    th = sample_many_centres(model, mode, d, mcts, fmax, n_each).reshape(-1, 6)
    ll = t.log_likelihood(th, d, fmax=npe.kept_fmax(fmax))
    ll[~np.isfinite(t.log_prior(th, th[:, 0]))] = -np.inf
    return th[np.argmax(ll), 0]


def importance_sample(model, mode, d, mct, fmax=t.F_HI, n=20000):
    t0 = time.time()
    th, lq = sample(model, mode, d, mct, fmax, n)
    t_net = time.time() - t0
    ll = t.log_likelihood(th, d, fmax=npe.kept_fmax(fmax))
    lp = log_prior_norm(th, mct)
    lw = ll + lp - lq
    lw[~np.isfinite(lw)] = -np.inf
    m = lw.max(); w = np.exp(lw - m)
    neff = w.sum() ** 2 / (w ** 2).sum()
    logZ = m + np.log(w.mean())                     # log Bayes factor signal vs noise
    # uncertainty of log Z estimate (Dax et al. 2023)
    dlogZ = np.sqrt((1 - neff / n) / neff) if neff > 0 else np.inf
    return dict(theta=th, weights=w / w.sum(), neff=neff, eff=neff / n, logZ=logZ, dlogZ=dlogZ,
                t_net=t_net, t_total=time.time() - t0, logL=ll, logw=lw)


def make_data(theta, rng, fmax=t.F_HI):
    h = t.waveform_torch(torch.tensor(np.atleast_2d(theta), dtype=torch.float64))[0]
    gen = torch.Generator().manual_seed(int(rng.integers(1 << 31)))
    return (h + t.noise_torch(1, gen=gen)[0]), float(t.snr_torch(h[None]).item())
