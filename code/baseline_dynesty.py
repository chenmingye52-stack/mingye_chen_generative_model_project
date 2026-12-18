"""Conventional Bayesian inference baseline: nested sampling (dynesty) with the
exact likelihood, same local prior as the network.  Used as ground truth and
for wall-clock comparison.

Note: the posterior is bimodal in cos(iota). With dynesty defaults (walks=25,
nlive=1000) the evidence came out ~0.5 nat low; walks=100 and nlive=2000 give
a result consistent with importance sampling."""
import time, numpy as np, dynesty
import toybns as t

F = t.FREQS


def run(d, mct, fmax=t.F_HI, nlive=2000, seed=1):
    d = np.asarray(d); m = F <= fmax; f = F[m]; dm = d[m]
    dd = 0.5 * np.sum(np.abs(dm) ** 2)
    a_f = (f / 40.0) ** (-7.0 / 6.0)

    def loglike(th):
        Mc, q, dL, ci, phic, tc = th
        h = t.A0 * (Mc / 1.2) ** (5 / 6) * (40.0 / dL) * a_f * complex(t.FPLUS * (1 + ci * ci) / 2, -t.FCROSS * ci) \
            * np.exp(-1j * t.phase(f, Mc, q, tc, phic))
        r = dm - h
        return -0.5 * np.sum(r.real ** 2 + r.imag ** 2) + dd

    def ptform(u):
        return np.array([mct + (2 * u[0] - 1) * t.DMC,
                         t.Q_RANGE[0] + u[1] * (t.Q_RANGE[1] - t.Q_RANGE[0]),
                         (t.DL_RANGE[0] ** 3 + u[2] * (t.DL_RANGE[1] ** 3 - t.DL_RANGE[0] ** 3)) ** (1 / 3),
                         2 * u[3] - 1, 2 * np.pi * u[4],
                         t.TC_RANGE[0] + u[5] * (t.TC_RANGE[1] - t.TC_RANGE[0])])

    t0 = time.time()
    s = dynesty.NestedSampler(loglike, ptform, 6, nlive=nlive, sample="rwalk", walks=100, bound="multi", periodic=[4],
                              rstate=np.random.default_rng(seed))
    s.run_nested(dlogz=0.1, print_progress=False)
    r = s.results
    w = np.exp(r.logwt - r.logz[-1]); w /= w.sum()
    return dict(theta=r.samples, weights=w, logZ=r.logz[-1], dlogZ=r.logzerr[-1],
                time=time.time() - t0, ncall=int(np.sum(r.ncall)), neff=w.sum() ** 2 / (w ** 2).sum())
