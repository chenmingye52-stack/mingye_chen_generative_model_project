"""
toybns.py -- a small, self-contained "toy BNS" simulator for neural posterior
estimation experiments inspired by DINGO-BNS (Dax et al. 2025, Nature 639, 49).

Model (deliberately simplified, see README):
  * one detector, whitened data, stationary Gaussian noise (unit variance per
    real/imag part of each frequency bin)
  * frequency-domain inspiral waveform with post-Newtonian phase up to 1PN,
    Newtonian amplitude ~ f^(-7/6), no spins, no tides, no merger/ringdown
  * parameters theta = (Mc, q, dL, cos(iota), phi_c, t_c)
  * band 40-128 Hz, segment length T = 32 s  -> 2817 complex frequency bins
"""
import numpy as np
import torch

MTSUN = 4.925491025543576e-06      # G*Msun/c^3 in seconds
F_LO, F_HI, T_SEG = 40.0, 128.0, 32.0
DF = 1.0 / T_SEG
FREQS = np.arange(F_LO, F_HI + 0.5 * DF, DF)          # 2817 bins
NF = len(FREQS)
FPLUS, FCROSS = 0.7, 0.5                                 # fixed antenna response
A0 = None                                                # set below (SNR calibration)

PARAM_NAMES = ["Mc", "q", "dL", "cos_iota", "phi_c", "t_c"]
PARAM_LABELS = [r"$\mathcal{M}_c\,[M_\odot]$", r"$q$", r"$d_L$ [Mpc]", r"$\cos\iota$",
                r"$\phi_c$", r"$t_c$ [s]"]

# ---------------- priors ----------------
MC_HYPER = (1.0, 1.6)     # hyperprior range for the prior centre  Mc_tilde
DMC = 0.005               # half-width of the local chirp-mass prior (as in the paper)
Q_RANGE = (0.5, 1.0)
DL_RANGE = (20.0, 100.0)  # p(dL) ~ dL^2
TC_RANGE = (-0.05, 0.05)


def eta_from_q(q):
    return q / (1.0 + q) ** 2


def phase(f, Mc, q, tc, phic, xp=np):
    """1PN frequency-domain (stationary-phase) GW phase Psi(f)."""
    eta = eta_from_q(q)
    M = Mc * eta ** (-0.6)                     # total mass
    v = (np.pi * M * MTSUN * f) ** (1.0 / 3.0)
    psi_pn = 3.0 / (128.0 * eta * v ** 5) * (1.0 + 20.0 / 9.0 * (743.0 / 336.0 + 11.0 / 4.0 * eta) * v ** 2)
    return 2 * np.pi * f * tc - phic - np.pi / 4 + psi_pn


def phase0(f, Mc):
    """Leading-order (Newtonian) chirp phase, eq. (1) of the paper -- used for heterodyning."""
    return 3.0 / 128.0 * (np.pi * Mc * MTSUN * f) ** (-5.0 / 3.0)


def amp(f, Mc, dL, ci):
    """Newtonian amplitude times complex antenna factor."""
    a = A0 * (Mc / 1.2) ** (5.0 / 6.0) * (40.0 / dL) * (f / 40.0) ** (-7.0 / 6.0)
    return a, FPLUS * (1 + ci ** 2) / 2, -FCROSS * ci  # (real amp, re-part, im-part of antenna)


# ---------------- torch batch simulator ----------------
_F_T = torch.tensor(FREQS, dtype=torch.float64)


def waveform_torch(theta, f=None):
    """theta: (B,6) float64 tensor -> complex128 (B,NF) whitened signal h(f)."""
    f = _F_T if f is None else f
    Mc, q, dL, ci, phic, tc = [theta[:, i:i + 1] for i in range(6)]
    eta = q / (1 + q) ** 2
    M = Mc * eta ** (-0.6)
    v = (np.pi * M * MTSUN * f) ** (1.0 / 3.0)
    psi = 2 * np.pi * f * tc - phic - np.pi / 4 + 3.0 / (128.0 * eta * v ** 5) * (
        1.0 + 20.0 / 9.0 * (743.0 / 336.0 + 11.0 / 4.0 * eta) * v ** 2)
    a = A0 * (Mc / 1.2) ** (5.0 / 6.0) * (40.0 / dL) * (f / 40.0) ** (-7.0 / 6.0)
    ant = torch.complex(FPLUS * (1 + ci ** 2) / 2, -FCROSS * ci)
    return a * ant * torch.exp(-1j * psi)


def snr_torch(h):
    return torch.sqrt((h.abs() ** 2).sum(-1))


def _calibrate():
    global A0
    A0 = 1.0
    th = torch.tensor([[1.2, 1.0, 40.0, 1.0, 0.0, 0.0]], dtype=torch.float64)
    s = snr_torch(waveform_torch(th)).item()
    A0 = 40.0 / s          # SNR = 40 for a face-on Mc=1.2 source at 40 "Mpc"


_calibrate()


def time_to_merger(f, Mc):
    """Newtonian time to coalescence from frequency f (seconds)."""
    return 5.0 / 256.0 * (Mc * MTSUN) ** (-5.0 / 3.0) * (np.pi * f) ** (-8.0 / 3.0)


def f_at_time_before_merger(tau, Mc):
    return (tau * 256.0 / 5.0 * (Mc * MTSUN) ** (5.0 / 3.0)) ** (-3.0 / 8.0) / np.pi


# ---------------- priors ----------------
def sample_prior(n, mc_center, rng=None, dmc=DMC):
    """Sample from the *local* prior p_{Mc_tilde}(theta).  mc_center: array (n,) or float."""
    g = rng or np.random.default_rng()
    mc_center = np.broadcast_to(np.asarray(mc_center, float), (n,))
    Mc = mc_center + g.uniform(-dmc, dmc, n)
    q = g.uniform(*Q_RANGE, n)
    u = g.uniform(0, 1, n)
    dL = (DL_RANGE[0] ** 3 + u * (DL_RANGE[1] ** 3 - DL_RANGE[0] ** 3)) ** (1 / 3)
    ci = g.uniform(-1, 1, n)
    phic = g.uniform(0, 2 * np.pi, n)
    tc = g.uniform(*TC_RANGE, n)
    return np.stack([Mc, q, dL, ci, phic, tc], 1)


def log_prior(theta, mc_center, dmc=DMC):
    """Log density of the local prior (up to a constant), -inf outside support."""
    Mc, q, dL, ci, phic, tc = theta.T
    ok = ((np.abs(Mc - mc_center) <= dmc) & (q >= Q_RANGE[0]) & (q <= Q_RANGE[1]) &
          (dL >= DL_RANGE[0]) & (dL <= DL_RANGE[1]) & (np.abs(ci) <= 1) &
          (phic >= 0) & (phic <= 2 * np.pi) & (tc >= TC_RANGE[0]) & (tc <= TC_RANGE[1]))
    lp = np.where(ok, 2 * np.log(np.clip(dL, 1e-9, None)), -np.inf)
    return lp


# ---------------- exact likelihood ----------------
def log_likelihood(theta, d, fmax=F_HI, batch=4096):
    """Exact Gaussian log-likelihood (up to const) of full-resolution data d (complex NF)."""
    th = torch.as_tensor(np.atleast_2d(theta), dtype=torch.float64)
    dt = torch.as_tensor(d)
    mask = torch.as_tensor(FREQS <= fmax)
    out = []
    for i in range(0, len(th), batch):
        h = waveform_torch(th[i:i + batch])
        r = (dt - h)[:, mask]
        out.append(-0.5 * (r.real ** 2 + r.imag ** 2).sum(-1) + 0.5 * (dt[mask].abs() ** 2).sum())
    return torch.cat(out).numpy()


def noise_torch(B, nf=NF, gen=None):
    return torch.complex(torch.randn(B, nf, dtype=torch.float64, generator=gen),
                         torch.randn(B, nf, dtype=torch.float64, generator=gen))
