"""
npe.py -- data pipeline + network for the toy DINGO-BNS reproduction.

mode = "het": prior conditioning on Mc_tilde + heterodyning + multibanding
              + frequency masking (pre-merger)            [DINGO-BNS-style]
mode = "raw": prior conditioning on Mc_tilde, but raw full-resolution data,
              no heterodyning / compression               [ablation]
"""
import numpy as np, torch, torch.nn as nn, zuko, os
import toybns as t

HERE = os.path.dirname(os.path.abspath(__file__))
WIDTHS = np.load(os.path.join(HERE, "band_widths.npy"))
NB = len(WIDTHS)
_starts = np.concatenate([[0], np.cumsum(WIDTHS)[:-1]])
BAND_LO = t.FREQS[_starts]                       # lower edge (first bin freq)
BAND_HI = t.FREQS[_starts + WIDTHS - 1]          # last native bin in band
# compression matrix: compressed_j = sum_{k in band j} h_k / sqrt(w_j)  (keeps unit noise)
_C = np.zeros((t.NF, NB))
for j, (s, w) in enumerate(zip(_starts, WIDTHS)):
    _C[s:s + w, j] = 1.0 / np.sqrt(w)
C_T = torch.tensor(_C, dtype=torch.float64)
F_T = torch.tensor(t.FREQS, dtype=torch.float64)

FMAX_MIN = 45.0
P_PREMERGER = 0.5

THETA_SHIFT = np.array([0.0, 0.75, 60.0, 0.0, np.pi, 0.0])
THETA_SCALE = np.array([1.0, 0.15, 25.0, 0.6, 1.8, 0.03])


def theta_to_net(theta, mct):
    z = np.array(theta, float).copy()
    z[:, 0] = (theta[:, 0] - mct) / t.DMC
    return (z - THETA_SHIFT) / THETA_SCALE


def net_to_theta(z, mct):
    th = z * THETA_SCALE + THETA_SHIFT
    th[:, 0] = mct + th[:, 0] * t.DMC
    return th


def context_vec(mct, fmax):
    mct = np.broadcast_to(np.asarray(mct, float), (len(np.atleast_1d(fmax)),)) if np.ndim(mct) == 0 else np.asarray(mct, float)
    fmax = np.broadcast_to(np.asarray(fmax, float), mct.shape)
    return np.stack([(mct - 1.3) / 0.17, (fmax - 90) / 25.0], 1)


def kept_fmax(fmax):
    """Highest native frequency actually used for a requested fmax (band-edge consistent)."""
    ok = BAND_HI <= fmax + 1e-9
    return BAND_HI[ok].max()


def preprocess(d_full, mct, fmax, mode):
    """d_full: complex128 tensor (B,NF) of whitened strain. Returns float32 net input."""
    if mode == "raw":
        x = d_full
        m = F_T[None, :] > torch.as_tensor(fmax, dtype=torch.float64).reshape(-1, 1)
        x = torch.where(m, torch.zeros_like(x), x)
    else:
        het = torch.exp(1j * t.phase0(F_T[None, :], torch.as_tensor(mct, dtype=torch.float64).reshape(-1, 1)))
        x = (d_full * het) @ C_T.to(torch.complex128)
        m = torch.as_tensor(BAND_HI)[None, :] > torch.as_tensor(fmax, dtype=torch.float64).reshape(-1, 1)
        x = torch.where(m, torch.zeros_like(x), x)
    return torch.cat([x.real, x.imag], -1).float()


def simulate_batch(B, mode, rng, premerger=True):
    mct = rng.uniform(*t.MC_HYPER, B)
    theta = t.sample_prior(B, mct, rng)
    fmax = np.full(B, t.F_HI)
    if premerger:
        pm = rng.uniform(size=B) < P_PREMERGER
        fmax[pm] = rng.uniform(FMAX_MIN, t.F_HI, pm.sum())
    h = t.waveform_torch(torch.tensor(theta))
    d = h + t.noise_torch(B) / np.sqrt(1.0)
    # NB: noise convention -- real & imag parts each N(0,1); log L = -1/2 sum |d-h|^2
    x = preprocess(d, mct, fmax, mode)
    return x, torch.tensor(context_vec(mct, fmax)).float(), torch.tensor(theta_to_net(theta, mct)).float()


class Embedding(nn.Module):
    def __init__(self, n_in, n_out=128, width=512, n_blocks=3):
        super().__init__()
        self.inp = nn.Linear(n_in, width)
        self.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(width), nn.GELU(), nn.Linear(width, width),
                                                   nn.GELU(), nn.Linear(width, width)) for _ in range(n_blocks)])
        self.out = nn.Sequential(nn.LayerNorm(width), nn.GELU(), nn.Linear(width, n_out))

    def forward(self, x):
        h = self.inp(x)
        for b in self.blocks:
            h = h + b(h)
        return self.out(h)


class NPE(nn.Module):
    def __init__(self, n_in, n_ctx=2, emb=128):
        super().__init__()
        self.emb = Embedding(n_in, emb)
        self.flow = zuko.flows.NSF(features=6, context=emb + n_ctx, transforms=6, hidden_features=[256, 256], bins=10)

    def ctx(self, x, c):
        return torch.cat([self.emb(x), c], -1)

    def log_prob(self, z, x, c):
        return self.flow(self.ctx(x, c)).log_prob(z)


def n_inputs(mode):
    return 2 * (t.NF if mode == "raw" else NB)
