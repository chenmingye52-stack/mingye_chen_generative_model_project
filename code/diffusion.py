"""
diffusion.py -- diffusion-style posterior estimators as drop-in replacements
for the normalizing flow in npe.py.  Same data pipeline, same embedding net,
same prior conditioning; only the density estimator q(theta | d, Mc~) changes.

kind = "fm"  : flow matching (optimal-transport path), as in FMPE (Wildberger, Dax et al. 2023)
kind = "edm" : score-based diffusion (variance-exploding path, denoiser
               parametrisation and noise schedule of Karras et al. 2022, "EDM")

Both define a deterministic ODE that transports Gaussian noise to posterior
samples.  Sampling = integrate the ODE.  The density of each sample, needed for
importance sampling, comes from the same ODE through the change-of-variables
formula  d log q / ds = -div v  (exact divergence: theta is only 6-dimensional).
"""
import math, numpy as np, torch, torch.nn as nn
from torch.func import jvp
import npe

D = 6
SIGMA_DATA, SIGMA_MIN, SIGMA_MAX = 0.5, 1e-3, 10.0      # EDM
P_MEAN, P_STD = -2.0, 1.6                                 # EDM training noise levels: ln(sigma) ~ N


class VelocityNet(nn.Module):
    """Residual MLP  F(x, s, cond) -> R^6 ; s is a scalar 'time' feature."""
    def __init__(self, n_cond, width=256, n_blocks=4, n_freq=16):
        super().__init__()
        self.register_buffer("freqs", torch.exp(torch.linspace(math.log(0.5), math.log(64.0), n_freq)))
        self.cond = nn.Sequential(nn.Linear(n_cond + 2 * n_freq, width), nn.GELU(), nn.Linear(width, width))
        self.inp = nn.Linear(D, width)
        self.blocks = nn.ModuleList([nn.Sequential(nn.GELU(), nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
                                     for _ in range(n_blocks)])
        self.cproj = nn.ModuleList([nn.Linear(width, width) for _ in range(n_blocks)])
        self.out = nn.Sequential(nn.GELU(), nn.Linear(width, D))

    def cond_embed(self, s, cond):
        a = s[:, None] * self.freqs[None]
        return self.cond(torch.cat([cond, torch.sin(a), torch.cos(a)], -1))

    def forward_c(self, x, ce):
        h = self.inp(x)
        for b, p in zip(self.blocks, self.cproj):
            h = h + b(h + p(ce))
        return self.out(h)

    def forward(self, x, s, cond):
        return self.forward_c(x, self.cond_embed(s, cond))


class DiffPE(nn.Module):
    def __init__(self, n_in, kind, n_ctx=2, emb=128):
        super().__init__()
        assert kind in ("fm", "edm")
        self.kind = kind
        self.emb = npe.Embedding(n_in, emb)
        self.net = VelocityNet(emb + n_ctx)

    def ctx(self, x, c):
        return torch.cat([self.emb(x), c], -1)

    # ------------------------------------------------------------ training
    def loss(self, z, x, c, K=4):
        """z: (B,6) standardized parameters; K noise draws per simulation (the
        expensive embedding of the data is computed once and reused)."""
        cond = self.ctx(x, c).repeat_interleave(K, 0)
        z = z.repeat_interleave(K, 0)
        n = torch.randn_like(z)
        if self.kind == "fm":
            t = torch.rand(len(z)) ** 0.5                       # p(t) ~ t : more weight near the data end
            xt = (1 - t[:, None]) * n + t[:, None] * z
            return ((self.net(xt, t, cond) - (z - n)) ** 2).mean()
        ls = torch.randn(len(z)) * P_STD + P_MEAN
        sig = ls.exp().clamp(SIGMA_MIN / 2, SIGMA_MAX)[:, None]
        cin, cskip, cout = self._precond(sig)
        xs = z + sig * n
        target = (z - cskip * xs) / cout
        return ((self.net(cin * xs, sig[:, 0].log() / 4, cond) - target) ** 2).mean()

    @staticmethod
    def _precond(sig):
        s2 = sig ** 2 + SIGMA_DATA ** 2
        return 1 / s2.sqrt(), SIGMA_DATA ** 2 / s2, sig * SIGMA_DATA / s2.sqrt()

    # ------------------------------------------------------------ ODE
    def grid(self, n_steps):
        if self.kind == "fm":                                   # t: 0 -> 1, finer steps near t = 1
            return 1 - (1 - torch.linspace(0, 1, n_steps + 1)) ** 2
        rho = 7.0                                               # sigma: SIGMA_MAX -> SIGMA_MIN (Karras schedule)
        i = torch.linspace(0, 1, n_steps + 1)
        return (SIGMA_MAX ** (1 / rho) + i * (SIGMA_MIN ** (1 / rho) - SIGMA_MAX ** (1 / rho))) ** rho

    def base_std(self):
        return 1.0 if self.kind == "fm" else math.sqrt(SIGMA_MAX ** 2 + SIGMA_DATA ** 2)

    def velocity(self, x, s, cond):
        """dx/ds of the probability-flow ODE (s = t for fm, s = sigma for edm)."""
        sv = torch.full((len(x),), float(s))
        if self.kind == "fm":
            return self.net(x, sv, cond)
        sig = sv[:, None]
        cin, cskip, cout = self._precond(sig)
        den = cskip * x + cout * self.net(cin * x, sv.log() / 4, cond)
        return (x - den) / sig

    def vel_and_div(self, x, s, cond):
        f = lambda y: self.velocity(y, s, cond)
        div = 0.0
        for i in range(D):
            e = torch.zeros_like(x); e[:, i] = 1.0
            v, jv = jvp(f, (x,), (e,))
            div = div + jv[:, i]
        return v, div

    @torch.no_grad()
    def sample(self, cond1, n, n_steps=32, with_logq=False, chunk=10000):
        """Draw n samples for ONE conditioning vector cond1 (1, n_cond) with Heun's method.
        Returns z (n,6) and, if with_logq, the log density of each sample."""
        zs, lqs = [], []
        g = self.grid(n_steps); b = self.base_std()
        for i0 in range(0, n, chunk):
            m = min(chunk, n - i0)
            cond = cond1.expand(m, -1)
            x = torch.randn(m, D) * b
            lq = -0.5 * (x / b).pow(2).sum(-1) - D * math.log(b) - 0.5 * D * math.log(2 * math.pi)
            step = self.vel_and_div if with_logq else (lambda x, s, c: (self.velocity(x, s, c), 0.0))
            for k in range(n_steps):
                h = float(g[k + 1] - g[k])
                v1, d1 = step(x, g[k], cond)
                v2, d2 = step(x + h * v1, g[k + 1], cond)
                x = x + 0.5 * h * (v1 + v2)
                lq = lq - 0.5 * h * (d1 + d2)
            zs.append(x); lqs.append(lq)
        return torch.cat(zs), (torch.cat(lqs) if with_logq else None)

    @torch.no_grad()
    def log_prob(self, z, cond, n_steps=32):
        """log q(z | cond) for given points z (n,6), cond (n,n_cond): integrate the ODE from data back to noise."""
        g = self.grid(n_steps); b = self.base_std(); x = z.clone(); acc = torch.zeros(len(z))
        for k in range(n_steps, 0, -1):
            h = float(g[k - 1] - g[k])
            v1, d1 = self.vel_and_div(x, g[k], cond)
            v2, d2 = self.vel_and_div(x + h * v1, g[k - 1], cond)
            x = x + 0.5 * h * (v1 + v2); acc = acc + 0.5 * h * (d1 + d2)
        return -0.5 * (x / b).pow(2).sum(-1) - D * math.log(b) - 0.5 * D * math.log(2 * math.pi) + acc
