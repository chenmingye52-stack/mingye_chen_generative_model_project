import numpy as np, torch, toybns as t, npe
rng = np.random.default_rng(0); n = 2000
mct = rng.uniform(*t.MC_HYPER, n); th = t.sample_prior(n, mct, rng)
h = t.waveform_torch(torch.tensor(th)).numpy()
het = h * np.exp(1j * t.phase0(t.FREQS[None], mct[:, None]))
c = het @ npe._C
median_kept = float(np.median((np.abs(c) ** 2).sum(1) / (np.abs(h) ** 2).sum(1)))
